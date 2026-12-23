"""Native GFM adaptations of five published defense mechanisms.

See docs/PROTOCOL.md for privacy units and implementation differences from
the original image-task implementations.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import secrets
from pathlib import Path

import torch
import torch.nn.functional as F

NAMES = ('ldp_fed', 'nbafl', 'fedsel', 'relax_loss', 'soteria')
SETTINGS = {
    'ldp_fed': dict(epsilon=1., delta=1e-5, clip_norm=1., selection_ratio=.8,
                    adjacency='replace_one_site', selection='post_noise_per_tensor_topk'),
    'nbafl': dict(noise_multiplier=1., clip_norm=1., adjacency='replace_one_site'),
    'fedsel': dict(selection_ratio=.8, selection='per_tensor_topk', error_feedback=False),
    'relax_loss': dict(alpha=.5, upper=1., criterion_unit='native_prediction_microbatch'),
    'soteria': dict(pruning_rate=.8, calibration='first_training_query_per_site_at_initial_checkpoint',
                    sensitivity='exact_input_embedding_jacobian', refresh='fixed_initial_site_mask'),
}


def topk_upload(update, ratio):
    """Retain exactly ceil(ratio*n) coordinates in each tensor, including ties.

    Choosing the smaller discarded set avoids materializing an 80%-sized index
    array for billion-parameter models. Exports remain dense tensors; measured
    dense transport and estimated sparse transport must not be confused.
    """
    if not 0 < ratio <= 1:
        raise ValueError('selection_ratio must be in (0,1]')
    result, retained, total = {}, 0, 0
    for name, value in sorted(update.items()):
        flat = value.detach().clone().reshape(-1)
        n = flat.numel(); keep = math.ceil(ratio*n)
        if keep < n:
            indices = torch.topk(flat.abs().float(), n-keep, largest=False, sorted=False).indices
            flat[indices] = 0
        result[name] = flat.reshape(value.shape)
        retained += keep; total += n
    return result, dict(selected_coordinates=retained, total_coordinates=total,
                        selected_fraction=retained/max(total, 1), selection_ratio=ratio)


class UploadDefense:
    def __init__(self, name, settings, rounds):
        self.name, self.settings, self.rounds = name, settings, rounds
        self.releases = 0
        self.rng = torch.Generator(device='cpu').manual_seed(secrets.randbits(63))

    def apply(self, update):
        from .privacy import gaussian_noise_multiplier, composed_epsilon
        self.releases += 1
        if self.releases > self.rounds:
            raise ValueError('Upload privacy calibration exhausted')
        stats = dict(releases=self.releases, privacy_unit='site_local_dataset',
                     adapted_implementation=True, noise_rng='private_unpublished_seed')
        if self.name in ('ldp_fed', 'nbafl'):
            bound = self.settings['clip_norm']
            length = math.hypot(*(float(torch.linalg.vector_norm(v,dtype=torch.float64)) for v in update.values()))
            factor = min(1., bound/max(length, 1e-30))
            # Replacing an arbitrary clipped site vector changes it by at most
            # 2*C. LDP-Fed's epsilon is composed across ALL fifty uploads.
            if self.name == 'ldp_fed':
                multiplier = gaussian_noise_multiplier(self.settings['epsilon'],
                                                       self.settings['delta'], self.rounds)
                std = 2*bound*multiplier
            else:
                std = self.settings['noise_multiplier']*bound
                multiplier = std/(2*bound)
            update = {n: (v.detach().float()*factor + torch.randn(v.shape, generator=self.rng,
                      dtype=torch.float32, device='cpu').to(v.device)*std).to(v.dtype)
                      for n, v in sorted(update.items())}
            delta = self.settings.get('delta', 1e-5)
            stats.update(l2_clip_norm=bound, noise_std=std,
                         composed_epsilon=composed_epsilon(multiplier, delta, self.releases),
                         delta=delta, adjacency='replace_one_site',
                         protected_release='noisy_site_upload_and_global_trajectory',
                         unprotected_outputs=['attack_scores', 'training_and_validation_metrics'])
        if self.name in ('ldp_fed', 'fedsel'):
            update, sparse = topk_upload(update, self.settings['selection_ratio'])
            stats.update(sparse)
        return update, stats


def relax_cross_entropy(original, logits, target, *, epoch, alpha=.5, upper=1., **kwargs):
    """Official RelaxLoss branches, applied to native valid prediction tokens.

    Epoch parity advances across communication rounds. Soft targets remain in
    the graph as in the authors' released implementation. No dense one-hot
    matrix is needed for large Geneformer vocabularies.
    """
    if logits.ndim != 2 or target.ndim != 1 or kwargs.get('weight') is not None:
        raise ValueError('RelaxLoss expects the native unweighted flattened CE')
    if kwargs.get('reduction', 'mean') != 'mean' or kwargs.get('label_smoothing', 0):
        raise ValueError('Unsupported RelaxLoss reduction or label smoothing')
    valid = target != kwargs.get('ignore_index', -100)
    if not bool(valid.any()):
        raise ValueError('RelaxLoss requires valid prediction targets')
    z, y = logits[valid].float(), target[valid]
    logp = F.log_softmax(z, dim=-1)
    ce_full = -logp.gather(1, y[:, None]).squeeze(1)
    ce = ce_full.mean()
    if epoch % 2 == 0:
        return (ce-alpha).abs()
    if float(ce.detach()) > alpha:
        return ce
    ptrue = logp.gather(1, y[:, None]).squeeze(1).exp().clamp(0., upper)
    others = (1.-ptrue)/(z.shape[1]-1)
    soft = -(ptrue*(-ce_full) + others*(logp.sum(-1)+ce_full))
    correct = (z.argmax(-1) == y).to(soft.dtype)
    return ((1.-correct)*soft-ce_full).mean()


def feature_mask(sensitivities, pruning_rate):
    """Prune an exact count of the least input-sensitive features."""
    if not 0 <= pruning_rate < 1 or sensitivities.ndim != 1:
        raise ValueError('Invalid Soteria feature pruning setting')
    keep = torch.ones_like(sensitivities, dtype=torch.bool)
    count = math.floor(pruning_rate*keep.numel())
    if count:
        keep[torch.argsort(sensitivities, stable=True)[:count]] = False
    return keep


class NativeTrainingHooks:
    """Training-only loss/head hooks; attack and utility objectives stay native."""
    def __init__(self, adapter, config):
        self.adapter, self.config = adapter, config
        self.name = config['defense']; self.epoch = 0
        self.masks, self.site = {}, None
        self.head, self.head_name = None, None
        self.diagnostics = []
        if self.name == 'soteria':
            # The final native prediction projection, never a magnitude mask
            # over arbitrary update coordinates. Tied embeddings are recorded.
            choices = [(n, m) for n, m in adapter.model.named_modules()
                       if isinstance(m, torch.nn.Linear) and m.weight.requires_grad]
            preferred = [(n, m) for n, m in choices if any(
                s in n.lower() for s in ('lm_head', 'decoder', 'to_out', 'to_logits', 'predictions'))]
            if not (preferred or choices):
                raise ValueError('Soteria requires an identifiable native prediction head')
            self.head_name, self.head = (preferred or choices)[-1]

    def calibrate(self, site, row):
        """Exact embedding Jacobian of pooled native head features.

        Integer DNA/gene IDs are not differentiable. The input embedding is the
        explicit continuous input for this adaptation. One frozen training-only
        reference per site bounds calibration cost; the mask is reused, which
        differs from the original per-image Soteria evaluation.
        """
        if site in self.masks or self.name != 'soteria':
            return
        model = self.adapter.model
        captured = {'embeddings': [], 'features': []}
        handles = []
        def embedding_hook(module, args, value):
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                if not value.requires_grad:
                    value.requires_grad_(True)
                captured['embeddings'].append(value)
            return value
        def head_hook(module, args):
            if args and isinstance(args[0], torch.Tensor):
                captured['features'].append(args[0])
        for module in model.modules():
            if isinstance(module, torch.nn.Embedding):
                handles.append(module.register_forward_hook(embedding_hook))
        handles.append(self.head.register_forward_pre_hook(head_hook))
        was_training = model.training
        model.eval()
        try:
            losses = (self.adapter._comparison_original_parts(model, row)
                      if hasattr(self.adapter, '_comparison_original_parts')
                      else [self.adapter._comparison_original_loss(model, row)])
            # GEFM calibration uses the first native cell microbatch of this
            # fixed probe; all cells still participate in actual optimization.
            iterator = iter(losses); native_loss = next(iterator)
            if not captured['features'] or not captured['embeddings']:
                raise ValueError('Native model did not expose embedding-to-head features')
            features = captured['features'][-1]
            representation = features.reshape(-1, features.shape[-1]).mean(0)
            inputs = tuple(dict((id(x), x) for x in captured['embeddings']).values())
            norms = []
            for index in range(representation.numel()):
                grads = torch.autograd.grad(representation[index], inputs,
                    retain_graph=True, allow_unused=True)
                length = math.sqrt(sum(float(g.detach().float().square().sum())
                                       for g in grads if g is not None))
                if not any(g is not None for g in grads):
                    raise ValueError('No input-embedding Jacobian reaches the selected head')
                # The original reference code uses feature + .1; absolute
                # magnitude keeps this relative norm nonnegative for GFM states.
                norms.append(length/(abs(float(representation[index].detach()))+.1))
                if index % 128 == 0:
                    print('SOTERIA_EXACT_JACOBIAN',site,index,representation.numel(),flush=True)
            sensitivity = torch.tensor(norms)
            mask = feature_mask(sensitivity, self.config['defense_kwargs']['pruning_rate'])
            self.masks[site] = mask
            self.diagnostics.append(dict(site=site, reference_candidate=row['candidate_id'],
                head=self.head_name, features=len(mask), pruned_features=int((~mask).sum()),
                calibration_native_microbatches=1, derivative_input='native_input_embeddings',
                mask_sha256=hashlib.sha256(mask.numpy().tobytes()).hexdigest()))
            del native_loss, iterator, representation, features
        finally:
            for handle in handles:
                handle.remove()
            model.zero_grad(set_to_none=True)
            model.train(was_training)

    @contextlib.contextmanager
    def training(self):
        original = F.cross_entropy
        grad_handle = None
        try:
            if self.name == 'relax_loss':
                def objective(logits, target, weight=None, size_average=None, ignore_index=-100,
                              reduce=None, reduction='mean', label_smoothing=0.):
                    return relax_cross_entropy(original, logits, target, epoch=self.epoch,
                        alpha=self.config['defense_kwargs']['alpha'],
                        upper=self.config['defense_kwargs']['upper'], weight=weight,
                        ignore_index=ignore_index, reduction=reduction, label_smoothing=label_smoothing)
                F.cross_entropy = objective
            elif self.name == 'soteria':
                mask = self.masks[self.site].to(self.head.weight.device)
                grad_handle = self.head.weight.register_hook(lambda g: g*mask.to(g.dtype)[None, :])
            yield
        finally:
            F.cross_entropy = original
            if grad_handle is not None:
                grad_handle.remove()

    def mask_update(self, update):
        if self.name != 'soteria':
            return update
        # Mask AdamW decay/momentum as well as raw gradients at the upload.
        weight = self.head.weight
        from .adapters import named_parameters
        names = [n for n, p in named_parameters(self.adapter.model) if p is weight]
        if len(names) != 1 or names[0] not in update:
            raise ValueError('Cannot bind Soteria mask to the exported native head')
        name = names[0]; mask = self.masks[self.site]
        update[name] = update[name]*mask.to(update[name].device, update[name].dtype)[None, :]
        return update


class BaselineRuntime:
    def __init__(self, adapter, config):
        self.config = config; self.adapter = adapter
        self.hooks = NativeTrainingHooks(adapter, config)
        self.uploads = {}; self.diagnostics = []
        self.public_sites = None
        if config['defense'] in ('ldp_fed', 'nbafl'):
            from .io import read_records
            roster=config.get('dp', {}).get('public_roster')
            if roster:
                self.public_sites=sorted({str(r['site']) for r in read_records(roster)})
        adapter._comparison_original_loss = adapter.loss
        if hasattr(adapter, 'loss_parts'):
            adapter._comparison_original_parts = adapter.loss_parts

    def begin_group(self, site, group, round_num, before):
        self.hooks.site = site
        if self.config['defense'] == 'soteria' and site not in self.hooks.masks:
            from .training import load_parameters
            load_parameters(self.adapter.model, before)
            from .training import evaluation_rng
            with evaluation_rng(self.config.get('query_seed', 1729), group[0], self.config['device']):
                self.hooks.calibrate(site, group[0])

    def losses(self, model, row, round_num, local_epoch):
        self.hooks.epoch = (round_num-1)*self.config['local_epochs']+local_epoch
        with self.hooks.training():
            original = (self.adapter._comparison_original_parts(model, row)
                        if hasattr(self.adapter, '_comparison_original_parts')
                        else [self.adapter._comparison_original_loss(model, row)])
            yield from original

    def upload(self, site, update, round_num, donor_count):
        name = self.config['defense']
        if name not in ('ldp_fed', 'nbafl', 'fedsel'):
            return update
        if name in ('ldp_fed', 'nbafl') and self.public_sites:
            # Privatize the normalized donor sum. Neither aggregation weights
            # nor message amplitudes may reveal a private donor count AFTER
            # adding noise. Each public site subsequently gets equal weight.
            capacity=self.config['public_normalizer']/len(self.public_sites)
            update={k:v*(donor_count/capacity) for k,v in update.items()}
        if site not in self.uploads:
            self.uploads[site] = UploadDefense(name, self.config['defense_kwargs'], self.config['rounds'])
        released, stats = self.uploads[site].apply(update)
        self.diagnostics.append(dict(round=round_num, site=site, **stats))
        return released

    def aggregate(self, uploads, ordinary, round_num):
        if self.config['defense'] not in ('ldp_fed', 'nbafl') or not self.public_sites:
            return ordinary
        # A fixed public roster emits a noisy zero for an absent site's slot.
        reference=next(iter(uploads.values()))
        for site in self.public_sites:
            if site not in uploads:
                uploads[site]=self.upload(site,{k:torch.zeros_like(v) for k,v in reference.items()},round_num,0)
        if set(uploads)!=set(self.public_sites):
            raise ValueError('Local site-DP upload roster differs from the public roster')
        return {k:sum(u[k] for u in uploads.values())/len(self.public_sites) for k in reference}


