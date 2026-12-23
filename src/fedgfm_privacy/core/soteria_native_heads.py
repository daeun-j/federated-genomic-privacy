"""Explicit Soteria feature-gradient adaptation for frozen GFM output heads.

Some native heads are frozen (historical Hyena Small LoRA runs froze the head and
trained LoRA inside the backbone). Masking an unrelated trainable matrix is not
prediction-head Soteria. In that case retain native forward predictions and prune
the input-feature gradient of the actual prediction head. In this release every
backbone and head is fully fine-tuned, so the original adaptation applies.
"""
import contextlib
import torch


def install():
    from . import comparison_baselines as C
    Original=C.NativeTrainingHooks
    class NativeHeadHooks(Original):
        def __init__(self,adapter,config):
            super().__init__(adapter,config)
            if self.name!='soteria':return
            choices=[(n,m) for n,m in adapter.model.named_modules() if isinstance(m,torch.nn.Linear)
                     and any(s in n.lower() for s in ('lm_head','predictions.decoder','to_out'))]
            if not choices:raise ValueError('No identifiable native output projection for Soteria')
            self.head_name,self.head=choices[-1]
            self.frozen_prediction_head=not self.head.weight.requires_grad

        def calibrate(self,site,row):
            previous=len(self.diagnostics)
            super().calibrate(site,row)
            for d in self.diagnostics[previous:]:
                d.update(prediction_head_weight_trainable=not self.frozen_prediction_head,
                         pruning_location='native_head_input_gradient' if self.frozen_prediction_head
                         else 'native_head_weight_gradient_and_upload')

        @contextlib.contextmanager
        def training(self):
            if self.name!='soteria' or not self.frozen_prediction_head:
                with super().training():yield
                return
            handles=[];mask=self.masks[self.site]
            def feature_gradient(module,args):
                features=args[0]
                if not features.requires_grad:raise ValueError('No trainable path reaches the frozen prediction head')
                handles.append(features.register_hook(lambda g:g*mask.to(g.device,g.dtype)))
            handle=self.head.register_forward_pre_hook(feature_gradient)
            try:yield
            finally:
                handle.remove()
                for item in handles:item.remove()

        def mask_update(self,update):
            if self.name=='soteria' and self.frozen_prediction_head:return update
            return super().mask_update(update)
    C.NativeTrainingHooks=NativeHeadHooks
