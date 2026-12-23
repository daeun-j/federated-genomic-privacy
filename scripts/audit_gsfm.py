#!/usr/bin/env python3
"""Recompute callable SNP AF on actual donors; distinguish it from profile/UMAP distance."""
from __future__ import annotations
import argparse
from collections import defaultdict,Counter
import hashlib
import itertools
from pathlib import Path
import sys
import numpy as np

REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
from fedgfm_privacy.core.io import read_records,write_records,write_json,sha256


def sequence_similarity(rows,*,pair_cap=5000,seed=1729):
    """Global edit similarity supports real SNP+indel haplotypes of unequal length."""
    import edlib
    groups=defaultdict(list);result=[]
    for row in rows:groups[str(row['chromosome']),int(row['start']),int(row['end'])].append(row)
    for locus,group in sorted(groups.items()):
        lengths={len(r['sequence']) for r in group}
        if not all(lengths) or pair_cap<1:raise ValueError('Sequence similarity needs nonempty haplotypes and a positive pair cap')
        n=len(group);sequences=[r['sequence'].upper() for r in group]
        a,b=np.triu_indices(n,1);donors=np.asarray([r['donor_id'] for r in group])
        for scope,mask in [('between_donors',donors[a]!=donors[b]),('within_donor_haplotypes',donors[a]==donors[b])]:
            available=np.flatnonzero(mask)
            if not len(available):continue
            digest=hashlib.sha256(f'{seed}:{locus}:{scope}'.encode()).hexdigest()
            rng=np.random.default_rng(int(digest[:16],16))
            selected=np.sort(rng.choice(available,min(len(available),pair_cap),replace=False))
            identity=np.asarray([1-edlib.align(sequences[a[i]],sequences[b[i]],mode='NW',task='distance')['editDistance']
                /max(len(sequences[a[i]]),len(sequences[b[i]])) for i in selected])
            result.append(dict(zip(('chromosome','start','end'),locus),comparison=scope,
                haplotype_pairs=len(identity),available_haplotype_pairs=len(available),pair_cap=pair_cap,seed=seed,
                genomic_span=locus[2]-locus[1],min_sequence_length=min(lengths),max_sequence_length=max(lengths),
                normalized_edit_similarity='1-global_Levenshtein_distance/max(sequence_lengths)',
                sampling='uniform_haplotype_pairs_without_replacement_independent_of_membership_and_scores',
                mean_similarity=float(identity.mean()),min_similarity=float(identity.min()),max_similarity=float(identity.max()),
                q01_similarity=float(np.quantile(identity,.01)),median_similarity=float(np.median(identity)),
                q99_similarity=float(np.quantile(identity,.99)),
                fraction_similarity_ge_99pct=float((identity>=.99).mean()),
                fraction_similarity_ge_99_9pct=float((identity>=.999).mean()),
                fraction_similarity_ge_99_99pct=float((identity>=.9999).mean()),
                exact_pair_count=int((identity==1).sum()),
                unit='sampled_haplotype_pair_not_independent_donor_pairs',
                inferential_CI_or_homology_exclusion_claimed=False))
    return result


def audit(manifest,vcf_path,output):
    import pysam
    output=Path(output)
    if output.exists():raise FileExistsError('Input audit is immutable; use a fresh output')
    rows=read_records(manifest);people={r['donor_id']:r['site'] for r in rows}
    loci=sorted({(str(r['chromosome']),int(r['start']),int(r['end'])) for r in rows})
    population=defaultdict(list)
    for donor,site in people.items():population[site].append(donor)
    af=[];differences=[];summaries=[]
    with pysam.VariantFile(str(vcf_path)) as variants:
        if set(people)-set(variants.header.samples):raise ValueError('Frozen donor absent from actual VCF')
        available={str(c).removeprefix('chr'):str(c) for c in variants.header.contigs}
        for chromosome,start,end in loci:
            values=defaultdict(list);missing=0;accepted=0
            for variant in variants.fetch(available[chromosome.removeprefix('chr')],start,end):
                if variant.start<start or variant.stop>end:continue
                if len(variant.ref)!=1 or len(variant.alts or ())!=1 or len(variant.alts[0])!=1:continue
                frequencies={};accepted+=1
                for site,donors in sorted(population.items()):
                    calls=[]
                    for donor in donors:
                        gt=variant.samples[donor]['GT']
                        calls.extend(allele for allele in (gt or ()) if allele in (0,1))
                    ac=sum(calls);an=len(calls);missing+=2*len(donors)-an
                    frequency=ac/an if an else None;frequencies[site]=frequency
                    af.append({'chromosome':chromosome,'start':start,'end':end,'position_1based':variant.pos,
                        'reference':variant.ref,'alternate':variant.alts[0],'site':site,
                        'donors':len(donors),'AC':ac,'AN':an,'AF':frequency,
                        'variant_scope':'biallelic_SNVs_called_alleles_only'})
                for a,b in itertools.combinations(sorted(population),2):
                    if frequencies[a] is not None and frequencies[b] is not None:
                        values[a,b].append(abs(frequencies[a]-frequencies[b]))
            for (a,b),vector in sorted(values.items()):
                differences.append({'chromosome':chromosome,'start':start,'end':end,'site_a':a,'site_b':b,
                    'common_callable_SNVs':len(vector),'mean_absolute_AF_difference':float(np.mean(vector)),
                    'median_absolute_AF_difference':float(np.median(vector)),
                    'q95_absolute_AF_difference':float(np.quantile(vector,.95)),
                    'maximum_single_variant_AF_difference':float(max(vector))})
            summaries.append({'chromosome':chromosome,'start':start,'end':end,'biallelic_SNVs':accepted,
                'missing_alleles_over_all_people_variants':missing})
    write_records(output/'callable_variant_AF.csv',af)
    write_records(output/'population_pair_AF_difference.csv',differences)
    write_records(output/'same_locus_sequence_similarity.csv',sequence_similarity(rows))
    content=defaultdict(set);by_stratum=defaultdict(list)
    for row in rows:
        content[hashlib.sha256(row['sequence'].encode()).hexdigest()].add(row['donor_id'])
        by_stratum[row['site'],row['split'],str(row['start'])].append(row)
    write_records(output/'input_length_GC_role_summary.csv',[{'site':key[0],'role':key[1],'locus_start':key[2],
        'donors':len({r['donor_id'] for r in group}),'windows':len(group),
        'mean_sequence_length':float(np.mean([len(r['sequence']) for r in group])),
        'mean_GC_fraction':float(np.mean([(r['sequence'].count('G')+r['sequence'].count('C'))/len(r['sequence']) for r in group]))}
        for key,group in sorted(by_stratum.items())])
    write_json(output/'audit.json',{'manifest_sha256':sha256(manifest),'vcf_sha256':sha256(vcf_path),
        'donors':len(people),'windows':len(rows),'unique_raw_sequences':len(content),
        'cross_donor_exact_sequence_groups':sum(len(v)>1 for v in content.values()),'loci':summaries,
        'AF_definition':'alternate_called_alleles / total_called_alleles, per_SNV_and_population',
        'distance_is_not_expression_or_resampled_feature_profile_distance':True,
        'historical_0_58_reproduced':False,'historical_0_58_status':'requires_original_figure_inputs_and_transform',
        'original_190_to_40_embedding_cause_established':False,'new_native_representation_diagnostics_required':True,
        'near_identity_absence_established':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--vcf',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();audit(args.manifest,args.vcf,args.output)
