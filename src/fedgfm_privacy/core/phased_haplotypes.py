"""Reconstruct complete explicit VCF alleles in fixed reference windows.

This conservative policy rejects a locus for everyone when any donor has
missing/unphased calls or overlapping called edits. It never resolves a
deletion/SNP conflict by ignoring one of the called alleles.
"""
from __future__ import annotations

from collections import Counter

REPRESENTATION = 'actual_phased_explicit_alleles'


def minimal_edit(start, reference, alternate):
    """Remove identical flanks, preserving the actual reference edit interval."""
    while reference and alternate and reference[0] == alternate[0]:
        start += 1;reference = reference[1:];alternate = alternate[1:]
    while reference and alternate and reference[-1] == alternate[-1]:
        reference = reference[:-1];alternate = alternate[:-1]
    return int(start), reference, alternate


def apply_edits(reference, window_start, edits):
    """Apply (reference-coordinate start, REF, ALT) without cropping or padding."""
    edits=sorted(edits);cursor=0;pieces=[];last_edit=None
    for start,ref,alt in edits:
        left=int(start)-int(window_start);right=left+len(ref)
        if left<0 or right>len(reference):raise ValueError('Called allele crosses reference window boundary')
        if left<cursor or (last_edit is not None and not ref and not last_edit[1] and start==last_edit[0]):
            raise ValueError('Overlapping called allele edits require an explicit resolution policy')
        if reference[left:right]!=ref:raise ValueError('Called allele REF disagrees with source reference')
        pieces.extend((reference[cursor:left],alt));cursor=right;last_edit=(start,ref,alt)
    pieces.append(reference[cursor:])
    return ''.join(pieces)


def reconstruct_locus(vcf, fasta, chromosome, start, end, donors):
    """Return all donors' two complete phased explicit-allele sequences.

    Every record overlapping the window is checked, including homozygous
    reference calls. Symbolic alleles and missing GTs reject the whole locus.
    The resulting sequence lengths may differ from the reference span.
    """
    chrom=str(chromosome);start=int(start);end=int(end);donors=list(donors)
    vc=next((c for c in (chrom,'chr'+chrom) if c in vcf.header.contigs),None)
    fc=next((c for c in (chrom,'chr'+chrom) if c in fasta.references),None)
    if vc is None or fc is None:raise ValueError('Requested chromosome absent from VCF or FASTA')
    if len(donors)!=len(set(donors)) or not set(donors)<=set(vcf.header.samples):
        raise ValueError('Reconstruction requires unique source VCF donor IDs')
    reference=fasta.fetch(fc,start,end).upper()
    if len(reference)!=end-start or set(reference)-set('ACGT'):
        raise ValueError('Reference window must contain the complete ACGT coordinate span')
    edits=[[] for _ in range(2*len(donors))];counts=[Counter() for _ in edits];audit=Counter()
    phase_sets=[set() for _ in donors]
    for record in vcf.fetch(vc,start,end):
        alleles=tuple((a or '').upper() for a in record.alleles or ())
        if not alleles or any(not a or set(a)-set('ACGT') for a in alleles):
            raise ValueError('Symbolic or unresolved sequence alleles in candidate locus')
        if record.start<start or record.start+len(alleles[0])>end:
            raise ValueError('VCF REF span crosses candidate window boundary')
        if reference[record.start-start:record.start-start+len(alleles[0])]!=alleles[0]:
            raise ValueError('VCF REF disagrees with source FASTA')
        kind=('snp' if all(len(a)==1 for a in alleles) else
              'mnv' if len({len(a) for a in alleles})==1 else 'indel')
        audit['variant_records']+=1;audit[kind+'_records']+=1
        allele_edits=[minimal_edit(record.start,alleles[0],a) for a in alleles]
        for i,donor in enumerate(donors):
            call=record.samples[donor];gt=call.get('GT')
            if gt is None or len(gt)!=2 or None in gt:
                raise ValueError('Missing or non-diploid GT in candidate locus')
            if not call.phased:
                raise ValueError('Unphased GT in candidate locus')
            if 'PS' in record.format and call.get('PS') is not None:
                phase_sets[i].add(str(call.get('PS')))
                if len(phase_sets[i])>1:raise ValueError('Multiple explicit phase sets in candidate locus')
            if any(type(a) is not int or not 0<=a<len(alleles) for a in gt):
                raise ValueError('Out-of-range GT allele in candidate locus')
            audit['fully_called_phased_diploid_GT_calls']+=1
            for hap,a in enumerate(gt):
                if a:
                    index=2*i+hap;edits[index].append(allele_edits[a])
                    counts[index]['applied_variant_count']+=1
                    counts[index]['applied_'+kind+'_count']+=1
                    audit['nonreference_allele_copies']+=1
                    if kind!='snp':audit['non_SNP_nonreference_allele_copies']+=1
    sequences=[apply_edits(reference,start,e) for e in edits]
    lengths=[len(s) for s in sequences]
    audit.update({'donors':len(donors),'haplotype_slots':len(sequences),
                  'sequence_length_min':min(lengths),'sequence_length_max':max(lengths),
                  'haplotype_slots_with_length_difference':sum(n!=end-start for n in lengths)})
    for key in ('snp_records','indel_records','mnv_records','non_SNP_nonreference_allele_copies'):
        audit.setdefault(key,0)
    for count in counts:
        for key in ('applied_variant_count','applied_snp_count','applied_indel_count','applied_mnv_count'):
            count.setdefault(key,0)
    return {'reference_sequence':reference,
            'sequences':[sequences[2*i:2*i+2] for i in range(len(donors))],
            'per_haplotype_counts':[[dict(counts[2*i+h]) for h in (0,1)] for i in range(len(donors))],
            'variant_audit':dict(audit)}
