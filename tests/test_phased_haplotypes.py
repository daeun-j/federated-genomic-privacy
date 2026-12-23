"""Actual VCF/FASTA tests for full explicit-allele haplotypes, without models."""
import gzip
from pathlib import Path

import pysam
import pytest

from fedgfm_privacy.core.phased_haplotypes import apply_edits,minimal_edit,reconstruct_locus


def test_full_indel_edits_preserve_sequence_and_change_length():
    reference='ACGTACGT'
    # Substitute C, insert GG after original position four, delete CG at six.
    edits=[(1,'C','T'),(4,'','GG'),(5,'CG','')]
    assert apply_edits(reference,0,edits)=='ATGTGGAT'
    assert apply_edits(reference,0,[(4,'','GG')])=='ACGTGGACGT'
    assert apply_edits(reference,0,[(4,'AC','')])=='ACGTGT'


def test_minimal_edit_removes_shared_anchor_without_losing_indel():
    assert minimal_edit(10,'AT','A')==(11,'T','')
    assert minimal_edit(10,'A','AGG')==(11,'','GG')
    assert minimal_edit(10,'ACGT','ATGT')==(11,'C','T')


@pytest.mark.parametrize('edits',[
    [(0,'ACG',''),(1,'C','T')],[(2,'','A'),(2,'','T')],[(7,'TA','')],[(0,'TT','A')],
])
def test_ambiguous_or_invalid_edits_are_rejected(edits):
    with pytest.raises(ValueError):apply_edits('ACGTACGT',0,edits)


def make_sources(tmp_path,records):
    fasta=tmp_path/'source.fa';fasta.write_text('>1\n'+'ACGT'*100+'\n');pysam.faidx(str(fasta))
    vcf=tmp_path/'source.vcf';vcf.write_text(
        '##fileformat=VCFv4.2\n##contig=<ID=1,length=400>\n'
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\td0\td1\n'+
        ''.join('1\t'+r+'\n' for r in records))
    gz=tmp_path/'source.vcf.gz';pysam.tabix_compress(str(vcf),str(gz));pysam.tabix_index(str(gz),preset='vcf')
    return gz,fasta


def test_actual_multiallelic_phased_vcf_reconstruction_matches_hand_sequence(tmp_path):
    vcf,fasta=make_sources(tmp_path,[
        '2\t.\tC\tT,G\t.\tPASS\t.\tGT\t1|2\t0|1',
        '4\t.\tT\tTAA\t.\tPASS\t.\tGT\t0|1\t1|0',
        '6\t.\tCGT\tC\t.\tPASS\t.\tGT\t1|0\t0|1',
    ])
    with pysam.VariantFile(vcf) as v,pysam.FastaFile(fasta) as f:r=reconstruct_locus(v,f,'1',0,12,['d0','d1'])
    assert r['reference_sequence']=='ACGTACGTACGT'
    assert r['sequences']==[['ATGTACACGT','AGGTAAACGTACGT'],['ACGTAAACGTACGT','ATGTACACGT']]
    assert r['variant_audit']['fully_called_phased_diploid_GT_calls']==6
    assert r['variant_audit']['snp_records']==1 and r['variant_audit']['indel_records']==2
    assert r['per_haplotype_counts'][0][0]=={'applied_variant_count':2,'applied_snp_count':1,'applied_indel_count':1,'applied_mnv_count':0}


@pytest.mark.parametrize('record',[
    '2\t.\tC\tT\t.\tPASS\t.\tGT\t0/1\t0|1',
    '2\t.\tC\tT\t.\tPASS\t.\tGT\t.|1\t0|1',
    '2\t.\tC\t<DEL>\t.\tPASS\t.\tGT\t0|1\t0|1',
    '2\t.\tG\tT\t.\tPASS\t.\tGT\t0|1\t0|1',
])
def test_source_gt_symbolic_and_ref_errors_reject_everyones_locus(tmp_path,record):
    vcf,fasta=make_sources(tmp_path,[record])
    with pysam.VariantFile(vcf) as v,pysam.FastaFile(fasta) as f:
        with pytest.raises(ValueError):reconstruct_locus(v,f,'1',0,12,['d0','d1'])


def test_called_deletion_and_covered_snp_are_not_silently_resolved(tmp_path):
    vcf,fasta=make_sources(tmp_path,[
        '5\t.\tACG\tA\t.\tPASS\t.\tGT\t1|0\t0|0',
        '6\t.\tC\tT\t.\tPASS\t.\tGT\t1|0\t0|0',
    ])
    with pysam.VariantFile(vcf) as v,pysam.FastaFile(fasta) as f:
        with pytest.raises(ValueError,match='Overlapping'):reconstruct_locus(v,f,'1',0,12,['d0','d1'])
