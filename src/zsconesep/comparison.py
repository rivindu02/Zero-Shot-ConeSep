"""Metadata-only comparison fairness checks; no torch import."""
from __future__ import annotations

METHOD_FIELDS = {'method','experiment','loss_mode','warmup_epochs','ot_precision','checkpoint_dir','status'}


def matched_configs(first, second):
    if {first.get('method'),second.get('method')} != {'baseline','conesep'}:
        raise ValueError('Need one plain CIR baseline and one full ConeSep model')
    common=[{k:v for k,v in cfg.items() if k not in METHOD_FIELDS} for cfg in [first,second]]
    if common[0] != common[1]:
        different=sorted(k for k in common[0].keys() | common[1].keys() if common[0].get(k)!=common[1].get(k))
        raise ValueError('Comparison training budgets/protocols differ: '+', '.join(different))
    return common[0]


def matched_provenance(first, second):
    for key in ['manifest_sha256','source_image_sha256','upstream_commit','initializer_sha256',
                'trainer_sha256','runtime_sha256','baseline_sha256','common_validator_sha256',
                'backbone_manifest_sha256','bert','preprocess','contamination_screening',
                'contamination_review_sha256','evaluation_scope']:
        if key not in first or first[key] != second.get(key):
            raise ValueError('Comparison data/initialization/code provenance differs: '+key)
    if first.get('contamination_screening') != 'conservative_exclusions_applied' or first.get('evaluation_scope') != ['FashionIQ/val']:
        raise ValueError('Only the explicitly screened FashionIQ-val scope can be evaluated')
