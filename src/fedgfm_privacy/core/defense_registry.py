"""Distinguish manuscript methods, accounted DP, and unvalidated legacy proxies."""
MAIN = ('none', 'leakage_filter', 'advsmooth')
ACCOUNTED_DP = ('donor_cdp', 'donor_ldp')
LEGACY_REQUIRES_REPLICATION = {
    'ldp_fed':'LDP-Fed', 'nbafl':'NbAFL', 'fedsel':'FedSEL',
    'relax_loss':'RelaxLoss', 'soteria':'Soteria',
}


def validate_primary(methods):
    methods = tuple(methods)
    if len(set(methods)) != len(methods) or not set(MAIN).issubset(methods):
        raise ValueError('Main defenses must contain each manuscript method exactly once')
    unsupported = set(methods)-set(MAIN)
    if unsupported:
        raise ValueError('Legacy proxies are not certified paper comparators; use accounted DP branch: '+str(sorted(unsupported)))
    return methods
