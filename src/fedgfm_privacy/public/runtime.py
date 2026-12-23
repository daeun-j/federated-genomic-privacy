"""Select native execution without modifying the user's installed libraries."""
import os


def install(config):
    os.environ.setdefault('CUDA_DEVICE_ORDER','PCI_BUS_ID')
    model=config['backbone']
    if model=='scbert':
        from .scbert_profile import install as install_profile
        install_profile()
    if model=='generator-v2-1.2b':
        os.environ['GENERATOR_NUM_GPUS']='4'
        os.environ['FEDGFM_GENERATOR_FOUR']='1'
        from . import generator_parallel  # Explicit four-GPU autograd placement.
    if config.get('defense')=='soteria':
        from fedgfm_privacy.core.soteria_native_heads import install as install_head
        install_head()
