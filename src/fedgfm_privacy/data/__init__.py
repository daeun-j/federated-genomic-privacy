"""Public-data download and federated-client construction utilities."""

from importlib import import_module

__all__ = [
    "build_gsfm_windows",
    "download_cellxgene",
    "download_files",
    "partition_gefm_clients",
    "read_superpopulation_panel",
]

_MODULE_BY_NAME = {
    "download_cellxgene": "gefm",
    "partition_gefm_clients": "gefm",
    "build_gsfm_windows": "gsfm",
    "download_files": "gsfm",
    "read_superpopulation_panel": "gsfm",
}


def __getattr__(name: str):
    if name not in _MODULE_BY_NAME:
        raise AttributeError(name)
    return getattr(import_module(f".{_MODULE_BY_NAME[name]}", __name__), name)

