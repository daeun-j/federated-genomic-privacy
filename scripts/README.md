# Entry points

Use `gsfm.py` or `gefm.py` for the documented workflow. `fedgfm.py` also accepts
the modality as its first argument; the installed command is `fedgfm-privacy`.
`check_release.py` validates the source-only package.

The other files are data preparation, pinned checkpoint download, native input
and integrity helpers called by those stages. They do not form a list of manual
commands to run sequentially. Model-specific processing stays in the shared
Python package. Source data, pretrained weights and experiment outputs are
written to the chosen workspace, outside the checkout.
