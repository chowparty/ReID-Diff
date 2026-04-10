import nbformat

nb = nbformat.read("ReID_Diff_NTIRE_InvSR.ipynb", as_version=4)

# Remove only widget metadata (keeps outputs safe)
nb.metadata.pop("widgets", None)

nbformat.write(nb, "ReID_Diff_NTIRE_InvSR.ipynb")