import sys, nbformat
from nbclient import NotebookClient
p = sys.argv[1]; wd = sys.argv[2] if len(sys.argv) > 2 else "."
nb = nbformat.read(p, as_version=4)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": wd}}).execute()
nbformat.write(nb, p); print("executed", p)
