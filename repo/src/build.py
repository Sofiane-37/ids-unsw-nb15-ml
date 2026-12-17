import sys, jupytext
n = sys.argv[1]
jupytext.write(jupytext.read(f"src/{n}.py", fmt="py:percent"), f"notebooks/{n}.ipynb"); print("built", n)
