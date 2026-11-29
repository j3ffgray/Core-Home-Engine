"""Stand-in for ``python -m torch.distributed.run``: drops the launcher's own flags and runs the script."""

import runpy
import sys

args = [a for a in sys.argv[1:] if not a.startswith(("--nproc_per_node", "--master_port", "--nnodes"))]
sys.argv = args
runpy.run_path(args[0], run_name="__main__")
