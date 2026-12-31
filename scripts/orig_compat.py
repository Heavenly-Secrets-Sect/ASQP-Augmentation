"""Starts the released main.py with transformers 4.0.0 and pytorch_lightning 0.8.1 on a PyTorch that knows current GPUs.
It puts back a name that newer PyTorch removed and the TF32 matrix products that PyTorch 1.7 to 1.11 used by default on GPUs that have them;
nothing here touches the model, the loss, the optimiser or the data.
    cd <code>; python /repo_src/scripts/orig_compat.py main.py --task asqp ...
"""
import runpy
import sys

import torch
import torch.optim.lr_scheduler as s

if not hasattr(s, "SAVE_STATE_WARNING"):
    s.SAVE_STATE_WARNING = ""  # text of a warning, used by transformers.trainer only (not used here)
torch.backends.cuda.matmul.allow_tf32 = True
sys.argv = sys.argv[1:]
sys.path[0] = "."
runpy.run_path(sys.argv[0], run_name="__main__")
