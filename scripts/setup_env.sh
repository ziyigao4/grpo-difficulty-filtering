#!/bin/bash
# Creates ~/venv with the versions used in this study and checks the GPU stack.
set -e
PY=${PY:-/opt/pytorch/bin/python}          # DLAMI's Python 3.13; any Python >= 3.11 works
command -v $PY >/dev/null || PY=python3
$PY -c 'import sys; assert sys.version_info >= (3, 11), "need Python >= 3.11"'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
$PY -m venv ~/venv
~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -r "$(dirname "$0")/../requirements.txt"
~/venv/bin/python -c "import torch, vllm, trl, peft; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| vllm', vllm.__version__, '| trl', trl.__version__, '| peft', peft.__version__, '| gpu ok:', torch.cuda.is_available())"
