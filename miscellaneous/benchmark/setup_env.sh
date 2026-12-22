#!/bin/bash
# Build the benchmark conda env "sunrise-bench" from this checkout (like ci_basic.yml), plus ffsim.
# Usage: bash miscellaneous/benchmark/setup_env.sh [conda_base]   (no argument: the active conda)
set -ex
if [ -n "$1" ]; then source "$1/etc/profile.d/conda.sh"; else eval "$(conda shell.bash hook)"; fi
conda env remove -y -n sunrise-bench || true
conda create -y -n sunrise-bench python=3.12
conda activate sunrise-bench
cd "$(dirname "$0")/../.."
python -m pip install --upgrade pip
pip install fqe --no-deps
pip install git+https://github.com/davibinco/TenCirChem-NG.git
pip install ffsim
pip install matplotlib
pip install .
# tequila's reverse_int_bits asserts nbits <= 32, which stops every backend at H18 (36 qubits);
# reverse the bit string instead above 32 bits
python - <<'PY'
import tequila.utils.bitstrings as b
src = open(b.__file__).read()
old = "    assert nbits <= 32\n"
new = '    if nbits > 32:  # the masks below only reverse 32 bits\n        return int(format(x, f"0{nbits}b")[::-1], 2)\n'
if old in src:
    open(b.__file__, "w").write(src.replace(old, new))
PY
pip freeze > miscellaneous/benchmark/env_$(hostname -s).txt
