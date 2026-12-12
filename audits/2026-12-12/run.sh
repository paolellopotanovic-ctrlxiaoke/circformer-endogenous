#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export MPLCONFIGDIR="$PWD/work/plot-cache"
export DEVICE=cuda:0
mkdir -p work results
python code/restore.py
python code/split_audit.py
python code/species.py
python code/human_probes.py
python code/prepare.py
python code/infer.py
DEVICE=cpu python code/check.py
python code/score.py
python code/paired.py
python code/position.py
python code/mirror.py
python code/decompose.py
python code/challenge.py
python code/embed.py
python code/fair.py
python code/verify.py | tee results/verify.txt
python code/assignment_pilot.py
python -m unittest discover -s proposal -v
python code/plot.py
python code/speed.py
python code/bench_fair.py
