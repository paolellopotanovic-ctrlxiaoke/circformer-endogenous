#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
  echo "Usage: launch_3090.sh STAGE RECEIPT_DIR --config ... --dataset ... --eligibility ... --output ..." >&2
  exit 2
fi
stage=$1
receipts=$2
shift 2

python - "$stage" "$receipts" <<'PY'
import json
from pathlib import Path
import sys
import torch

stage = int(sys.argv[1])
folder = Path(sys.argv[2])
if stage not in {1, 2, 3}:
    raise SystemExit("Stage must be 1, 2 or 3")
if torch.cuda.device_count() != 3 or any("3090" not in torch.cuda.get_device_name(i) for i in range(3)):
    raise SystemExit("Expected three visible RTX 3090 GPUs")
import flash_attn

for index in range(stage):
    path = folder / f"gate_{index}.json"
    receipt = json.loads(path.read_text())
    if receipt.get("status") != "passed" or receipt.get("scope") != (
        "production_geometry" if index == 0 else f"production_stage_{index}"
    ):
        raise SystemExit(f"Missing applicable passed receipt in {path}")
PY

exec torchrun --standalone --nproc_per_node=3 -m circformer.cli train "$@"
