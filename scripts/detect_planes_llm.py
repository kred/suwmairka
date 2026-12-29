#!/usr/bin/env python3
"""Optional local-VLM part/plane hints for the enclosure plane editor.

The deterministic CV pass (``pcbrebuild.planes.detect_planes``) already proposes
part footprints.  This helper asks a local MLX VLM (Qwen3-VL-4B by default) for
labels and coarse boxes on the rectified board.  Boxes are parsed by the hint
boundary (``parse_part_hints``) and later snapped to the deterministic image
mask by ``pcbrebuild.planes.merge_plane_hints``; raw VLM boxes never become
exported geometry without human confirmation.

Run in the project-local MLX environment:
  HF_HOME=$PWD/.tmp/tools/hf-cache .tmp/tools/mlx-vlm-env/bin/python scripts/detect_planes_llm.py \
    --image .tmp/diag/board/rectified_enhanced.png --report .tmp/diag/board/report.json \
    --out outputs/plane_hints.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pcbrebuild.planes import PART_HINT_PROMPT, parse_part_hints


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-4B-Instruct-4bit")
    ap.add_argument("--revision", default="2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b")
    ap.add_argument("--max-tokens", type=int, default=700)
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text())
    board = report["board"]
    width_mm, height_mm = float(board["width_mm"]), float(board["height_mm"])

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    t0 = time.time()
    model, processor = load(args.model, revision=args.revision)
    config = load_config(args.model, revision=args.revision)
    load_s = time.time() - t0
    prompt = apply_chat_template(processor, config, PART_HINT_PROMPT, num_images=1)
    t1 = time.time()
    gen = generate(model, processor, prompt, image=[args.image], max_tokens=args.max_tokens, temperature=0.0, verbose=False)
    gen_s = time.time() - t1
    text = getattr(gen, "text", str(gen))
    hints = parse_part_hints(text, width_mm, height_mm)
    payload = {
        "schema": "pcbrebuild.part_hints.v1",
        "model": args.model,
        "revision": args.revision,
        "image": str(Path(args.image)),
        "report": str(Path(args.report)),
        "board_mm": [width_mm, height_mm],
        "generation_s": round(gen_s, 2),
        "load_s": round(load_s, 2),
        "hints": hints,
        "raw_response": text,
        "used_for_geometry": False,
        "human_confirmation_required": True,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(out), "hints": len(hints), "generation_s": round(gen_s, 2), "load_s": round(load_s, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
