#!/usr/bin/env python3
"""Optional local-VLM part/plane hints for the enclosure plane editor.

The deterministic CV pass (``suwmairka.planes.detect_planes``) already proposes
part footprints.  This helper asks a local MLX VLM (Qwen3-VL-4B by default) for
labels and coarse boxes on the rectified board.  Boxes are parsed by the hint
boundary (``parse_part_hints``) and later snapped to the deterministic font
mask by ``suwmairka.planes.merge_plane_hints``; raw VLM boxes never become
exported geometry without human confirmation.

Single-image mode (kept for CLI use):
  HF_HOME=$PWD/.tmp/tools/hf-cache .tmp/tools/mlx-vlm-env/bin/python scripts/detect_planes_llm.py \
    --image .tmp/diag/board/rectified_enhanced.png --report .tmp/diag/board/report.json \
    --out outputs/plane_hints.json

Multi-view manifest mode (used by the app analysis worker):
  ... scripts/detect_planes_llm.py --manifest llm_parts_manifest.json --out llm_part_hints.json
Manifest schema: {"views": {"<name>": {"path": "<image>", "width_mm": 55.0, "height_mm": 18.0}}}
Output: {"schema": "suwmairka.part_hints.v1", "views": {"<name>": {"hints": [...], ...}}, ...}
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from suwmairka.planes import PART_HINT_PROMPT, parse_part_hints


def _load_model(model_name: str, revision: str | None):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    t0 = time.time()
    model, processor = load(model_name, revision=revision)
    config = load_config(model_name, revision=revision)
    return model, processor, config, generate, apply_chat_template, time.time() - t0


def _run_one(model, processor, config, generate, apply_chat_template, image_path: Path, width_mm: float, height_mm: float, max_tokens: int, scaled_dir: Path | None) -> dict:
    from PIL import Image, ImageOps

    t1 = time.time()
    src = image_path
    try:
        if scaled_dir is not None:
            with Image.open(image_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((1280, 1280))
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", image_path.stem).strip("._") or "view"
                dst = scaled_dir / (safe + ".jpg")
                im.save(dst, quality=90)
                src = dst
        prompt = apply_chat_template(processor, config, PART_HINT_PROMPT, num_images=1)
        gen = generate(model, processor, prompt, image=[str(src)], max_tokens=max_tokens, temperature=0.0, verbose=False)
        text = getattr(gen, "text", str(gen))
    except Exception as exc:  # noqa: BLE001
        return {"hints": [], "raw_response": "", "error": f"{type(exc).__name__}: {exc}", "generation_s": round(time.time() - t1, 2)}
    hints = parse_part_hints(text, width_mm, height_mm)
    return {"hints": hints, "raw_response": text, "generation_s": round(time.time() - t1, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--width-mm", type=float, default=0.0)
    ap.add_argument("--height-mm", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-4B-Instruct-4bit")
    ap.add_argument("--revision", default="2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b")
    ap.add_argument("--max-tokens", type=int, default=700)
    args = ap.parse_args()
    if not args.manifest and not args.image:
        ap.error("either --image (with --report or --width-mm/--height-mm) or --manifest is required")

    model, processor, config, generate, apply_chat_template, load_s = _load_model(args.model, args.revision)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        raw_views = manifest.get("views") if isinstance(manifest, dict) else {}
        items: list[tuple[str, Path, float, float]] = []
        if isinstance(raw_views, dict):
            for name, entry in raw_views.items():
                if not isinstance(entry, dict):
                    continue
                path = entry.get("path")
                if not path:
                    continue
                items.append((
                    str(name), Path(str(path)),
                    float(entry.get("width_mm", 0.0) or 0.0),
                    float(entry.get("height_mm", 0.0) or 0.0),
                ))
        scaled_dir: Path | None = Path(tempfile.mkdtemp(prefix="pcb_parts_llm_", dir=str(out.parent)))
        views: dict = {}
        try:
            for name, path, width_mm, height_mm in items:
                result = _run_one(model, processor, config, generate, apply_chat_template, path, width_mm, height_mm, args.max_tokens, scaled_dir)
                views[name] = result
                print(f"{name}: hints={len(result.get('hints', []))} ({result.get('generation_s', 0)}s)", flush=True)
        finally:
            if scaled_dir is not None:
                shutil.rmtree(scaled_dir, ignore_errors=True)
        payload = {
            "schema": "suwmairka.part_hints.v1",
            "model": args.model,
            "revision": args.revision,
            "load_s": round(load_s, 2),
            "views": views,
            "used_for_geometry": False,
            "human_confirmation_required": True,
        }
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({"out": str(out), "views": len(views), "load_s": round(load_s, 2)}))
        return 0

    width_mm, height_mm = args.width_mm, args.height_mm
    if args.report:
        report = json.loads(Path(args.report).read_text())
        board = report["board"]
        width_mm = float(board["width_mm"])
        height_mm = float(board["height_mm"])
    result = _run_one(model, processor, config, generate, apply_chat_template, Path(args.image), width_mm, height_mm, args.max_tokens, None)
    payload = {
        "schema": "suwmairka.part_hints.v1",
        "model": args.model,
        "revision": args.revision,
        "image": str(Path(args.image)),
        "report": args.report or None,
        "board_mm": [width_mm, height_mm],
        "generation_s": result.get("generation_s", 0),
        "load_s": round(load_s, 2),
        "hints": result.get("hints", []),
        "raw_response": result.get("raw_response", ""),
        "used_for_geometry": False,
        "human_confirmation_required": True,
    }
    if result.get("error"):
        payload["error"] = result["error"]
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(out), "hints": len(payload["hints"]), "generation_s": payload["generation_s"], "load_s": round(load_s, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
