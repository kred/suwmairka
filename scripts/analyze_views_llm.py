#!/usr/bin/env python3
"""Local-VLM view role and connector hints for the multi-view plane project.

Runs a local MLX VLM (Qwen3-VL-4B by default) once per photo and writes a JSON
view-hint artifact consumed by ``PlaneProject.apply_llm_hints``.  Raw VLM
boxes/roles are hints only: roles can be overridden manually, connector boxes
are merged/snapped onto deterministic CV features and stay unconfirmed until
the user edits/saves them.

Example:
  HF_HOME=$PWD/.tmp/tools/hf-cache .tmp/tools/mlx-vlm-env/bin/python \
    scripts/analyze_views_llm.py --out .tmp/views.json \
    --photos photos/*.jpg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ROLES = {"top", "bottom", "front", "back", "left", "right"}
PROMPT = (
    "This is a PREPROCESSED orthographic plane image of a small PCB power-bank assembly for enclosure design: the plane "
    "is rectified with a margin around the PCB edge (so connectors/USB sockets may protrude outside the green board area); "
    "include connectors even when they sit outside the PCB outline, and keep the PCB edge as the outline. "
    "Classify which orthographic plane it is: top = flat green PCB component side; bottom = flat solder/battery side; "
    "front = connector edge viewed mostly face-on (USB-A and USB-C openings side by side); back = opposite edge; "
    "left/right = edge-on side views perpendicular to the connector edge showing height/depth. "
    "Return ONLY one JSON object, no markdown/prose, with keys: "
    'role (top|bottom|front|back|left|right), rotation_deg (0/90/180/270 to make it upright landscape), '
    'frame ("plane"), outline_bbox ([x0,y0,x1,y1] normalized 0..1000), '
    'outline_points (ordered clockwise polygon list of [x,y] normalized 0..1000, up to 40 points, tracing the PCB '
    'outer edge including clipped/concave cut corners and notches; exclude connector bodies, components, wires and unrelated items from the outline), '
    'connectors (for top/bottom planes list the visible connector bodies: array of at most 6 objects '
    '{label, kind, bbox:[x0,y0,x1,y1], height_mm} normalized 0..1000 where height_mm is the estimated height above '
    'the PCB surface in mm, e.g. 12.0 for USB-A, 3.2 for USB-C; empty for side planes), '
    'outline_candidate (top|bottom|both; which side should be trusted most for the PCB outline — use bottom when the top outline is heavily hidden by connectors/components, top when bottom is occluded, or both when they complement each other), '
    'ignored_elements (short strings naming unrelated elements you ignored, e.g. wires, hands, mat, battery), '
    'notes (one short sentence). Use coordinates 0..1000, x right, y down. Do not repeat the same connector or point.'
)

# Focused prompts used by the default split two-call profile: the 4B model is
# far more reliable when it only has to emit a small JSON object per call.
CLASSIFY_PROMPT = (
    "This is a PREPROCESSED orthographic plane image of a small PCB power-bank assembly for enclosure design. "
    "Classify which orthographic plane it is: "
    "top = PCB board viewed from directly above — green component side, traces, chips; "
    "USB/connector BODIES may be visible pointing upward but the board surface dominates; "
    "bottom = PCB board viewed from directly below — solder joints, battery pack, bare PCB; "
    "front = edge-on view of the connector wall — the board is seen at its THIN EDGE and you "
    "can see DIRECTLY INTO the USB socket openings (not down on the connector body); "
    "back = opposite thin edge, no or few connectors; "
    "left/right = thin-edge side views perpendicular to the connector wall, showing board height/depth. "
    "Key rule: if the PCB board area fills most of the image with components/solder visible from "
    "above or below, it is top or bottom — even if USB connectors are prominent. "
    "Use front/back/left/right ONLY when you see the board's thin height edge, not its flat face. "
    "Return ONLY one JSON object, no markdown/prose, with keys: "
    'role (top|bottom|front|back|left|right), rotation_deg (0/90/180/270 to make it upright landscape), '
    'frame ("plane"), outline_candidate (top|bottom|both; which side should be trusted most for the PCB outline), '
    'ignored_elements (short strings naming unrelated elements you ignored, e.g. wires, hands, mat, battery), '
    'notes (one short sentence). No extra keys.'
)
STRUCTURE_PROMPT = (
    "This is a PREPROCESSED orthographic plane image of a small PCB power-bank assembly for enclosure design: the plane "
    "is rectified with a margin around the PCB edge (so connectors/USB sockets may protrude outside the green board area); "
    "include connectors even when they sit outside the PCB outline, and keep the PCB edge as the outline. "
    "Return ONLY one JSON object, no markdown/prose, with keys: "
    'outline_bbox ([x0,y0,x1,y1] normalized 0..1000), '
    'outline_points (ordered clockwise polygon list of [x,y] normalized 0..1000, up to 40 points, tracing the PCB '
    'outer edge including clipped/concave cut corners and notches; exclude connector bodies, components, wires and unrelated items from the outline), '
    'connectors (for top/bottom planes list the visible connector bodies: array of at most 6 objects '
    '{label, kind, bbox:[x0,y0,x1,y1], height_mm} normalized 0..1000 where height_mm is the estimated height above '
    'the PCB surface in mm, e.g. 12.0 for USB-A, 3.2 for USB-C; return [] for side planes). '
    "Use coordinates 0..1000, x right, y down. Do not repeat the same connector or point."
)
SIDE_VERIFY_PROMPT = (
    "Image 1 is a top-down view of a printed circuit board. Image 2 is an edge-on side photo of the same board. "
    "On the top view (image 1) the four board edges are: front = top edge, back = bottom edge, left = left edge, right = right edge. "
    'Which board edge does image 2 show? Return ONLY a JSON object {"role": "front"|"back"|"left"|"right"}, no prose.'
)


def default_prompt_profile(model: str) -> str:
    """Pick a prompt profile from the model name (small models get minimal)."""
    name = str(model or "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*B\b", name, re.I)
    if m:
        try:
            return "minimal" if float(m.group(1)) <= 2.0 else "standard"
        except ValueError:
            pass
    m = re.search(r"(\d+(?:\.\d+)?)\s*M\b", name, re.I)
    if m:
        try:
            return "minimal" if float(m.group(1)) <= 2000.0 else "standard"
        except ValueError:
            pass
    return "standard"


def _clamp_height(value: object) -> float | None:
    try:
        h = float(value)
    except (TypeError, ValueError):
        return None
    if h != h or h <= 0.0 or h > 100.0:  # NaN or out of range
        return None
    return round(h, 2)


def merge_hints(primary: dict, secondary: dict) -> dict:
    """Merge classify-call and structure-call hint dicts (primary wins conflicts)."""
    out: dict = {
        "role": "unknown",
        "rotation_deg": 0,
        "frame": "plane",
        "outline_candidate": "",
        "outline_bbox_norm": None,
        "outline_points": [],
        "connectors": [],
        "ignored_elements": [],
        "notes": "",
    }
    out.update(primary or {})
    sec = secondary or {}
    for key in ("role", "outline_candidate", "notes"):
        if not out.get(key) or out.get(key) == "unknown":
            if sec.get(key) and sec.get(key) != "unknown":
                out[key] = sec[key]
    if out.get("rotation_deg") in (None, 0) and sec.get("rotation_deg"):
        out["rotation_deg"] = sec["rotation_deg"]
    if not out.get("frame") and sec.get("frame"):
        out["frame"] = sec["frame"]
    if not out.get("outline_bbox_norm") and sec.get("outline_bbox_norm"):
        out["outline_bbox_norm"] = sec["outline_bbox_norm"]
    if not out.get("outline_points") and sec.get("outline_points"):
        out["outline_points"] = sec["outline_points"]
    if not out.get("connectors") and sec.get("connectors"):
        out["connectors"] = sec["connectors"]
    if not out.get("ignored_elements") and sec.get("ignored_elements"):
        out["ignored_elements"] = sec["ignored_elements"]
    return out


def should_run_structure(profile: str, key: str, project_role: str, hint_role: str) -> bool:
    """Whether the split-profile structure call should run for this view.

    Trust the project-known role (CV already classified the view); fall back to
    the VLM-classified role when the manifest has no project role (e.g. --photos).
    """
    if profile == "standard" and key == "structure":
        effective_role = project_role or hint_role or ""
        return effective_role in ("top", "bottom")
    return True


def parse_side_verify(text: str) -> str:
    role_m = re.search(r'"role"\s*:\s*"([a-zA-Z]+)"', re.sub(r"```(?:json)?", "", str(text or "")).strip())
    if role_m:
        role = role_m.group(1).lower()
        if role in {"front", "back", "left", "right"}:
            return role
    # Fallback: plain word answer.
    low = str(text or "").lower()
    for role in ("front", "back", "left", "right"):
        if low.strip().strip(".") == role:
            return role
    return ""


def parse_view_hint(text: str) -> dict:
    clean = re.sub(r"```(?:json)?", "", str(text or "")).strip().strip("` \n")
    out: dict = {"role": "unknown", "rotation_deg": 0, "frame": "plane", "outline_candidate": "", "outline_bbox_norm": None, "outline_points": [], "connectors": [], "ignored_elements": [], "notes": ""}
    role_m = re.search(r'"role"\s*:\s*"([a-zA-Z]+)"', clean)
    if role_m and role_m.group(1).lower() in ROLES:
        out["role"] = role_m.group(1).lower()
    rot_m = re.search(r'"rotation_deg"\s*:\s*"?(\d{1,3})"?', clean)
    if rot_m:
        try:
            out["rotation_deg"] = int(rot_m.group(1)) % 360
        except ValueError:
            pass
    cand_m = re.search(r'"outline_candidate"\s*:\s*"(top|bottom|both|combined)"', clean, re.I)
    if cand_m:
        out["outline_candidate"] = "combined" if cand_m.group(1).lower() == "combined" else cand_m.group(1).lower()
    ob_m = re.search(r'"outline_bbox"\s*:\s*\[([^\]]{5,80})\]', clean)
    if ob_m:
        try:
            vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", ob_m.group(1))[:4]]
            if len(vals) == 4 and 0 <= vals[0] < vals[2] <= 1000 and 0 <= vals[1] < vals[3] <= 1000:
                out["outline_bbox_norm"] = vals
        except ValueError:
            pass
    # Ordered outline polygon points (up to 60 pairs) after "outline_points".
    op_m = re.search(r'"outline_points"\s*:\s*\[(.*?)\]\s*,\s*"', clean, re.S)
    if not op_m:
        op_m = re.search(r'"outline_points"\s*:\s*\[(.*)\]', clean, re.S)
    if op_m:
        body = op_m.group(1)
        pairs = re.findall(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", body)
        if pairs:
            flat = [float(v) for pair in pairs for v in pair]
        else:
            flat = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", body)]
        pts = []
        for i in range(0, len(flat) - 1, 2):
            x, y = flat[i], flat[i + 1]
            if max(abs(x), abs(y)) > 1.5:
                x, y = x / 1000.0, y / 1000.0
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                pts.append([round(x, 4), round(y, 4)])
        out["outline_points"] = pts[:60]
    ign_m = re.search(r'"ignored_elements"\s*:\s*\[(.*?)\]', clean, re.S)
    if ign_m:
        out["ignored_elements"] = [s[:40] for s in re.findall(r'"([^"]+)"', ign_m.group(1))][:8]
    note_m = re.search(r'"notes"\s*:\s*"([^"]{0,160})"', clean)
    if note_m:
        out["notes"] = note_m.group(1).strip()
    # Scan connector-like JSON objects tolerantly (truncated/looping outputs).
    seen: set[tuple] = set()
    for m in re.finditer(r"\{[^{}]*\}", clean):
        chunk = m.group(0)
        if '"bbox"' not in chunk or '"role"' in chunk:
            continue
        label_m = re.search(r'"label"\s*:\s*"([^"]+)"', chunk)
        box_m = re.search(r'"bbox"\s*:\s*\[([^\]]+)\]', chunk)
        kind_m = re.search(r'"kind"\s*:\s*"([^"]+)"', chunk)
        if not box_m:
            continue
        try:
            vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", box_m.group(1))[:4]]
        except ValueError:
            continue
        if len(vals) != 4:
            continue
        x0, x1 = sorted((max(0.0, min(1000.0, vals[0])), max(0.0, min(1000.0, vals[2]))))
        y0, y1 = sorted((max(0.0, min(1000.0, vals[1])), max(0.0, min(1000.0, vals[3]))))
        if x1 - x0 < 15 or y1 - y0 < 15:
            continue
        label = (label_m.group(1) if label_m else "Connector")[:40]
        kind = (kind_m.group(1).lower() if kind_m else "connector")
        key = (label.lower(), int(x0), int(y0), int(x1), int(y1))
        if key in seen:
            continue
        seen.add(key)
        conf_m = re.search(r'"confidence"\s*:\s*"?(\d+(?:\.\d+)?)"?', chunk)
        try:
            conf = float(conf_m.group(1)) if conf_m else 0.6
        except (TypeError, ValueError):
            conf = 0.6
        if conf != conf or conf <= 0.0 or conf > 1.0:
            conf = 0.6
        entry = {"label": label, "kind": kind, "bbox_norm": [x0, y0, x1, y1], "confidence": round(conf, 2)}
        height_m = re.search(r'"height_mm"\s*:\s*"?(\d+(?:\.\d+)?)"?', chunk)
        if height_m:
            height = _clamp_height(height_m.group(1))
            if height is not None:
                entry["height_mm"] = height
        out["connectors"].append(entry)
        if len(out["connectors"]) >= 8:
            break
    return out


def map_hint_to_content(hint: dict, content: list[float] | None) -> dict:
    """Map normalized coordinates from padded canvas to the plane content box."""
    if not content or len(content) != 4:
        return hint
    x0, y0, x1, y1 = (float(v) for v in content)
    sx, sy = max(1e-6, x1 - x0), max(1e-6, y1 - y0)

    def map01(u: float, v: float) -> tuple[float, float] | None:
        mx, my = (u - x0) / sx, (v - y0) / sy
        if -0.02 <= mx <= 1.02 and -0.02 <= my <= 1.02:
            return max(0.0, min(1.0, mx)), max(0.0, min(1.0, my))
        return None

    pts = []
    for p in hint.get("outline_points") or []:
        q = map01(float(p[0]), float(p[1]))
        if q is not None:
            pts.append([round(q[0], 4), round(q[1], 4)])
    hint["outline_points"] = pts
    conns = []
    for c in hint.get("connectors") or []:
        box = c.get("bbox_norm") or []
        if len(box) != 4:
            continue
        a, b, cc, d = (float(v) / 1000.0 for v in box)
        # Map four corners by mapping bbox through content transform.
        q0 = map01(a, b)
        q1 = map01(cc, d)
        if q0 is None or q1 is None:
            continue
        c["bbox_norm"] = [round(q0[0] * 1000, 1), round(q0[1] * 1000, 1), round(q1[0] * 1000, 1), round(q1[1] * 1000, 1)]
        conns.append(c)
    hint["connectors"] = conns
    ob = hint.get("outline_bbox_norm")
    if isinstance(ob, list) and len(ob) == 4:
        q0 = map01(float(ob[0]) / 1000.0, float(ob[1]) / 1000.0)
        q1 = map01(float(ob[2]) / 1000.0, float(ob[3]) / 1000.0)
        if q0 is not None and q1 is not None:
            hint["outline_bbox_norm"] = [round(q0[0] * 1000, 1), round(q0[1] * 1000, 1), round(q1[0] * 1000, 1), round(q1[1] * 1000, 1)]
    return hint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", nargs="*", default=[])
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mlx-community/Qwen3-VL-4B-Instruct-4bit")
    ap.add_argument("--revision", default="2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b")
    ap.add_argument("--max-tokens", type=int, default=420)
    ap.add_argument("--prompt-profile", choices=["auto", "minimal", "standard", "full"], default="auto",
                    help="minimal: role+rotation only; standard: split classify + structure calls; full: one monolithic JSON")
    ap.add_argument("--verify-side-manifest", default="",
                    help="JSON manifest {top: {path}, sides: {name: {path}}} to verify side-view roles with two images")
    args = ap.parse_args()

    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    t0 = time.time()
    model, processor = load(args.model, revision=args.revision)
    config = load_config(args.model, revision=args.revision)
    load_s = time.time() - t0
    from PIL import Image, ImageOps

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scaled_dir = Path(tempfile.mkdtemp(prefix="pcb_view_llm_", dir=str(out.parent)))

    def _save_scaled(source: Path, stem: str, suffix: str = "") -> Path:
        with Image.open(source) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((1280, 1280))
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "view"
            scaled = scaled_dir / (f"{safe_stem}{suffix}.jpg")
            im.save(scaled, quality=90)
        return scaled

    # -- side-role verification mode (top view + side photo in one prompt) ----
    if args.verify_side_manifest:
        manifest = json.loads(Path(args.verify_side_manifest).read_text(encoding="utf-8"))
        top_entry = manifest.get("top") if isinstance(manifest, dict) else None
        top_path = top_entry.get("path") if isinstance(top_entry, dict) else (str(top_entry) if top_entry else "")
        sides = manifest.get("sides") if isinstance(manifest, dict) else {}
        verified: dict = {}
        raw_verify: dict = {}
        if top_path and isinstance(sides, dict):
            try:
                top_scaled = str(_save_scaled(Path(top_path), "top", "_verify"))
            except Exception as exc:  # noqa: BLE001
                top_scaled = ""
                raw_verify["error"] = f"{type(exc).__name__}: {exc}"
            if top_scaled:
                verify_prompt = apply_chat_template(processor, config, SIDE_VERIFY_PROMPT, num_images=2)
                for name, entry in sides.items():
                    side_path = entry.get("path") if isinstance(entry, dict) else str(entry)
                    if not side_path:
                        continue
                    t1 = time.time()
                    try:
                        side_scaled = str(_save_scaled(Path(side_path), str(name), "_verify_side"))
                        gen = generate(model, processor, verify_prompt, image=[top_scaled, side_scaled],
                                       max_tokens=40, temperature=0.0, verbose=False)
                        text = getattr(gen, "text", str(gen))
                        role = parse_side_verify(text)
                    except Exception as exc:  # noqa: BLE001
                        text, role = "", ""
                        raw_verify[str(name)] = {"error": f"{type(exc).__name__}: {exc}"}
                    verified[str(name)] = {"role": role or "unknown", "seconds": round(time.time() - t1, 2)}
                    raw_verify.setdefault(str(name), {}).update({"raw_response": text})
                    print(f"{name}: verified role={role or 'unknown'} ({time.time()-t1:.1f}s)", flush=True)
        payload = {
            "schema": "suwmairka.side_role_verify.v1",
            "model": args.model,
            "revision": args.revision,
            "load_s": round(load_s, 2),
            "used_for_geometry": False,
            "human_confirmation_required": True,
            "views": verified,
            "raw": raw_verify,
        }
        shutil.rmtree(scaled_dir, ignore_errors=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({"out": str(out), "views": len(verified), "load_s": round(load_s, 2)}))
        return 0

    profile = args.prompt_profile
    if profile == "auto":
        profile = default_prompt_profile(args.model)
    if profile == "minimal":
        prompts = [("classify", CLASSIFY_PROMPT, min(100, args.max_tokens))]
    elif profile == "standard":
        # Call 1 is deliberately tiny (role/rotation only).  Call 2 runs only
        # for plan views, so side photos never pay for outline/connector JSON.
        prompts = [
            ("classify", CLASSIFY_PROMPT, 100),
            ("structure", STRUCTURE_PROMPT, max(int(args.max_tokens), 420)),
        ]
    else:
        prompts = [("full", PROMPT, max(int(args.max_tokens), 800))]
    formatted_prompts = {
        key: apply_chat_template(processor, config, prompt_text, num_images=1)
        for key, prompt_text, _tokens in prompts
    }

    views: dict = {}
    raw_log: dict = {}
    items: list[tuple[str, str, list[float] | None, list[float] | None, str]] = []
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        raw_views = manifest.get("views") if isinstance(manifest, dict) else {}
        if isinstance(raw_views, dict):
            for name, entry in raw_views.items():
                path = entry.get("path") if isinstance(entry, dict) else str(entry)
                content = entry.get("content_norm") if isinstance(entry, dict) else None
                frame = entry.get("frame_mm") if isinstance(entry, dict) else None
                project_role = str(entry.get("project_role") or "") if isinstance(entry, dict) else ""
                if path:
                    items.append((str(name), str(path), content, frame, project_role))
    for photo in args.photos:
        items.append((Path(photo).name, str(photo), None, None, ""))
    for name, path, content, frame, project_role in items:
        p = Path(path)
        t1 = time.time()
        texts: dict[str, str] = {}
        try:
            scaled = _save_scaled(p, Path(name).stem)
            hint: dict = {}
            for key, _prompt_text, max_tokens in prompts:
                if not should_run_structure(profile, key, project_role, str(hint.get("role") or "")):
                    continue
                gen = generate(model, processor, formatted_prompts[key], image=[str(scaled)],
                               max_tokens=max_tokens, temperature=0.0, verbose=False)
                text = getattr(gen, "text", str(gen))
                texts[key] = text
                parsed = parse_view_hint(text)
                hint = parsed if key == "full" else merge_hints(hint, parsed)
        except Exception as exc:  # noqa: BLE001
            raw_log[name] = {"error": f"{type(exc).__name__}: {exc}", "generation_s": round(time.time() - t1, 2)}
            views[name] = {"role": "unknown", "rotation_deg": 0, "connectors": []}
            continue
        if content:
            hint = map_hint_to_content(hint, content)
            hint["frame"] = "plane"
        if isinstance(frame, (list, tuple)) and len(frame) == 4:
            try:
                vals = [float(v) for v in frame]
                if all(v == v for v in vals) and vals[2] > 0 and vals[3] > 0:
                    hint["frame_mm"] = [round(v, 3) for v in vals]
            except (TypeError, ValueError):
                pass
        raw_log[name] = {
            "raw_response": texts.get("full") or texts.get("classify", ""),
            "raw_responses": texts,
            "prompt_profile": profile,
            "source_image": str(path),
            "content_norm": content,
            "frame_mm": hint.get("frame_mm"),
            "generation_s": round(time.time() - t1, 2),
        }
        views[name] = hint
        vlm_role = hint.get("role", "unknown")
        role_note = f" (project: {project_role})" if project_role and project_role != vlm_role else ""
        print(
            f"{name}: role={vlm_role}{role_note} "
            f"outline_pts={len(hint.get('outline_points') or [])} "
            f"connectors={len(hint.get('connectors') or [])} "
            f"ignored={len(hint.get('ignored_elements') or [])} ({time.time()-t1:.1f}s)",
            flush=True,
        )
    payload = {
        "schema": "suwmairka.view_hints.v1",
        "model": args.model,
        "revision": args.revision,
        "load_s": round(load_s, 2),
        "prompt_profile": profile,
        "used_for_geometry": False,
        "human_confirmation_required": True,
        "views": views,
        "raw": raw_log,
    }
    shutil.rmtree(scaled_dir, ignore_errors=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(out), "views": len(views), "load_s": round(load_s, 2)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
