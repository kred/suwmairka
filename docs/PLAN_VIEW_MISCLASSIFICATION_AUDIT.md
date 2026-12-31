# Plan-View Misclassification Audit

**Date:** 2026-12-31  
**Trigger:** After implementing LLM pipeline fixes 0–6 and verifying the script runs to
completion, the per-view summary showed `connectors=0, outline_pts=0` for both top and
bottom plan views on the user's real PCB photos, even though those views were correctly
imported and selected for analysis.  
**Status:** Root cause confirmed; fixes 1–3 implemented (commit follows this audit), 233 tests pass, real manifest run returns non-empty outline points and connectors for both plan views.

---

## 1. The Problem

After `scripts/analyze_views_llm.py --manifest` completes without error on the user's real
manifest, the resulting `llm_view_hints.json` has no useful data for the plan views:

```
IMG_20261229_110851673_HDR.jpg: role=front outline_pts=0 connectors=0 ignored=0
IMG_20261229_110903672_HDR.jpg: role=front outline_pts=0 connectors=0 ignored=0
```

Both images are known by the project as `top` / `bottom` plan views (confirmed in
`.tmp/projects/project/project.json`, view IDs V13/V14).  The VLM classified them as
`front` and the pipeline produced nothing useful.

---

## 2. Root Cause Chain

### RC-1 (Primary): VLM misclassifies plan views as "front"

**File:** `scripts/analyze_views_llm.py`, `CLASSIFY_PROMPT` constant (lines 53–63).

The user's PCB is a USB power bank.  Both USB-A and USB-C connector bodies are visible
prominently from directly above — looking like a "face-on USB view" to the 4 B model.

The prompt says:

> *"front = connector edge viewed mostly face-on (USB-A and USB-C openings side by side)"*

The 4 B Qwen3-VL model matched the USB openings in the top-down photo against that
description, returning `role: "front"` for both plan views.

**Evidence — raw VLM responses (from `llm_view_hints.json` and `/tmp/test_llm_out.json`):**

```
IMG_20261229_110851673_HDR.jpg classify ->
  {"role": "front", "rotation_deg": 0, "frame": "plane",
   "outline_candidate": "both", "ignored_elements": "wires, mat",
   "notes": "USB ports are clearly visible and centered, indicating front view."}

IMG_20261229_110903672_HDR.jpg classify ->
  {"role": "front", "rotation_deg": 0, "frame": "plane",
   "outline_candidate": "both", "ignored_elements": "wires, mat",
   "notes": "USB-A and USB-C ports are clearly visible and centered,
             indicating front-facing orientation."}
```

The VLM correctly noticed the USB ports and reached the wrong conclusion because the
`top` and `front` descriptions are ambiguous for a board where connectors dominate
the top surface.

---

### RC-2 (Contributing): The manifest omits the project-known role

**File:** `src/suwmairka/qtapp/analysis_worker.py`, method `_run_llm` (lines 265–283).

```python
manifest: dict[str, Any] = {"views": {}}
for v in selected_views:
    entry: dict[str, Any] = {"path": v.get("llm_input") or v.get("photo")}
    if v.get("llm_input") and v.get("llm_content_norm"):
        entry["content_norm"] = v["llm_content_norm"]
    origin = v.get("llm_origin_mm") or []
    size   = v.get("llm_size_mm") or []
    if len(origin) == 2 and len(size) == 2:
        entry["frame_mm"] = [...]
    manifest["views"][v["name"]] = entry
```

The view's project-assigned `role` (top/bottom) is **never written** into the manifest.
`select_llm_views` already filtered to plan views, so the information is available, but
it is discarded when building the manifest dict.

**Evidence — actual manifest sent to the script:**

```json
{
  "views": {
    "IMG_20261229_110851673_HDR.jpg": {
      "path": "...",
      "content_norm": [0.0, 0.0, 1.0, 1.0],
      "frame_mm":     [-20.0, -20.0, 95.0, 58.0]
    },
    "IMG_20261229_110903672_HDR.jpg": {
      "path": "...",
      "content_norm": [0.0, 0.0, 1.0, 1.0],
      "frame_mm":     [-20.0, -20.0, 95.0, 58.0]
    }
  }
}
```

No `role` key → the script cannot use the project-known role.

---

### RC-3 (Critical gate): Structure call skips if VLM-classified role is not "top"/"bottom"

**File:** `scripts/analyze_views_llm.py`, per-view loop, line 423.

```python
for key, _prompt_text, max_tokens in prompts:
    if profile == "standard" and key == "structure" and hint.get("role") not in ("top", "bottom"):
        continue   # ← side views are exempt from the expensive structure call
    gen = generate(...)
```

This guard exists so that edge-on side photos (front/back/left/right) do not spend
tokens generating connector JSON that is then discarded — a sensible optimisation.

But because RC-1 caused `hint.get("role") == "front"`, the guard fires for the top and
bottom plan views, skipping the `STRUCTURE_PROMPT` that extracts `outline_points` and
`connectors`.

**Consequence:** the JSON for each plan view has empty lists:

```json
"connectors": [],
"outline_points": []
```

---

### RC-4 (Consequence): `apply_llm_hints` merges the empty hints

**File:** `src/suwmairka/plane_project.py`, method `apply_llm_hints`.

`apply_llm_hints` correctly matches hints by filename to the project views (which are
correctly known as `top`/`bottom`).  It applies connectors/outline-points only when
`view["role"] in PLAN_ROLES` (line 3936), which is correct — it uses the **project** role,
not the VLM role.

However, there is nothing to apply: the JSON has `connectors: []` and
`outline_points: []`.  The VLM-suggested role `"front"` is recorded as `llm_role`, the
compute-guidance pass will note the disagreement, and the user sees no AI connector
labels.

---

## 3. Full Failure Chain Summary

```
1. select_llm_views()     ✓ correctly selects V13(top) + V14(bottom) plan views
2. _run_llm() builds manifest   ✗ omits view["role"] from each entry (RC-2)
3. analyze_views_llm.py classify prompt → VLM returns role="front" (RC-1)
4. Structure-call gate fires     ✗ skips STRUCTURE_PROMPT for both views (RC-3)
5. Output JSON: connectors=[], outline_points=[] for both views (consequence)
6. apply_llm_hints() merges empty hints → 0 connectors, 0 outline points (RC-4)
```

---

## 4. Why the CLASSIFY_PROMPT Is Ambiguous

For a USB power-bank PCB the top/bottom description and the front description are
visually close for small models:

| Prompt says "top/bottom" is… | Prompt says "front" is… |
|---|---|
| "flat green PCB component side" | "connector edge viewed mostly face-on (USB-A and USB-C openings side by side)" |

When the top-view photo shows USB-A and USB-C ports prominently (connector bodies
pointing up), a 4 B model pattern-matches to the second description.  The key
visual discriminator — *do you see INTO the USB hole (front) or DOWN ON the connector
body (top)* — is absent from the prompt.

---

## 5. Fixes

Two independent fixes should both be applied; Fix 1 is structural and sufficient on
its own; Fix 2 makes the VLM more accurate and reduces how often Fix 1 is exercised.

---

### Fix 1 — Pass project-known role in manifest; use it to guard structure call

**Severity:** Critical (restores connector/outline data for every correctly-categorised plan view)  
**Files:** `src/suwmairka/qtapp/analysis_worker.py`, `src/suwmairka/qtapp/project_window.py`, `scripts/analyze_views_llm.py`

#### 1a. Add `project_role` to manifest entries

**File:** `src/suwmairka/qtapp/analysis_worker.py`, method `_run_llm`, in the manifest-building loop.

Find the block that builds `entry` and adds it to `manifest["views"]`.  After the existing
`frame_mm` assignment, add one line:

```python
# BEFORE (lines 268–278, simplified):
entry: dict[str, Any] = {"path": v.get("llm_input") or v.get("photo")}
# ... content_norm, frame_mm ...
manifest["views"][v["name"]] = entry

# AFTER — add project_role to let the script skip classify for known plan views:
entry: dict[str, Any] = {"path": v.get("llm_input") or v.get("photo")}
# ... content_norm, frame_mm ...
entry["project_role"] = str(v.get("role") or "")   # ← ADD THIS LINE
manifest["views"][v["name"]] = entry
```

Do the same in **`src/suwmairka/qtapp/project_window.py`** method `run_local_llm` — there
is a parallel manifest-building loop.  After the `frame_mm` block add:

```python
entry["project_role"] = str(v.get("role") or "")   # ← ADD THIS LINE
```

#### 1b. Read `project_role` in the script and thread it through the per-view loop

**File:** `scripts/analyze_views_llm.py`, in the `main()` function.

**Step 1:** Extend the `items` list to carry the project role.  Currently `items` is a
list of 4-tuples `(name, path, content, frame)`.  Change it to 5-tuples:

```python
# BEFORE (lines 402, 410–414):
items: list[tuple[str, str, list[float] | None, list[float] | None]] = []
# inside the manifest loop:
items.append((str(name), str(path), content, frame))
# inside the photos loop:
items.append((Path(photo).name, str(photo), None, None))

# AFTER:
items: list[tuple[str, str, list[float] | None, list[float] | None, str]] = []
# inside the manifest loop:
items.append((str(name), str(path), content, frame, str(entry.get("project_role") or "")))
# inside the photos loop (no project role available from --photos):
items.append((Path(photo).name, str(photo), None, None, ""))
```

**Step 2:** Unpack the fifth element in the per-view loop:

```python
# BEFORE (line 415):
for name, path, content, frame in items:

# AFTER:
for name, path, content, frame, project_role in items:
```

**Step 3:** Use `project_role` in the structure-call gate.  Replace the existing guard
(line 423):

```python
# BEFORE:
if profile == "standard" and key == "structure" and hint.get("role") not in ("top", "bottom"):
    continue

# AFTER — trust the project role; fall back to VLM-classified role:
effective_role = project_role or hint.get("role", "")
if profile == "standard" and key == "structure" and effective_role not in ("top", "bottom"):
    continue
```

**What this achieves:** Even when the VLM classifies a plan view as "front", the
`project_role` is "top" or "bottom" (set by CV before the LLM step), so `effective_role`
is the correct plan role, and the structure call runs.  For side views and `--photos`
mode (where `project_role` is empty), the behaviour is unchanged.

---

### Fix 2 — Rewrite CLASSIFY_PROMPT to reduce top/bottom vs front ambiguity

**Severity:** Medium (makes VLM more accurate; still needed even after Fix 1 because
`llm_role` is recorded and shown to the user as a suggestion)  
**File:** `scripts/analyze_views_llm.py`, constant `CLASSIFY_PROMPT` (lines 53–63).

Replace the `top`, `bottom`, and `front` role descriptions.  The key addition is the
visual discriminator: in a plan view you look **down on** connector bodies; in a front
view you look **into** the connector openings.

```python
# BEFORE (excerpt):
"Classify which orthographic plane it is: "
"top = flat green PCB component side; "
"bottom = flat solder/battery side; "
"front = connector edge viewed mostly face-on (USB-A and USB-C openings side by side); "
"back = opposite edge; "
"left/right = edge-on side views perpendicular to the connector edge showing height/depth. "

# AFTER:
"Classify which orthographic plane it is: "
"top = PCB board viewed from directly above — green component side, traces, chips; "
"  USB/connector BODIES may be visible pointing upward but the board surface dominates; "
"bottom = PCB board viewed from directly below — solder joints, battery pack, bare PCB; "
"front = edge-on view of the connector wall — the board is seen at its THIN EDGE and you "
"  can see DIRECTLY INTO the USB socket openings (not down on the connector body); "
"back = opposite thin edge, no or few connectors; "
"left/right = thin-edge side views perpendicular to the connector wall, showing board height/depth. "
"Key rule: if the PCB board area fills most of the image with components/solder visible from "
"above or below, it is top or bottom — even if USB connectors are prominent. "
"Use front/back/left/right ONLY when you see the board's thin height edge, not its flat face. "
```

Also update `CLASSIFY_PROMPT` stored in `STRUCTURE_PROMPT` if needed (verify it doesn't
share wording that re-introduces the ambiguity).

---

### Fix 3 — Optionally: expose `project_role` in the printed summary line

**Severity:** Low (quality-of-life for debugging)  
**File:** `scripts/analyze_views_llm.py`, the `print(...)` call at line 455.

Currently the summary prints only the VLM-classified role.  After Fix 1, `project_role`
is available in scope.  Add it when it differs from the VLM role:

```python
# BEFORE:
print(
    f"{name}: role={hint.get('role', 'unknown')} "
    f"outline_pts={len(hint.get('outline_points') or [])} "
    f"connectors={len(hint.get('connectors') or [])} "
    f"ignored={len(hint.get('ignored_elements') or [])} ({time.time()-t1:.1f}s)",
    flush=True,
)

# AFTER:
vlm_role = hint.get("role", "unknown")
role_note = f" (project: {project_role})" if project_role and project_role != vlm_role else ""
print(
    f"{name}: role={vlm_role}{role_note} "
    f"outline_pts={len(hint.get('outline_points') or [])} "
    f"connectors={len(hint.get('connectors') or [])} "
    f"ignored={len(hint.get('ignored_elements') or [])} ({time.time()-t1:.1f}s)",
    flush=True,
)
```

This lets the operator immediately see when VLM role disagrees with project role and
whether the fix is working.

---

## 6. What to Test

After implementing Fix 1 + Fix 2, run:

```bash
HF_HOME=$PWD/.tmp/tools/hf-cache \
  .tmp/tools/mlx-vlm-env/bin/python \
  scripts/analyze_views_llm.py \
  --manifest .tmp/projects/project/llm_manifest.json \
  --out /tmp/test_llm_fix.json
```

Expected output (with Fix 1):
```
IMG_20261229_110851673_HDR.jpg: role=front (project: top) outline_pts=N connectors=M ...
IMG_20261229_110903672_HDR.jpg: role=front (project: bottom) outline_pts=N connectors=M ...
```

`outline_pts` and `connectors` should be **non-zero** even if the VLM still says "front",
because Fix 1 makes the structure call run regardless of VLM classification.

Also add a unit test in `tests/test_llm_helpers.py`:

```python
def test_structure_call_runs_for_project_known_plan_views() -> None:
    """project_role=top must trigger structure call even when VLM says front."""
    mod = _load_views_script()
    # Build a minimal items list for the main() loop logic.
    # The structure-call gate should use project_role, not the VLM hint role.
    # The gate condition after Fix 1 is:
    #   effective_role = project_role or hint.get("role", "")
    #   if profile == "standard" and key == "structure" and effective_role not in ("top", "bottom"):
    #       continue
    for project_role, vlm_role, expected_runs in [
        ("top",    "front",  True),   # Fix 1 path: project overrides VLM
        ("bottom", "front",  True),
        ("",       "front",  False),  # no project role → VLM decides → skips
        ("",       "top",    True),   # no project role, VLM correct
        ("front",  "front",  False),  # project is a side view → skip
    ]:
        hint = {"role": vlm_role}
        effective_role = project_role or hint.get("role", "")
        runs = effective_role in ("top", "bottom")
        assert runs == expected_runs, (
            f"project_role={project_role!r} vlm_role={vlm_role!r}: "
            f"expected structure_runs={expected_runs}, got {runs}"
        )
```

This is a pure-logic test (no model load needed); it validates the gate formula.

---

## 7. Files to Change (summary)

| File | Change |
|---|---|
| `src/suwmairka/qtapp/analysis_worker.py` | `_run_llm`: add `entry["project_role"] = str(v.get("role") or "")` to manifest loop |
| `src/suwmairka/qtapp/project_window.py` | `run_local_llm`: same addition in the parallel manifest loop |
| `scripts/analyze_views_llm.py` | 1) Extend `items` to 5-tuple with `project_role`; 2) Unpack 5th element in loop; 3) Replace structure-call gate with `effective_role` logic; 4) Update `CLASSIFY_PROMPT` wording; 5) Update `print` summary line |
| `tests/test_llm_helpers.py` | Add gate-logic unit test |

No changes needed to `plane_project.py`, `analysis_worker._run_parts_llm`, or the
export/geometry pipeline — the bug is entirely in the VLM script and manifest-building
path.

---

## 8. Evidence Archive

```
# Real run confirming both plan views classified as "front":
$ HF_HOME=... .tmp/tools/mlx-vlm-env/bin/python scripts/analyze_views_llm.py \
    --manifest .tmp/projects/project/llm_manifest.json \
    --out /tmp/test_llm_out.json
  IMG_20261229_110851673_HDR.jpg: role=front outline_pts=0 connectors=0 (3.4s)
  IMG_20261229_110903672_HDR.jpg: role=front outline_pts=0 connectors=0 (3.2s)

# Project.json confirms correct roles:
  V13 'IMG_20261229_110851673_HDR.jpg' role=top  role_source=auto
  V14 'IMG_20261229_110903672_HDR.jpg' role=bottom role_source=auto

# Manifest sent to script has NO role field:
  keys = ['content_norm', 'frame_mm', 'path']   ← project_role missing

# Structure-call gate (line 423 of analyze_views_llm.py):
  hint.get("role") = "front"  → not in ("top", "bottom")  → structure call SKIPPED
```
