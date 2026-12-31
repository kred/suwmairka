# Local-LLM Pipeline Audit

**Date:** 2026-12-31  
**Trigger:** User reports a brief error message appearing during local-AI-assisted analysis, disappearing after a few seconds (making it impossible to copy).  
**Actual root symptom (verified):** `scripts/analyze_views_llm.py` crashes with
`KeyError: 'ignored_elements'` in the default `standard`/`minimal` prompt profile because
`merge_hints()` drops empty-list defaults from the parsed hint dict; the print line then
indexes the missing key. The script exits before writing `llm_view_hints.json`.
`AnalysisWorker._run_llm` is unguarded, so the `RuntimeError` reaches
`_on_worker_failed` → `_set_status("Analysis failed: …")`, and the 5-second
`_status_timer` then wipes the status bar message. See Finding B for the full chain.

---

## 1. Architecture Overview (What Should Happen)

When the user clicks **Analyze with AI**, `ProjectWindow.start_analysis(run_llm=True)` launches `AnalysisWorker` in a background thread.  `AnalysisWorker._run_steps()` runs in order:

```
1. CV analysis   (classify_roles → process_view × N → fuse → side analysis → project_cutouts → save)
2. _verify_side_roles   ← wrapped in try/except, failure emits "Side-role check skipped: …"
3. _run_llm             ← NOT wrapped → exception propagates to run() → emits failed signal
4. _run_parts_llm       ← wrapped in try/except, failure emits "Part labelling skipped: …"
```

Signals:
- `progress(str)` → `analysis_progress_label.setText()` (visible only while busy panel is shown)
- `finished_ok(dict)` → `_on_worker_finished` → hides panel, sets status bar to "Analysis complete…"
- `failed(str)` → `_on_worker_failed` → hides panel, sets **status bar** (persistent) to "Analysis failed: …"

---

## 2. Findings

### Finding A — `_run_llm` not guarded (Critical)

**File:** `src/suwmairka/qtapp/analysis_worker.py`, method `_run_steps`, line 166.

```python
# CURRENT — no try/except around this call
applied = self._run_llm(project, selected_views)
```

`_run_llm` calls `_run_script`, which raises `RuntimeError` when the subprocess exits
non-zero or does not create the output JSON file.  With no guard, that exception propagates
to `run()`:

```python
except Exception as exc:
    self.failed.emit(f"{type(exc).__name__}: {exc}")   # → _on_worker_failed
```

**Effect:** If `analyze_views_llm.py` fails (model load error, ImportError, any crash),
the whole analysis is marked failed, `_on_worker_failed` is called, and the error message
persists **permanently in the status bar**.  Any CV-only results that were saved before the
LLM step are reloaded but the user sees a hard failure, not a graceful degradation.

Compare with `_run_parts_llm` (lines 170–176), which IS wrapped:

```python
try:
    parts = self._run_parts_llm(project, selected_views)
except _Cancelled:
    raise
except Exception as exc:
    self.progress.emit(f"Part labelling skipped: {exc}")   # graceful
    parts = None
```

The two sibling calls have inconsistent error semantics.

**Fix required:**  Wrap `_run_llm` the same way:

```python
applied = None
try:
    applied = self._run_llm(project, selected_views)
except _Cancelled:
    raise
except Exception as exc:
    self.progress.emit(f"AI hints skipped: {exc}")
```

---

### Finding B — The actual `_run_llm` crash: `KeyError: 'ignored_elements'` (CRITICAL — ROOT CAUSE)

**This is the real root cause of the error the user sees.** It is a deterministic
crash in `scripts/analyze_views_llm.py`, NOT a model-load failure and NOT the parts
script.

#### What happens, step by step

1. `AnalysisWorker._run_llm` runs `analyze_views_llm.py --manifest … --out llm_view_hints.json`.
2. The default model is `mlx-community/Qwen3-VL-4B-Instruct-4bit`; `--prompt-profile auto`
   resolves to `standard` (`default_prompt_profile` regex matches `4B` → > 2.0).
3. With `standard` profile the script makes **two** calls per view and merges them:
   ```python
   parsed = parse_view_hint(text)
   hint = parsed if key == "full" else merge_hints(hint, parsed)
   ```
4. `parse_view_hint()` always returns a **complete** dict with defaults:
   `{"role": "unknown", "rotation_deg": 0, "frame": "plane", "outline_candidate": "",
     "outline_bbox_norm": None, "outline_points": [], "connectors": [],
     "ignored_elements": [], "notes": ""}`.
5. `merge_hints(primary, secondary)` starts from `out = dict(primary or {})` and
   **only copies a secondary key when its value is truthy**:
   ```python
   if not out.get("ignored_elements") and sec.get("ignored_elements"):
       out["ignored_elements"] = sec["ignored_elements"]
   ```
   Because `[]` is falsy, an empty list is **never written into `out`**.
6. First call (`classify`): `merge_hints({}, parsed_classify)` therefore produces
   only the truthy keys, typically `{"role": "top", "outline_candidate": "top", "notes": "…"}`
   — no `outline_points`, no `connectors`, no `ignored_elements`.
7. Second call (`structure`) for a top/bottom view: `merge_hints(hint, parsed_structure)`
   copies `outline_bbox_norm`, `outline_points`, `connectors` — but
   `STRUCTURE_PROMPT` never asks for `ignored_elements`, so the parsed value is `[]`
   → falsy → **`ignored_elements` key is still missing**.
8. The per-view summary print at the end of the loop unconditionally indexes all
   three keys:
   ```python
   print(f"{name}: role={hint['role']} outline_pts={len(hint['outline_points'])} "
         f"connectors={len(hint['connectors'])} ignored={len(hint['ignored_elements'])} ...")
   ```
   → **`KeyError: 'ignored_elements'`** (or `'outline_points'` / `'connectors'` if the
   structure call was skipped — e.g. side views — or returned empty arrays).
9. This `KeyError` is **outside** the `try/except` that wraps the generate loop, so it
   escapes `main()`, the script exits non-zero (traceback on stderr), and:
   - `out.write_text(...)` is never reached → `llm_view_hints.json` is **not** written;
   - `shutil.rmtree(scaled_dir)` is never reached → `pcb_view_llm_*` tempdirs are
     left behind (observed in `.tmp/projects/project/` at 11:13 and twice at 11:52,
     each containing only the first view's scaled JPG);
   - the previous `llm_view_hints.json` stays stale (last mtime 10:37 vs manifest 11:52).
10. `AnalysisWorker._run_script` sees rc != 0 → raises
    `RuntimeError("Local AI hints failed: …KeyError: 'ignored_elements'")`.
11. `_run_steps` has NO try/except around `_run_llm` (Finding A) → the exception
    escapes to `run()` → `failed.emit("RuntimeError: Local AI hints failed: …")` →
    `_on_worker_failed` → `_set_status("Analysis failed: …")`.
12. **Why it disappears after a few seconds:** `_set_status` starts a single-shot
    `self._status_timer` with `setInterval(5000)` (5 s). On timeout
    `_expire_status()` replaces the status bar with the guidance text (or clears it).
    So the "Analysis failed: …" message is visible for exactly ~5 seconds and then
    becomes unrecoverable — matching the user's report.

Note: `_run_parts_llm` is never reached in this failure (no `pcb_parts_llm_*` dirs,
no `llm_parts_manifest.json`/`llm_part_hints.json` exist) — the view-hints crash
aborts the worker first.

#### Why previous tests missed it

- `tests/test_llm_helpers.py` calls `merge_hints(classify, structure)` only with
  fixtures where `outline_points`/`connectors` are non-empty, and it never asserts
  `ignored_elements in merged`.
- No test executes the per-view loop/print in `analyze_views_llm.main()` or feeds a
  realistic "empty list" response through `merge_hints`.
- The `full` profile (pre-audit default) does `hint = parsed` (no merge) and therefore
  always has all keys → the crash was introduced by the audit's split-prompt change
  (commit `19d0128`, `merge_hints()` + `standard` profile).

#### Reproduction (verified)

```bash
# 1. helper-level reproduction (no ML needed):
.venv/bin/python - <<'PY'
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("m", Path("scripts/analyze_views_llm.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c = m.parse_view_hint('{"role":"top","outline_candidate":"top","ignored_elements":[],"notes":"top"}')
s = m.parse_view_hint('{"outline_bbox":[100,100,900,900],"outline_points":[[100,100],[900,100],[900,900]],"connectors":[]}')
h = m.merge_hints(m.merge_hints({}, c), s)
print(sorted(h))            # lacks 'ignored_elements', 'connectors'
print('ignored_elements' in h)  # False → KeyError at print line
PY
```

Real invocation of the committed script with the user's manifest crashes as:

```text
File ".../scripts/analyze_views_llm.py", line 440, in main
    print(f"{name}: role={hint['role']} outline_pts={len(hint['outline_points'])} ...")
KeyError: 'ignored_elements'
```

Also applies to the `minimal` profile (`hint = merge_hints({}, parsed)` only runs the
classify prompt → `outline_points`/`connectors`/`ignored_elements` are always absent →
`KeyError: 'outline_points'`). The `full` profile is safe because `parse_view_hint`
returns complete defaults.

Even after the print line is fixed, a second latent defect remains: because `merge_hints`
drops falsy keys, `rotation_deg` and `frame` are also absent from the merged hint
(`rotation_deg` is `0`, `frame` is `"plane"` — both falsy checks mean they are not copied).
`apply_llm_hints` reads `hint.get("rotation_deg")` / `hint.get("frame")` and therefore the
VLM's rotation/plane-frame hints are silently dropped. Fix 0 (defaults from the full
schema) fixes this too.

#### Secondary (independent) cause of "disappears after a few seconds"

Even after the KeyError is fixed, failures reported through `_set_status()` are
erased after 5 seconds by `_status_timer`. Any error that should be actionable must
persist in the status bar (stop the timer for error/failure states) or be recorded in
a visible log/history, or the same "can't copy the message" symptom will recur for
every other failure.

---

### Finding C — AnalysisWorker LLM path is completely untested (Critical gap)

**File:** `tests/test_qt_project_window.py`

The only LLM test is `test_llm_hints_manifest_skips_side_views_unless_opted_in_and_outline_tabs_multi_role` which:
1. Calls `win.run_local_llm(apply=False, refresh=False)` — the **synchronous** path.
2. Patches `pw.subprocess.run` — the synchronous `subprocess.run` used **only** in `run_local_llm` and `_run_local_parts`.
3. Uses `apply=False`, so `_run_local_parts` is never reached.

The `AnalysisWorker` uses `subprocess.Popen` (inside `_run_script`) — a completely different codepath that the patch does not cover.  No test ever calls `start_analysis(run_llm=True)` or `AnalysisWorker._run_steps` with LLM enabled.

As a result none of these paths are tested:
- `AnalysisWorker._run_llm` (Popen-based)
- `AnalysisWorker._run_parts_llm` (Popen-based)
- `AnalysisWorker._verify_side_roles` (Popen-based)
- Graceful degradation when any LLM step fails
- `run_local_llm(apply=True)` with `_run_local_parts` (synchronous, `subprocess.run`)

---

### Finding D — Synchronous vs async parts paths are inconsistent

**Files:** `project_window.py` (`_run_local_parts`), `analysis_worker.py` (`_run_parts_llm`)

The **synchronous** path `run_local_llm` calls `_run_local_parts`:

```python
# project_window.py _run_local_parts
try:
    proc = subprocess.run([...], ..., timeout=300)
except (OSError, subprocess.TimeoutExpired):
    return None           # silent failure
if proc.returncode != 0 or not out_json.is_file():
    return None           # silent failure
```

The **async** path (`AnalysisWorker._run_parts_llm`) uses `_run_script` → `subprocess.Popen`, and raises `RuntimeError` on failure. The caller catches it and emits a **visible** progress message.

Consequence: in the synchronous path, parts failure is completely silent.  In the async path, it shows a confusing error message.  Users see different behaviour depending on how analysis is triggered.

---

### Finding E — `proc.wait(timeout=30)` in `_run_script` is too short

**File:** `analysis_worker.py`, `_run_script`, line 222.

```python
try:
    rc = proc.wait(timeout=30)
except subprocess.TimeoutExpired as exc:
    proc.kill()
    proc.wait()
    raise RuntimeError(f"{label} timed out") from exc
```

The 30-second timeout is applied **after** the stdout-reading loop exits.  The loop only
exits when the process closes its stdout pipe (i.e., when the process itself exits), so the
`wait(timeout=30)` is effectively a 30-second grace period for the process to close after
its stdout is exhausted.  In normal operation this is fine.

However, if a future subprocess writes to stdout and then hangs (e.g. waiting on another
I/O), the stdout loop would stall indefinitely.  Cancellation via `isInterruptionRequested`
in the loop body handles that correctly, but the timeout in the `wait` call is never the
primary safeguard.

This is a minor code quality issue (the comment is misleading), not a functional bug.

---

## 3. Impact Matrix

| Finding | Severity | User-visible symptom |
|---------|----------|----------------------|
| A — `_run_llm` unguarded | High | If view-hint script fails → hard "Analysis failed" in status bar, CV results lost |
| B — `KeyError: 'ignored_elements'` in `analyze_views_llm.py` | **Critical — root cause** | View-hints script always crashes in default `standard`/`minimal` profiles → "Analysis failed: … KeyError: 'ignored_elements'" flashes for 5 s then vanishes (because `_status_timer` expires), LLM hints never applied, stale `llm_view_hints.json` kept, tempdirs leaked |
| B2 — 5 s `_status_timer` erases failure status | High | Even correct error messages disappear after 5 s, impossible to copy/act on |
| C — Async LLM untested | High | Any regression in the worker path goes undetected |
| D — Sync/async inconsistency | Medium | Parts failure is silent in sync path, noisy in async path |
| E — wait timeout | Low | Misleading code, not a real bug |

---

## 4. Exact Fixes for a Less-Capable Model

Apply the fixes in order.  **Fix 0 is the actual bug the user hit; Fix 1–5 are the
robustness fixes from the original audit.**  No other files need to change.

---

### Fix 0 — Make `merge_hints` always return the full schema (Finding B: root cause)

**File:** `scripts/analyze_views_llm.py`

**Why:** `parse_view_hint()` always returns all 9 keys, but `merge_hints()` starts from
`dict(primary or {})` and only copies truthy values from `secondary`. Empty lists /
None / "" defaults disappear, so the caller (and the print line) can `KeyError` on
`ignored_elements`, `outline_points`, or `connectors`. This breaks `standard` (default
for the 4B model) and `minimal` profiles.

**Locate** `def merge_hints(primary: dict, secondary: dict) -> dict:` (approx. line 112):

```python
def merge_hints(primary: dict, secondary: dict) -> dict:
    """Merge classify-call and structure-call hint dicts (primary wins conflicts)."""
    out = dict(primary or {})
    sec = secondary or {}
    for key in ("role", "outline_candidate", "notes"):
        if not out.get(key) or out.get(key) == "unknown":
            if sec.get(key) and sec.get(key) != "unknown":
                out[key] = sec[key]
    if not out.get("outline_bbox_norm") and sec.get("outline_bbox_norm"):
        out["outline_bbox_norm"] = sec["outline_bbox_norm"]
    if not out.get("outline_points") and sec.get("outline_points"):
        out["outline_points"] = sec["outline_points"]
    if not out.get("connectors") and sec.get("connectors"):
        out["connectors"] = sec["connectors"]
    if not out.get("ignored_elements") and sec.get("ignored_elements"):
        out["ignored_elements"] = sec["ignored_elements"]
    return out
```

**Replace the body** with a version that starts from the full default schema (identical
to what `parse_view_hint()` returns) and overlays primary, then fills anything still
empty from secondary:

```python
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
```

(Note: the `rotation_deg` copy is needed because the first call is
`merge_hints({}, parsed_classify)` — i.e. the classify result arrives as *secondary*.
The original merge loop never copied `rotation_deg` from secondary at all.)

**Also harden the print line** (defense in depth; the same key-indexing pattern
would crash again if any future path returns a sparse dict). Locate approx. line 440:

```python
        print(f"{name}: role={hint['role']} outline_pts={len(hint['outline_points'])} connectors={len(hint['connectors'])} ignored={len(hint['ignored_elements'])} ({time.time()-t1:.1f}s)", flush=True)
```

**Replace with:**

```python
        print(
            f"{name}: role={hint.get('role', 'unknown')} "
            f"outline_pts={len(hint.get('outline_points') or [])} "
            f"connectors={len(hint.get('connectors') or [])} "
            f"ignored={len(hint.get('ignored_elements') or [])} ({time.time()-t1:.1f}s)",
            flush=True,
        )
```

**Regression test** — add to `tests/test_llm_helpers.py`:

```python
def test_merge_hints_keeps_full_schema_when_secondary_lists_are_empty() -> None:
    mod = _load_views_script()
    classify = mod.parse_view_hint(
        '{"role":"top","rotation_deg":90,"outline_candidate":"top","ignored_elements":[],"notes":"top"}'
    )
    structure = mod.parse_view_hint(
        '{"outline_bbox":[100,100,900,900],"outline_points":[[100,100],[900,100],[900,900]],"connectors":[]}'
    )
    merged = mod.merge_hints(mod.merge_hints({}, classify), structure)
    for key in ("role", "rotation_deg", "frame", "outline_candidate",
                "outline_bbox_norm", "outline_points", "connectors",
                "ignored_elements", "notes"):
        assert key in merged, f"merge_hints dropped key {key!r}"
    assert merged["rotation_deg"] == 90
    assert merged["ignored_elements"] == []
    assert merged["outline_points"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
```

**Optional but recommended:** add a test that invokes the script's main-loop logic
without the ML runtime (e.g. `--photos` with a stubbed `generate`), or at minimum
assert that the summary print is reached with an empty-list hint — see Finding C
(Fix 4).

---

### Fix 1 — Wrap `_run_llm` in `_run_steps` (Finding A)

**File:** `src/suwmairka/qtapp/analysis_worker.py`

**Locate** the block starting at approx. line 162:

```python
                self.progress.emit(f"Running AI hints on {scope}…")
                applied = self._run_llm(project, selected_views)
                self._check_cancel()
                parts = None
```

**Replace** with:

```python
                self.progress.emit(f"Running AI hints on {scope}…")
                try:
                    applied = self._run_llm(project, selected_views)
                except _Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    self.progress.emit(f"AI view hints skipped: {exc}")
                    applied = None
                self._check_cancel()
                parts = None
```

---

### Fix 2 — Persist the last error message after the panel hides (Finding B)

Currently, once the analysis panel hides the user can never retrieve the error.  Save the
last skipped-step message and display it in the status bar when analysis completes
successfully but had warnings.

**File:** `src/suwmairka/qtapp/analysis_worker.py`

Add a `warnings` accumulator to `_run_steps` and return it.  Pass it back through
`finished_ok` payload:

```python
# In _run_steps, add:
llm_warnings: list[str] = []

# Replace each `self.progress.emit("… skipped: …")` with:
msg = f"Side-role check skipped: {exc}"
self.progress.emit(msg)
llm_warnings.append(msg)

# and:
msg = f"AI view hints skipped: {exc}"
self.progress.emit(msg)
llm_warnings.append(msg)

# and:
msg = f"Part labelling skipped: {exc}"
self.progress.emit(msg)
llm_warnings.append(msg)

# In the return value include:
return saved, applied, llm_selected, llm_warnings
```

Update `run()` to unpack `llm_warnings` and include it in `finished_ok`:

```python
project, applied, llm_selected, llm_warnings = self._run_steps()
self.finished_ok.emit({
    ...
    "llm_warnings": llm_warnings,
})
```

**File:** `src/suwmairka/qtapp/project_window.py`, `_on_worker_finished`:

```python
llm_warnings = result.get("llm_warnings") or []
if llm_warnings:
    # Append first warning to success message so it persists.
    suffix = f" Warning: {llm_warnings[0]}"
else:
    suffix = ""
self._set_status(f"Analysis complete: … {suffix}")
```

---

### Fix 3 — Make `_run_local_parts` show its error (Finding D)

**File:** `src/suwmairka/qtapp/project_window.py`, `_run_local_parts`

Change the silent `return None` on failure to also communicate the error:

```python
def _run_local_parts(self, selected, env) -> dict[str, Any] | None:
    ...
    try:
        proc = subprocess.run([...], ..., timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        self._set_status(f"Part labelling skipped: {exc}")
        return None
    if proc.returncode != 0 or not out_json.is_file():
        tail = ((proc.stderr or "") + (proc.stdout or ""))[-240:].strip()
        self._set_status(f"Part labelling skipped: {tail or f'exit {proc.returncode}'}")
        return None
    ...
```

---

### Fix 4 — Add tests for the AnalysisWorker LLM path (Finding C)

**File:** `tests/test_qt_project_window.py`

Add a new test that:
1. Sets up a project with a processed plan view.
2. Creates dummy scripts that write valid JSON to their `--out` file.
3. Patches `subprocess.Popen` (not `subprocess.run`) in `analysis_worker`.
4. Calls `start_analysis(run_llm=True)` and waits with `_wait_until_busy_done`.
5. Verifies `finished_ok` was received (not `failed`), and the applied hints count is correct.
6. Also tests that when the view-hints script fails, analysis still completes with CV-only results (graceful degradation, now enabled by Fix 1).

Skeleton:

```python
def test_analysis_worker_llm_path_gracefully_handles_script_failure(qapp, tmp_path, monkeypatch):
    import suwmairka.qtapp.analysis_worker as aw
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    # ... set up project with top photo ...
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    # ... import, analyze without LLM ...
    win._local_llm_available = lambda: True
    win._llm_script = tmp_path / "dummy_views.py"
    win._llm_py = tmp_path / "dummy-python"
    win._llm_root = tmp_path

    popen_calls: list[list[str]] = []

    class FakePopen:
        def __init__(self, cmd, **kw):
            popen_calls.append(cmd)
            # Write valid output for view hints; nothing for parts.
            out_path = Path(cmd[cmd.index("--out") + 1])
            out_path.write_text(json.dumps({"views": {}}))
            self.stdout = iter([])
            self.returncode = 0
        def poll(self): return 0
        def wait(self, timeout=None): return 0
        def terminate(self): pass
        def kill(self): pass

    monkeypatch.setattr(aw.subprocess, "Popen", FakePopen)
    win.start_analysis(run_llm=True, llm_only=True)
    _wait_until_busy_done(qapp, win)
    # Analysis should complete (not fail) even with no real LLM.
    assert "complete" in win.status_label.text().lower()
```

Add a second case where `FakePopen.wait` raises `RuntimeError` to verify graceful degradation.

---

### Fix 5 — Add test for `run_local_llm(apply=True)` with parts (Finding C)

**File:** `tests/test_qt_project_window.py`, inside the existing
`test_llm_hints_manifest_skips_side_views_unless_opted_in_and_outline_tabs_multi_role`
test after the two `apply=False` calls:

```python
# Test apply=True: both view-hints and parts scripts must be called.
# Extend fake_run to handle both manifests.
def fake_run_apply(cmd, **_kw):
    out_path = Path(cmd[cmd.index("--out") + 1])
    # view hints call
    if "--manifest" in cmd and "parts" not in str(Path(cmd[cmd.index("--manifest")+1]).name):
        out_path.write_text(json.dumps({"views": {}}))
    else:
        # parts call
        out_path.write_text(json.dumps({
            "schema": "suwmairka.part_hints.v1",
            "views": {},
        }))
    captured.append(sorted(json.loads(Path(cmd[cmd.index("--manifest")+1]).read_text())["views"].keys()))
    class R:
        returncode = 0; stdout = ""; stderr = ""
    return R()

# Point detect_planes_llm.py to a real file (or create a dummy):
(tmp_path / "detect_planes_llm.py").write_text("")

monkeypatch.setattr(pw.subprocess, "run", fake_run_apply)
win._llm_script = tmp_path / "dummy.py"  # so with_name("detect_planes_llm.py") resolves
result = win.run_local_llm(apply=True, refresh=False)
# Should return a dict (applied), not a string (error).
assert isinstance(result, dict)
```

---

### Fix 6 — Keep failure messages on screen (Finding B2)

**File:** `src/suwmairka/qtapp/project_window.py`

`_set_status` currently starts a 5-second single-shot timer for every message;
`_expire_status()` then replaces it with guidance text (or "").  Failures must not
be silently erased.

**Locate** `_set_status` (approx. line 1008):

```python
def _set_status(self, text: str) -> None:
    self.status_label.setText(text)
    self._status_is_guidance = False
    if text:
        self._status_timer.start()
    else:
        self._status_timer.stop()
```

**Option A (minimal):** add a `sticky: bool = False` parameter; callers that report
errors pass `sticky=True` and the timer is not started.  At minimum update
`_on_worker_failed` and `_on_worker_cancelled` to pass `sticky=True`.

```python
def _set_status(self, text: str, *, sticky: bool = False) -> None:
    self.status_label.setText(text)
    self._status_is_guidance = False
    if sticky:
        self._status_timer.stop()
    elif text:
        self._status_timer.start()
    else:
        self._status_timer.stop()
```

and in `_on_worker_failed`:
```python
self._set_status(f"Analysis failed: {message}", sticky=True)
```

**Option B (recommended):** also make the full failure text copyable/selectable by
setting `self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)`
and ensure the failed message contains the tail of the subprocess traceback
(`_run_script` already appends `tail`).

---

## 5. Files to Change Summary

| File | Change |
|------|--------|
| `scripts/analyze_views_llm.py` | **Fix 0: `merge_hints` full-schema defaults; `.get()` print line** |
| `tests/test_llm_helpers.py` | **Fix 0: regression test for empty lists** |
| `src/suwmairka/qtapp/analysis_worker.py` | Fix 1: wrap `_run_llm`; Fix 2: accumulate warnings in return value |
| `src/suwmairka/qtapp/project_window.py` | Fix 2: show warnings; Fix 3: `_run_local_parts` error reporting; Fix 6: sticky error status |
| `tests/test_qt_project_window.py` | Fix 4: add worker LLM test with `Popen` patch; Fix 5: add `apply=True` parts test |

---

## 6. Evidence

**Direct reproduction of the crash (verified on this machine):**

```text
File ".../scripts/analyze_views_llm.py", line 440, in main
    print(f"{name}: role={hint['role']} outline_pts={len(hint['outline_points'])} connectors={len(hint['connectors'])} ignored={len(hint['ignored_elements'])} ({time.time()-t1:.1f}s)", flush=True)
KeyError: 'ignored_elements'
```

**Filesystem evidence from the user's project (`.tmp/projects/project/`):**

- `pcb_view_llm_xwdmdbsk/`, `pcb_view_llm_jdyk5ibm/` (11:52) and `pcb_view_llm_bye4b5dq/` (11:13)
  each contain only `IMG_20261229_110851673_HDR.jpg` (the first manifest view) —
  leftover `scaled_dir` tempdirs because `shutil.rmtree` at line 452 never ran.
- `llm_manifest.json` mtime 11:52; `llm_view_hints.json` mtime 10:37 (stale) —
  the script crashed before `out.write_text` at line 453.
- No `pcb_parts_llm_*` dirs, no `llm_parts_manifest.json` — `_run_parts_llm` never ran.

**Code evidence (analysis_worker.py lines 153–182):**

```python
# _verify_side_roles: protected ✓
try:
    self._verify_side_roles(project)
except Exception as exc:
    self.progress.emit(f"Side-role check skipped: {exc}")

# _run_llm: NOT protected ✗
applied = self._run_llm(project, selected_views)   # propagates to run() → failed signal

# _run_parts_llm: protected ✓
try:
    parts = self._run_parts_llm(project, selected_views)
except Exception as exc:
    self.progress.emit(f"Part labelling skipped: {exc}")  # THIS is what the user sees
```

**Code evidence (project_window.py `_status_timer`):** `setInterval(5000)` at line 230;
`_expire_status()` at line 1016 replaces the text with guidance when `step != 4`.

**Test evidence (test_qt_project_window.py lines 619–627):**

```python
monkeypatch.setattr(pw.subprocess, "run", fake_run)   # patches subprocess.RUN only
win.run_local_llm(apply=False, refresh=False)          # synchronous path, apply=False
assert len(captured) == 1                              # _run_local_parts never called
win.run_local_llm(apply=False, refresh=False, include_side=True)
assert len(captured) == 2                              # still apply=False, parts never called
```

No test patches `subprocess.Popen` or calls `start_analysis(run_llm=True)`.
No test exercises `run_local_llm(apply=True)`.
No test verifies graceful degradation when any LLM subprocess fails.
