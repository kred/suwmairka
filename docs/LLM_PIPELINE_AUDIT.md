# Local-LLM Pipeline Audit

**Date:** 2026-12-31  
**Trigger:** User reports a brief error message appearing in the analysis progress panel during local-AI-assisted analysis, disappearing when analysis finishes (making it impossible to copy).  
**Root symptom:** `AnalysisWorker._run_parts_llm` raises an exception → `progress.emit("Part labelling skipped: …")` shown in the progress panel → panel hides on success → error disappears.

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

### Finding B — The actual visible error (What the user sees)

**Root cause of the brief error message:**

1. `_run_llm` / `analyze_views_llm.py` runs successfully → view hints applied.
2. `_run_parts_llm` / `detect_planes_llm.py` fails (most likely cause: model re-load failure after `analyze_views_llm.py` has already consumed GPU/RAM, OR an `ImportError` for `mlx_vlm` in a cold environment).
3. `_run_script` raises `RuntimeError("Local AI parts failed: …")`.
4. This is caught → `self.progress.emit("Part labelling skipped: RuntimeError: Local AI parts failed: …")` → visible in the analysis progress panel for a few seconds.
5. Analysis finishes successfully → `_set_busy(False)` hides the progress panel.
6. Status bar shows "Analysis complete: …" → error message gone, impossible to copy.

Additionally, while the failing script is running, `_run_script` streams every stdout/stderr line as a progress message:

```python
self.progress.emit(f"{label}: {text[:110]}")
```

So the user may also see individual traceback lines (e.g. "Local AI parts: Traceback (most recent call last):" etc.) before the final "Part labelling skipped: …" message.

**Secondary effect:** No matter which script fails (`detect_planes_llm.py` or any script called through `_run_script`), the user has no persistent record of what went wrong.  The error is invisible after a few seconds.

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
| B — Brief error from parts | High | "Part labelling skipped: …" flashes in progress panel, impossible to copy or act on |
| C — Async LLM untested | High | Any regression in the worker path goes undetected |
| D — Sync/async inconsistency | Medium | Parts failure is silent in sync path, noisy in async path |
| E — wait timeout | Low | Misleading code, not a real bug |

---

## 4. Exact Fixes for a Less-Capable Model

Apply all five changes to the files listed.  No other files need to change.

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

## 5. Files to Change Summary

| File | Change |
|------|--------|
| `src/suwmairka/qtapp/analysis_worker.py` | Fix 1: wrap `_run_llm`; Fix 2: accumulate warnings in return value |
| `src/suwmairka/qtapp/project_window.py` | Fix 2: show warnings in status bar on success; Fix 3: `_run_local_parts` error reporting |
| `tests/test_qt_project_window.py` | Fix 4: add worker LLM test with `Popen` patch; Fix 5: add `apply=True` parts test |

---

## 6. Evidence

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
