"""Background worker for the non-blocking Analyze / local-AI-hints steps.

The GUI thread stays responsive: a separate PlaneProject instance is loaded from
``project.json`` inside a QThread, processed view-by-view with progress messages,
and saved atomically back to disk.  The window reloads the saved project when
the worker finishes.  Local VLM hints run through a cancellable subprocess.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal

from ..plane_project import PLAN_ROLES, SIDE_ROLES, PlaneProject, plane_dims


def select_llm_views(project: PlaneProject, include_side: bool = False) -> list[dict[str, Any]]:
    """Images sent to the optional local VLM.

    By default only cleaned top/bottom PLAN images are analysed: the VLM's
    useful outputs here are plan connector/part labels and unrelated-element
    filtering; side-view connector/outline hints are discarded and role guesses
    on sides are unreliable, so analysing side photos only costs time.  If no
    plan views exist (or the user opts in), all views are included.
    """
    plan = [
        v for v in project.views
        if v.get("role") in PLAN_ROLES and (v.get("llm_input") or v.get("photo"))
    ]
    if include_side or not plan:
        return [v for v in project.views if v.get("llm_input") or v.get("photo")]
    return plan


class _Cancelled(Exception):
    pass


class AnalysisWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        work_dir: str | Path,
        *,
        run_llm: bool = False,
        llm_only: bool = False,
        include_side: bool = False,
        label_parts: bool = True,
        llm_script: str = "",
        llm_py: str = "",
        llm_root: str = "",
        llm_env: dict[str, str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.work_dir = Path(work_dir)
        self.run_llm = bool(run_llm)
        self.llm_only = bool(llm_only)
        self.include_side = bool(include_side)
        self.label_parts = bool(label_parts)
        self.llm_script = str(llm_script)
        self.llm_py = str(llm_py)
        self.llm_root = str(llm_root)
        self.llm_env = dict(llm_env or {})
        self._proc: subprocess.Popen[str] | None = None

    # -- cancellation --------------------------------------------------------
    def cancel(self) -> None:
        self.requestInterruption()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def _check_cancel(self) -> None:
        if self.isInterruptionRequested():
            raise _Cancelled()

    # -- worker body ---------------------------------------------------------
    def run(self) -> None:  # noqa: D401
        try:
            project, applied, llm_selected, llm_warnings = self._run_steps()
            self._check_cancel()
            self.finished_ok.emit({
                "project": project.to_dict(),
                "llm_applied": applied,
                "llm_selected": llm_selected,
                "llm_skipped": max(0, len(project.views) - len(llm_selected)),
                "llm_warnings": llm_warnings,
            })
        except _Cancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")

    def _run_steps(self) -> tuple[PlaneProject, dict[str, Any] | None, list[str], list[str]]:
        project_path = self.work_dir / "project.json"
        data = json.loads(project_path.read_text(encoding="utf-8"))
        project = PlaneProject.from_dict(data, self.work_dir)
        applied: dict[str, Any] | None = None
        if not self.llm_only:
            self.progress.emit("Classifying photos…")
            project.classify_roles()
            self._check_cancel()
            views = list(project.views)
            plan = [v for v in views if v["role"] in PLAN_ROLES]
            total = max(1, len(views))
            done = 0
            for v in plan:
                self._check_cancel()
                self.progress.emit(
                    f"Tracing {str(v.get('role', 'photo')).capitalize()} photo · {v.get('name', '')} ({done + 1}/{total})"
                )
                project.process_view(v["id"], force=True)
                done += 1
                self._check_cancel()
            self.progress.emit("Fusing top + bottom outlines…")
            project._fuse_plan_outlines()
            self._check_cancel()
            self.progress.emit("Matching side views and measuring heights…")
            project.classify_side_roles()
            self._check_cancel()
            side = [v for v in project.views if v["role"] not in PLAN_ROLES]
            for v in side:
                self._check_cancel()
                self.progress.emit(
                    f"Rectifying {str(v.get('role', 'photo')).capitalize()} side view · {v.get('name', '')} ({done + 1}/{total})"
                )
                project.process_view(v["id"], force=True)
                done += 1
                self._check_cancel()
            project.analyze_side_views()
            self._check_cancel()
            self.progress.emit("Projecting cutouts and preparing images…")
            project._fuse_plan_outlines()
            project.project_cutouts()
            project._build_llm_inputs()
            project.compute_guidance()
            project.refresh_photo_checks()
            project.save()
            self._check_cancel()
        llm_selected: list[str] = []
        llm_warnings: list[str] = []
        if self.run_llm and self.llm_script and self.llm_py:
            try:
                self._verify_side_roles(project)
            except _Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001
                msg = f"Side-role check skipped: {exc}"
                self.progress.emit(msg)
                llm_warnings.append(msg)
            self._check_cancel()
            selected_views = select_llm_views(project, self.include_side)
            if selected_views:
                llm_selected = [str(v.get("name", v.get("id", ""))) for v in selected_views]
                scope = f"{len(selected_views)} top/bottom photo{'s' if len(selected_views) != 1 else ''}"
                self.progress.emit(f"Running AI hints on {scope}…")
                try:
                    applied = self._run_llm(project, selected_views)
                except _Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001
                    msg = f"AI view hints skipped: {exc}"
                    self.progress.emit(msg)
                    llm_warnings.append(msg)
                    applied = None
                self._check_cancel()
                parts = None
                if self.label_parts:
                    try:
                        parts = self._run_parts_llm(project, selected_views)
                    except _Cancelled:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        msg = f"Part labelling skipped: {exc}"
                        self.progress.emit(msg)
                        llm_warnings.append(msg)
                        parts = None
                if parts:
                    applied = dict(applied or {})
                    applied["parts"] = int(parts.get("features", 0))
                    applied["parts_added"] = int(parts.get("added", 0))
                project.compute_guidance()
                project.save()
            else:
                self.progress.emit("AI hints skipped: no top/bottom photos to analyze.")
        saved = PlaneProject.from_dict(
            json.loads(project_path.read_text(encoding="utf-8")), self.work_dir
        )
        saved.save()
        return saved, applied, llm_selected, llm_warnings

    def _parts_script(self) -> Path | None:
        if not self.llm_script:
            return None
        path = Path(self.llm_script).with_name("detect_planes_llm.py")
        return path if path.is_file() else None

    def _run_script(self, args: list[str], out_json: Path, label: str) -> dict[str, Any]:
        env = dict(os.environ)
        env.update(self.llm_env)
        proc = subprocess.Popen(
            [self.llm_py, *args, "--out", str(out_json)],
            cwd=self.llm_root or None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._proc = proc
        lines: list[str] = []
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    lines.append(line)
                    text = line.strip()
                    if text:
                        self.progress.emit(f"{label}: {text[:110]}")
                    if self.isInterruptionRequested():
                        proc.terminate()
                        raise _Cancelled()
            try:
                rc = proc.wait(timeout=30)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"{label} timed out") from exc
        except _Cancelled:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
            self._proc = None
        if self.isInterruptionRequested():
            raise _Cancelled()
        if rc != 0 or not out_json.is_file():
            tail = "".join(lines)[-240:].strip()
            raise RuntimeError(f"{label} failed: {tail or f'exit {rc}'}")
        return json.loads(out_json.read_text(encoding="utf-8"))

    def _run_llm(self, project: PlaneProject, selected_views: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        manifest_path = self.work_dir / "llm_manifest.json"
        manifest: dict[str, Any] = {"views": {}}
        for v in (selected_views if selected_views is not None else select_llm_views(project, self.include_side)):
            entry: dict[str, Any] = {"path": v.get("llm_input") or v.get("photo")}
            if v.get("llm_input") and v.get("llm_content_norm"):
                entry["content_norm"] = v["llm_content_norm"]
            origin = v.get("llm_origin_mm") or []
            size = v.get("llm_size_mm") or []
            if len(origin) == 2 and len(size) == 2:
                try:
                    entry["frame_mm"] = [float(origin[0]), float(origin[1]), float(size[0]), float(size[1])]
                except (TypeError, ValueError):
                    pass
            entry["project_role"] = str(v.get("role") or "")
            manifest["views"][v["name"]] = entry
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        out_json = self.work_dir / "llm_view_hints.json"
        data = self._run_script(
            [self.llm_script, "--manifest", str(manifest_path)], out_json, "Local AI hints",
        )
        applied = project.apply_llm_hints(data, save=False)
        return applied or {}

    def _run_parts_llm(self, project: PlaneProject, selected_views: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        script = self._parts_script()
        if script is None:
            return None
        views = [
            v for v in (selected_views if selected_views is not None else select_llm_views(project, self.include_side))
            if v.get("role") in PLAN_ROLES and v.get("plane_image") and Path(str(v["plane_image"])).is_file()
        ]
        if not views:
            return None
        manifest: dict[str, Any] = {"views": {}}
        for v in views:
            local_w, local_h = plane_dims(v["role"], project.width_mm, project.depth_mm, project.height_mm)
            manifest["views"][v["name"]] = {
                "path": str(v["plane_image"]),
                "width_mm": float(local_w),
                "height_mm": float(local_h),
            }
        manifest_path = self.work_dir / "llm_parts_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self.progress.emit(f"Labelling parts on {len(views)} top/bottom photo{'s' if len(views) != 1 else ''}…")
        out_json = self.work_dir / "llm_part_hints.json"
        data = self._run_script(
            [str(script), "--manifest", str(manifest_path)], out_json, "Local AI parts",
        )
        return project.apply_part_hints(data, save=False)

    def _verify_side_roles(self, project: PlaneProject) -> None:
        """Verify low-confidence auto side roles with a top+side VLM prompt."""
        script = Path(self.llm_script) if self.llm_script else Path()
        if not script.is_file():
            return
        candidates = [
            v for v in project.views
            if v.get("role") in SIDE_ROLES
            and str(v.get("role_source") or "") == "auto_content"
            and float((v.get("metrics") or {}).get("side_role_score", 1.0) or 0.0) < 0.4
        ]
        if not candidates:
            return
        project._build_llm_inputs()
        plan_views = [v for v in project.plan_views() if v.get("llm_input") or v.get("padded_plane_image") or v.get("plane_image")]
        top = next((v for v in plan_views if v.get("role") == "top"), plan_views[0] if plan_views else None)
        if top is None:
            return
        top_path = top.get("llm_input") or top.get("padded_plane_image") or top.get("plane_image")
        manifest = {
            "top": {"path": str(top_path)},
            "sides": {
                str(v["name"]): {"path": str(v.get("llm_input") or v.get("photo") or "")}
                for v in candidates if v.get("llm_input") or v.get("photo")
            },
        }
        if not manifest["sides"]:
            return
        manifest_path = self.work_dir / "side_role_verify_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        out_json = self.work_dir / "side_role_verify.json"
        self.progress.emit(f"Verifying {len(manifest['sides'])} uncertain side view role{'s' if len(manifest['sides']) != 1 else ''}…")
        data = self._run_script(
            [self.llm_script, "--verify-side-manifest", str(manifest_path)], out_json, "Local AI role check",
        )
        verified = data.get("views") if isinstance(data, dict) else {}
        if not isinstance(verified, dict):
            return
        changed = False
        for v in candidates:
            entry = verified.get(str(v["name"]))
            role = str(entry.get("role") or "").lower() if isinstance(entry, dict) else ""
            if role not in SIDE_ROLES:
                continue
            v["metrics"] = {**(v.get("metrics") or {}), "side_role_verify": {"role": role}}
            if role != v.get("role"):
                v["role"] = role
                v["role_source"] = "llm_verified"
                v["processed"] = False
                v.pop("wall_u_flipped", None)
                project.process_view(v["id"], force=True)
                changed = True
        if changed:
            project.analyze_side_views()
            project._fuse_plan_outlines()
            project.project_cutouts()
            project._build_llm_inputs()
            project.compute_guidance()
