"""End-to-end smoke automation for ProjectWindow (source or frozen bundle).

Run with:  suwmairka app --smoke <out_dir>   or   "Suwmairka" --smoke <out_dir>
Writes smoke.json plus deterministic widget screenshots to <out_dir>.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageOps

from PySide6 import __version__ as PYSIDE_VERSION
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from .state import HoleDraft


class SmokeFailure(RuntimeError):
    pass


def _side_image(path: Path) -> None:
    img = Image.new("RGB", (900, 500), (240, 238, 234))
    dr = ImageDraw.Draw(img)
    dr.rectangle([30, 20, 870, 480], fill=(232, 230, 226))
    dr.rectangle([150, 210, 760, 292], fill=(58, 66, 78))
    dr.rectangle([200, 160, 380, 292], fill=(190, 90, 75))
    dr.rectangle([470, 190, 660, 260], fill=(120, 130, 170))
    img.save(path)


class SmokeRunner:
    def __init__(self, window, out_dir: Path, photo_path: str, *, save_dir: str | None = None) -> None:
        self.window = window
        self.out_dir = Path(out_dir)
        self.photo_path = str(photo_path)
        self.save_dir = Path(save_dir) if save_dir else self.out_dir / "saved"
        self.summary: dict[str, Any] = {}
        self.error: str | None = None

    def spin(self, ms: int = 120) -> None:
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    def wait_until(self, predicate: Callable[[], bool], timeout_s: float, label: str) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            QApplication.processEvents()
            if predicate():
                return
            self.spin(40)
        if not predicate():
            raise SmokeFailure(f"Timed out after {timeout_s:.0f}s waiting for {label}")

    def grab(self, name: str) -> str:
        QApplication.processEvents()
        self.spin(160)
        pix = self.window.grab()
        path = self.out_dir / name
        if not pix.save(str(path)):
            raise SmokeFailure(f"Could not save screenshot {path}")
        return str(path)

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        code = 0
        try:
            self._run()
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            code = 1
            try:
                self.grab("smoke-failure.png")
            except Exception:
                pass
        self._finish(code)

    def _finish(self, code: int) -> None:
        result = {"ok": code == 0, "error": self.error, "result": self.summary, "save_dir": str(self.save_dir)}
        text = json.dumps(result, indent=2, sort_keys=True)
        (self.out_dir / "smoke.json").write_text(text + "\n", encoding="utf-8")
        print("QT_SMOKE_RESULT_BEGIN")
        print(text)
        print("QT_SMOKE_RESULT_END")
        sys.stdout.flush()
        QApplication.instance().exit(code)

    def _run(self) -> None:
        win = self.window
        self.spin(300)
        self.summary["app"] = {
            "platform": QApplication.instance().platformName(),
            "style": getattr(QApplication.instance().style(), "name", lambda: QApplication.instance().style().objectName())(),
            "qt": QApplication.instance().property("qt_version") or __import__("PySide6.QtCore", fromlist=["qVersion"]).qVersion(),
            "pyside6": PYSIDE_VERSION,
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "window_size": [win.width(), win.height()],
            "dpr": win.devicePixelRatioF(),
            "icon_available": not win.windowIcon().isNull(),
        }
        if not hasattr(win, "project") or not hasattr(win, "photos_list"):
            raise SmokeFailure("SmokeRunner requires ProjectWindow")
        bottom_path = self.out_dir / "smoke-bottom.png"
        side_path = self.out_dir / "smoke-side.png"
        image = ImageOps.exif_transpose(Image.open(self.photo_path)).convert("RGB")
        image.save(bottom_path)
        _side_image(side_path)
        win.import_photos([self.photo_path, str(bottom_path), str(side_path)])
        self.spin(180)
        if not win.photos_list.count() or not win.photos_preview.has_content():
            raise SmokeFailure("Photos step list/preview not available")
        self.summary["screenshots"] = [self.grab("qt-app-flow-photos.png")]

        if not win.start_analysis(run_llm=False):
            raise SmokeFailure("Async analysis did not start")
        self.spin(80)
        if not win._busy or win.analysis_progress_label.text() == "":
            raise SmokeFailure("Analyze progress panel not visible while busy")
        self.summary["screenshots"].append(self.grab("qt-app-flow-analyzing.png"))
        self.wait_until(lambda: not win._busy, 180.0, "analysis completion")
        if win.step != 1:
            raise SmokeFailure(f"Expected Analyze step after start, got {win.step}")
        roles = {v["name"]: v["role"] for v in win.project.views}
        if "top" not in roles.values() or "bottom" not in roles.values():
            raise SmokeFailure(f"Plan roles not assigned: {roles}")
        top = win.project.top_view()
        if top is None or len(top.get("outline_mm") or []) < 8:
            raise SmokeFailure("Top outline missing or too coarse")
        self.summary["screenshots"].append(self.grab("qt-app-flow-analyze.png"))

        win.go_step(2)
        self.spin(150)
        if win._outline_adapter is None or not win._outline_adapter.shape_draft:
            raise SmokeFailure("Outline canvas not loaded")
        keys = [k for k, _v in win._outline_views()]
        if "bottom" not in keys:
            raise SmokeFailure(f"Bottom outline view tab missing: {keys}")
        bottom = next(v for v in win.project.views if v["role"] == "bottom")
        win.select_outline_view(bottom["id"])
        self.spin(120)
        if win._outline_adapter.view.get("role") != "bottom":
            raise SmokeFailure("Bottom outline photo did not load")
        self.summary["screenshots"].append(self.grab("qt-app-flow-outline.png"))

        win.go_step(3)
        self.spin(120)
        win.set_edit_scope("parts")
        self.spin(120)
        if win._edit_adapter is None or not win._edit_adapter.planes_edit_mode:
            raise SmokeFailure("Parts editor not loaded")
        if not win.parts_list.count():
            raise SmokeFailure("Detected components list is empty")
        self.summary["screenshots"].append(self.grab("qt-app-flow-parts.png"))
        win.set_edit_scope("holes")
        self.spin(120)
        if win._edit_adapter is None or not win._edit_adapter.hole_draft:
            raise SmokeFailure("Holes editor has no holes")
        self.summary["screenshots"].append(self.grab("qt-app-flow-holes.png"))

        win.go_step(4)
        self.spin(180)
        if win.export_3d.project_scene is None:
            raise SmokeFailure("3D validation preview not populated")
        scene = win._scene_data()
        if abs(float(win.export_3d.project_scene.get("board_thickness_mm", 0.0)) - win.project.board_thickness_mm) > 1e-6:
            raise SmokeFailure("3D scene thickness mismatch")
        if not scene.get("parts"):
            raise SmokeFailure("3D scene has no parts")
        self.summary["screenshots"].append(self.grab("qt-app-flow-export.png"))
        win.set_export_preview("2d")
        self.spin(140)
        if win.export_2d.project_scene is None or win.export_2d_plane_combo.count() < 1:
            raise SmokeFailure("2D validation overlay not populated")
        self.summary["screenshots"].append(self.grab("qt-app-flow-export-2d.png"))

        out_files = win.export_to(self.out_dir / "project_export")
        planes = out_files.get("planes") or {}
        if "top" not in planes or "bottom" not in planes:
            raise SmokeFailure(f"Export missing plan planes: {sorted(planes)}")
        for key in ("obj", "stl", "threemf", "glb"):
            if not Path(out_files.get(key) or "").is_file():
                raise SmokeFailure(f"Export missing 3D file: {key}")
        ports = json.loads(Path(out_files["ports"]).read_text(encoding="utf-8"))
        project_json = json.loads(Path(out_files["project_json"]).read_text(encoding="utf-8"))
        self.summary["project_flow"] = {
            "steps": 5,
            "roles": roles,
            "top_outline_corners": len(top.get("outline_mm") or []),
            "outline_source": top.get("outline_source"),
            "shared_outline": bool(bottom.get("shared_outline")),
            "outline_tabs": keys,
            "thickness_mm": win.project.board_thickness_mm,
            "thickness_measured_mm": win.project.thickness_measured_mm,
            "ports": len(ports.get("ports") or []),
            "export_planes": sorted(planes),
            "export_3d": ["stl", "3mf", "glb", "obj"],
            "joint_parts": len(project_json.get("joint_parts") or []),
            "joint_connectors": len(win.project.all_connectors()),
            "scene_parts": len(scene.get("parts") or []),
            "scene_top_parts": sum(1 for f in scene.get("parts") or [] if f.get("side") == "top"),
            "scene_bottom_parts": sum(1 for f in scene.get("parts") or [] if f.get("side") == "bottom"),
            "cutout_components": [c.get("label") for c in ((top.get("metrics") or {}).get("outline_fusion") or {}).get("cutout_components") or []],
            "side_measurements": [
                {"view_id": m.get("view_id"), "role": m.get("role"), "status": m.get("status"), "segments": len(m.get("segments") or [])}
                for m in win.project.side_measurements
            ],
        }
        # Copy the primary exports to save_dir.
        for key, suggested in (("project_json", "pcb_report.json"), ("obj", "pcb_enclosure.obj")):
            src = Path(out_files.get(key) or "")
            if src.is_file():
                (self.save_dir / suggested).write_bytes(src.read_bytes())
        top_svg = Path(planes["top"]["svg"])
        if top_svg.is_file():
            (self.save_dir / "pcb_outline.svg").write_bytes(top_svg.read_bytes())
        win.close()
        self.spin(80)
