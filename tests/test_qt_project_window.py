"""Offscreen tests for the 5-step ProjectWindow."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from suwmairka.qtapp.project_window import ProjectWindow
from suwmairka.synth import CASES, make_case


def _side_image(path: Path) -> None:
    img = Image.new("RGB", (900, 500), (240, 238, 234))
    dr = ImageDraw.Draw(img)
    dr.rectangle([30, 20, 870, 480], fill=(232, 230, 226))
    dr.rectangle([150, 210, 760, 300], fill=(48, 54, 60))
    dr.rectangle([200, 160, 380, 310], fill=(175, 75, 55))
    dr.rectangle([470, 190, 660, 270], fill=(145, 145, 150))
    img.save(path)


def _set(edit, text: str) -> None:
    edit.setFocus()
    edit.setText(str(text))
    edit.textEdited.emit(str(text))
    QApplication.processEvents()


def test_project_flow_outline_fusion_edit_parts_holes_and_export(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top_photo = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top_photo, quality=92)
    bottom_photo = tmp_path / "bottom.jpg"
    Image.open(top_photo).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom_photo, quality=92)
    side = tmp_path / "side.png"
    _side_image(side)

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    assert os.environ.get("SUWMAIRKA_DISABLE_AUTO_LLM") == "1"
    win.project.width_mm, win.project.depth_mm, win.project.height_mm = 100.0, 65.0, 20.0
    win.show()
    qapp.processEvents()
    try:
        assert win.step == 0
        win.import_photos([str(top_photo), str(bottom_photo), str(side)])
        qapp.processEvents()
        assert len(win.project.views) == 3
        assert win.photos_list.count() == 3
        # Analyze automatically classifies top/bottom/front, fuses top+bottom outline and preprocesses.
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        assert win.step == 1
        roles = {v["role"]: v for v in win.project.views}
        assert set(roles) == {"top", "bottom", "front"}
        top, bottom = roles["top"], roles["bottom"]
        assert top["outline_source"] == "fused_top_bottom" and bottom["shared_outline"] is True
        assert top["metrics"].get("outline_fusion", {}).get("partner") == bottom["id"]
        top_poly = top["outline_mm"]
        bottom_poly = bottom["outline_mm"]
        assert len(top_poly) >= 4 and len(bottom_poly) == len(top_poly)
        # Flipped mirror of top outline equals bottom outline (within rounding/order).
        mirrored = sorted((round(100.0 - x, 2), round(y, 2)) for x, y in top_poly)
        assert mirrored == sorted((round(x, 2), round(y, 2)) for x, y in bottom_poly)
        assert top.get("llm_input") and Path(top["llm_input"]).is_file()
        # Cleaned LLM input uses the padded rectified photo (overhang margin),
        # not the board-only crop shown by plane_image.
        assert top.get("llm_padded") is True
        assert Image.open(top["llm_input"]).width > Image.open(top["plane_image"]).width
        assert (top.get("preprocess") or {}).get("cleaned") is True
        assert win.project.board_thickness_mm == 1.6
        assert win.analyze_checklist.text()
        assert "fused top+bottom" in win.analyze_checklist.text().lower()
        assert win._guidance_text_cache

        # Step 3: outline editing keeps top/bottom shared (mirrored).
        win.go_step(2)
        qapp.processEvents()
        assert win._outline_adapter is not None
        # The Outline canvas shows the padded rectified photo so USB sockets
        # overhanging the PCB edge remain visible, not cropped at the board.
        rect = win.outline_canvas.image_rect_mm
        assert rect is not None and rect[0] < 0 and rect[1] < 0 and rect[2] > 100 and rect[3] > 65
        st = win._outline_adapter
        st.selected_shape_vertex = 0
        win._refresh_outline_point_fields()
        qapp.processEvents()
        lw, lh = st.board_dims()
        ox, oy = st.shape_draft[0]
        nx = round(ox - 0.3 if ox > lw - 1 else ox + 0.3, 3)
        ny = round(oy - 0.3 if oy > lh - 1 else oy + 0.3, 3)
        _set(win.pt_x, nx)
        _set(win.pt_y, ny)
        win._on_outline_point_edited()
        qapp.processEvents()
        top_after = win.project.top_view()["outline_mm"]
        bottom_after = next(v for v in win.project.views if v["role"] == "bottom")["outline_mm"]
        assert any(abs(x - nx) < 1e-3 and abs(y - ny) < 1e-3 for x, y in top_after)
        mirrored_after = sorted((round(100.0 - x, 2), round(y, 2)) for x, y in top_after)
        assert mirrored_after == sorted((round(x, 2), round(y, 2)) for x, y in bottom_after)
        # PCB thickness edit + FR4 preset
        _set(win.thickness_edit, "1.2")
        win.apply_dimensions()
        qapp.processEvents()
        assert abs(win.project.board_thickness_mm - 1.2) < 1e-6
        # Applying board size reports and enforces the final outline extents.
        board_meas = win.project.top_view()["outline_measurements"]
        assert board_meas["width_mm"] == pytest.approx(100.0)
        assert board_meas["height_mm"] == pytest.approx(65.0)
        assert "outline 100.00 × 65.00 mm" in win.status_label.text()
        win.fr4_btn.click()
        win.apply_dimensions()
        qapp.processEvents()
        assert abs(win.project.board_thickness_mm - 1.6) < 1e-6

        # Step 4: parts (add/edit connector) + holes (edit/delete existing).
        win.go_step(3)
        qapp.processEvents()
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win._edit_adapter is not None
        before_feats = len(win.project.top_view()["features"])
        win.edit_add_btn.click()  # add part
        qapp.processEvents()
        assert len(win.project.top_view()["features"]) == before_feats + 1
        _set(win.f_label, "USB-A")
        _set(win.f_x, "30.0")
        _set(win.f_y, "0.0")
        _set(win.f_w, "14.0")
        _set(win.f_h, "6.0")
        _set(win.f_height, "12.0")
        win._on_part_edited()
        qapp.processEvents()
        feat = next(f for f in win.project.top_view()["features"] if f["label"] == "USB-A")
        assert feat["source"] == "manual" and feat["confirmed"] is True and abs(feat["x_mm"] - 30.0) < 1e-6

        win.set_edit_scope("holes")
        qapp.processEvents()
        hst = win._edit_adapter
        assert hst is not None and len(hst.hole_draft) >= 1
        h0 = hst.hole_draft[0]
        hst.selected_hole_id = h0.id
        win._refresh_edit_inspector()
        qapp.processEvents()
        nhx = round(min(lw - 1.0, max(1.0, h0.x_mm + 0.5)), 3)
        nhd = 3.0
        _set(win.h_x, nhx)
        _set(win.h_d, nhd)
        win._on_hole_edited()
        qapp.processEvents()
        holes_now = (win.project.top_view().get("board") or {}).get("holes") or []
        assert any(abs(float(h["x_mm"]) - nhx) < 1e-3 and abs(float(h["diameter_mm"]) - 3.0) < 1e-3 for h in holes_now)
        n_holes = len(holes_now)
        win.delete_edit_selection()
        qapp.processEvents()
        holes_after = (win.project.top_view().get("board") or {}).get("holes") or []
        assert len(holes_after) == n_holes - 1

        # Step 5: review/export 2D and 3D CAD files; top connectors/projection in ports.json.
        win.go_step(4)
        qapp.processEvents()
        assert win.export_checks.text() and "Connectors" in win.export_checks.text()
        assert "PCB" not in win.export_checks.text()
        assert win.export_summary.text().count("PCB") == 1
        files = win.export_to(tmp_path / "export")
        assert files and set(files["planes"]) == {"top", "bottom", "front"}
        ports = json.loads(Path(files["ports"]).read_text())
        usb = [p for p in ports["ports"] if p["label"] == "USB-A"]
        assert usb and usb[0]["top_rect_mm"][:2] == [30.0, 0.0] and usb[0]["width_mm"] == 14.0
        assert Path(files["planes"]["top"]["svg"]).is_file() and Path(files["planes"]["top"]["dxf"]).is_file()
        assert Path(files["obj"]).is_file() and Path(files["project_json"]).is_file()
        assert Path(files["ports"]).is_file()
        assert (tmp_path / "export" / "planes" / f"top_{top['id']}.svg").exists()
    finally:
        win.close()
        win.deleteLater()


def _wait_until_busy_done(qapp, win: ProjectWindow, timeout: float = 120.0) -> None:
    import time

    t0 = time.time()
    while win._busy and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()
    assert not win._busy, "background analysis did not finish in time"


def test_photos_step_preview_labels_quality_duplicates_and_remove(qapp, tmp_path: Path, monkeypatch) -> None:
    from PIL import ImageFilter

    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    src = tmp_path / "synth" / "photo.jpg"
    top = tmp_path / "top.jpg"
    Image.open(src).convert("RGB").save(top, quality=92)
    dup = tmp_path / "top-copy.jpg"
    Image.open(top).save(dup, quality=92)
    soft = tmp_path / "soft.jpg"
    Image.open(top).filter(ImageFilter.GaussianBlur(5)).save(soft, quality=80)
    side = tmp_path / "side.png"
    _side_image(side)

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(dup), str(side), str(soft)])
        qapp.processEvents()
        assert win.photos_list.count() == 4
        assert win.photos_preview.has_content()
        views = {v["name"]: v for v in win.project.views}
        assert views["top-copy.jpg"]["duplicate_of"] == views["top.jpg"]["id"]
        assert float(views["soft.jpg"]["photo_quality"]["sharpness"]) < float(views["top.jpg"]["photo_quality"]["sharpness"])
        # Select the duplicate and verify the preview/info warns and can label/remove it.
        for row in range(win.photos_list.count()):
            item = win.photos_list.item(row)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == views["top-copy.jpg"]["id"]:
                win.photos_list.setCurrentRow(row)
                break
        qapp.processEvents()
        info = win.photos_quality_label.text()
        assert "Resolution" in info and "sharpness" in info
        assert "duplicate" in info.lower()
        # Rotate/flip in Photos tab before Analyze (persisted and previewed upright).
        win.photos_rotate_combo.setCurrentIndex(win.photos_rotate_combo.findData(90))
        qapp.processEvents()
        dup_view = win.project.view(views["top-copy.jpg"]["id"])
        assert dup_view["rotation_deg"] == 90 and dup_view["orientation_source"] == "manual"
        assert win.photos_preview.has_content()
        assert "90°" in win.photos_preview_title.text()
        assert Path(win.photos_preview.source_path or "").is_file()
        landed = Image.open(win.photos_preview.source_path)
        original_size = Image.open(top).size
        assert landed.size == (original_size[1], original_size[0])
        win.photos_flip_check.setChecked(True)
        qapp.processEvents()
        assert win.project.view(views["top-copy.jpg"]["id"])["flip_h"] is True
        # Assign a plane label at import stage.
        win.photos_role_combo.setCurrentIndex(win.photos_role_combo.findData("bottom"))
        qapp.processEvents()
        assert win.project.view(views["top-copy.jpg"]["id"])["role"] == "bottom"
        assert win.project.view(views["top-copy.jpg"]["id"])["role_source"] == "manual"
        # Remove the duplicate from the list.
        win.remove_photo_btn.click()
        qapp.processEvents()
        assert len(win.project.views) == 3
        assert all(v["name"] != "top-copy.jpg" for v in win.project.views)
        assert win.photos_list.count() == 3
        assert win.photos_summary.text()
    finally:
        win.close()
        win.deleteLater()


def test_analyze_is_non_blocking_with_progress_remove_and_ai_explanation(qapp, tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtCore import Qt

    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    bottom = tmp_path / "bottom.jpg"
    Image.open(top).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom, quality=92)
    side = tmp_path / "side.png"
    _side_image(side)

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(bottom), str(side)])
        qapp.processEvents()
        assert win.step == 0
        win.next_btn.click()
        qapp.processEvents()
        # Switched immediately to Analyze with a visible spinner/progress panel.
        assert win.step == 1
        assert win._busy and win._worker is not None
        assert win.analysis_panel.isVisible()
        assert win.analysis_progress_label.text()
        assert win._spinner_timer.isActive()
        tip = win.run_llm_btn.toolTip().lower()
        assert "top/bottom" in tip or "available" in tip
        assert not win.next_btn.isEnabled()
        _wait_until_busy_done(qapp, win)
        assert win.step == 1
        assert not win.analysis_panel.isVisible()
        roles = {v["role"] for v in win.project.views}
        assert {"top", "bottom", "front"} <= roles
        top_v = win.project.top_view()
        assert top_v is not None and top_v["outline_source"] == "fused_top_bottom"
        assert len(top_v["outline_mm"]) >= 4
        assert win.next_btn.isEnabled()
        # Original preview shows the same EXIF/rotation-oriented photo that processing uses.
        win.show_original_check.setChecked(True)
        qapp.processEvents()
        assert win.show_original_check.isChecked()
        assert Path(win.analyze_preview.source_path or "").resolve() == Path(win.project.oriented_photo_path(top_v["id"])).resolve()
        win.show_original_check.setChecked(False)
        qapp.processEvents()
        assert not win.show_original_check.isChecked()
        assert win._undo_hint and win._redo_hint

        # Remove a photo from the Analyze list (keyboard shortcut action).
        target_id = next(v["id"] for v in win.project.views if v["role"] == "front")
        for row in range(win.analyze_list.count()):
            item = win.analyze_list.item(row)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == target_id:
                win.analyze_list.setCurrentRow(row)
                break
        win.remove_selected_analyze_photo()
        qapp.processEvents()
        assert len(win.project.views) == 2
        assert all(v["id"] != target_id for v in win.project.views)
        assert win.analyze_list.count() == 2

        # Without the local helper the optional AI button explains itself
        # instead of blocking or failing silently.
        monkeypatch.setattr(win, "_local_llm_available", lambda: False)
        win.run_llm_btn.click()
        qapp.processEvents()
        assert "Import hints" in win.status_label.text()
        assert not win._busy
    finally:
        win.close()
        win.deleteLater()


def test_parts_can_overhang_pcb_edge_and_canvas_maps_outside_board(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.project.width_mm, win.project.depth_mm, win.project.height_mm = 100.0, 65.0, 20.0
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top)])
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        st = win._edit_adapter
        assert st is not None
        # Canvas supports a viewpad so negative/overhanging coordinates are visible.
        canvas = win.edit_canvas
        assert canvas.view_pad_mm > 0
        p_neg = canvas.to_widget(-3.0, -2.0)
        p_zero = canvas.to_widget(0.0, 0.0)
        assert p_neg.x() < p_zero.x() and p_neg.y() < p_zero.y()
        back = canvas.to_content(p_neg)
        assert abs(back[0] + 3.0) < 1e-3 and abs(back[1] + 2.0) < 1e-3

        win.edit_add_btn.click()
        qapp.processEvents()
        _set(win.f_label, "USB-A overhang")
        _set(win.f_x, "-3.0")
        _set(win.f_y, "-2.0")
        _set(win.f_w, "16.0")
        _set(win.f_h, "8.0")
        _set(win.f_height, "12.0")
        win._on_part_edited()
        qapp.processEvents()
        assert not win.edit_error.isVisible()
        feat = next(f for f in win.project.top_view()["features"] if f["label"] == "USB-A overhang")
        assert feat["x_mm"] == -3.0 and feat["y_mm"] == -2.0 and feat["source"] == "manual"
        # Also allow overhang beyond the far board edges.
        _set(win.f_x, "95.0")
        _set(win.f_y, "60.0")
        win._on_part_edited()
        qapp.processEvents()
        feat = next(f for f in win.project.top_view()["features"] if f["label"] == "USB-A overhang")
        assert feat["x_mm"] == 95.0 and feat["y_mm"] == 60.0 and feat["x_mm"] + feat["w_mm"] > 100.0
        # Insane coordinates outside the sanity bound are rejected with a clear message.
        _set(win.f_x, "200.0")
        win._on_part_edited()
        qapp.processEvents()
        assert win.edit_error.isVisible() and "overhang" in win.edit_error.text().lower()
        # Export includes the overhanging connector rectangle.
        win.go_step(4)
        qapp.processEvents()
        files = win.export_to(tmp_path / "export")
        ports = json.loads(Path(files["ports"]).read_text())
        port = next(p for p in ports["ports"] if p["label"] == "USB-A overhang")
        assert port["top_rect_mm"][0] == 95.0 and port["top_rect_mm"][2] == 16.0
    finally:
        win.close()
        win.deleteLater()


def test_3d_scene_uses_slab_thickness_and_2d_overlay_validates_geometry(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    bottom = tmp_path / "bottom.jpg"
    Image.open(top).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom, quality=92)
    side = tmp_path / "side.png"
    _side_image(side)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.project.width_mm, win.project.depth_mm, win.project.height_mm = 100.0, 65.0, 20.0
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(bottom), str(side)])
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        win.go_step(4)
        qapp.processEvents()
        scene = win.export_3d.project_scene
        assert scene is not None
        assert abs(scene["board_thickness_mm"] - 1.6) < 1e-9
        assert scene["board_top_z_mm"] == 0.0
        assert scene["parts"], "3D scene should include all identified parts"
        sides = {p.get("side") for p in scene["parts"]}
        assert sides <= {"top", "bottom"}
        # Slab z levels are separated by PCB thickness in the widget's fit.
        assert abs(win.export_3d.thickness_mm - 1.6) < 1e-9
        # 3D view presets + enclosure toggle + actual rendering.
        win.view_bottom_btn.click()
        qapp.processEvents()
        assert win.export_3d.elev_deg < 0
        win.enclosure_check.setChecked(True)
        qapp.processEvents()
        assert win.export_3d.show_enclosure is True
        pm3 = win.export_3d.grab()
        assert not pm3.isNull() and pm3.width() > 100
        # 2D is an overlay of outline + parts + holes on the photo, not a raw photo viewer.
        win.preview_2d_btn.click()
        qapp.processEvents()
        assert win._export_preview_mode == "2d"
        assert win.export_2d.project_scene is not None
        assert win.export_2d_plane_combo.count() >= 3
        view_ids = [win.export_2d_plane_combo.itemData(i) for i in range(win.export_2d_plane_combo.count())]
        roles = {win.project.view(str(vid))["role"] for vid in view_ids}
        assert "top" in roles and "bottom" in roles and "front" in roles
        top_scene = win._scene_data()
        assert top_scene["outline_mm"] and top_scene["views"]
        pm2 = win.export_2d.grab()
        assert not pm2.isNull() and pm2.width() > 100
        # Switch to bottom plane overlay and render (selected by view id so duplicate roles work).
        bottom_id = next(v["id"] for v in win.project.views if v["role"] == "bottom")
        win.export_2d_plane_combo.setCurrentIndex(win.export_2d_plane_combo.findData(bottom_id))
        qapp.processEvents()
        assert win.export_2d.role == "bottom"
        pm2b = win.export_2d.grab()
        assert not pm2b.isNull()
    finally:
        win.close()
        win.deleteLater()


def test_progress_status_and_guidance_each_have_one_location(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    bottom = tmp_path / "bottom.jpg"
    Image.open(top).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom, quality=92)
    side = tmp_path / "side.png"
    _side_image(side)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(bottom), str(side)])
        qapp.processEvents()
        assert win.start_analysis(run_llm=False)
        qapp.processEvents()
        # Progress appears once (Analyze panel); no duplicated top-right header
        # or bottom status text while busy.
        assert not hasattr(win, "header_status")
        assert win.analysis_progress_label.text()
        assert win.status_label.text() == ""
        _wait_until_busy_done(qapp, win)
        assert win.status_label.text()
        assert win._guidance_text_cache
        # Review & export: guidance lives in the panel checklist, bottom bar cleared.
        win.go_step(4)
        qapp.processEvents()
        checks = win.export_checks.text()
        assert "Connectors" in checks
        # The same guidance messages are not shown twice at the bottom.
        assert win.status_label.text() == ""
        win.export_to(tmp_path / "export")
        qapp.processEvents()
        assert win.export_status.text()
        assert win.status_label.text() == ""
    finally:
        win.close()
        win.deleteLater()


def test_parts_view_shows_full_padded_photo_without_cutout_clipping(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.project.width_mm, win.project.depth_mm, win.project.height_mm = 100.0, 65.0, 20.0
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top)])
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        top_v = win.project.top_view()
        assert top_v.get("padded_plane_image") and Path(top_v["padded_plane_image"]).is_file()
        assert len(top_v.get("padded_origin_mm") or []) == 2 and top_v["padded_origin_mm"][0] < 0
        assert win.edit_uncut_check.isChecked()
        assert win.edit_canvas.show_uncut_reference is True
        assert win.edit_canvas.view_pad_mm >= 12.0
        rect = win.edit_canvas.image_rect_mm
        assert rect is not None and rect[0] < 0 and rect[1] < 0 and rect[2] > win.project.width_mm and rect[3] > win.project.depth_mm
        qapp.processEvents()
        img_on = win.edit_canvas.grab().toImage()
        assert not img_on.isNull()
        # Toggle to clipped outline view and confirm the canvas rendering changes.
        win.edit_uncut_check.setChecked(False)
        qapp.processEvents()
        assert win.edit_canvas.show_uncut_reference is False
        img_off = win.edit_canvas.grab().toImage()
        assert bytes(img_on.constBits()) != bytes(img_off.constBits())
        # Holes scope keeps the full padded photo visible as well so holes and
        # landmarks are not cropped by the outline cut.
        win.set_edit_scope("holes")
        qapp.processEvents()
        assert win.edit_canvas.show_uncut_reference is False
        assert win.edit_canvas.view_pad_mm >= 12.0
        hole_rect = win.edit_canvas.image_rect_mm
        assert hole_rect is not None and hole_rect[0] < 0 and hole_rect[1] < 0
        # The parts-only full-photo option hides in Holes so no dead control appears.
        assert not win.edit_uncut_check.isVisible()
        assert not win.edit_uncut_check.isEnabled()
        assert win.edit_uncut_check.isChecked()
        assert "full photo" in win.edit_uncut_check.toolTip().lower()
        assert "drag holes" in win.edit_hint.text().lower()
        # Returning to Parts restores the user's full-photo preference.
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.edit_uncut_check.isVisible() and win.edit_uncut_check.isEnabled()
        assert not win.edit_uncut_check.isChecked()
        assert win.edit_canvas.show_uncut_reference is False
    finally:
        win.close()
        win.deleteLater()


def test_llm_hints_manifest_skips_side_views_unless_opted_in_and_outline_tabs_multi_role(qapp, tmp_path: Path, monkeypatch) -> None:
    import suwmairka.qtapp.project_window as pw

    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    bottom = tmp_path / "bottom.jpg"
    Image.open(top).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom, quality=92)
    sides = []
    for i in range(3):
        p = tmp_path / f"front{i}.png"
        _side_image(p)
        sides.append(p)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(bottom)] + [str(p) for p in sides])
        # Label top/bottom and assign all three side photos to the same Front plane.
        for v in win.project.views:
            if v["name"] == "top.jpg":
                win.project.set_photo_role(v["id"], "top")
            elif v["name"] == "bottom.jpg":
                win.project.set_photo_role(v["id"], "bottom")
            else:
                win.project.set_photo_role(v["id"], "front")
        keys = [k for k, _v in win._outline_views()]
        assert "top" in keys and "bottom" in keys
        assert sum(1 for k in keys if k.startswith("front")) == 3
        assert len(win._role_views()) == 5
        assert win.llm_include_side_check.isChecked() is False
        tip = win.run_llm_btn.toolTip().lower()
        assert "top/bottom" in tip or "available" in tip

        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        captured: list[list[str]] = []
        manifests: list[dict] = []
        win._local_llm_available = lambda: True  # type: ignore[method-assign]
        win._llm_script = tmp_path / "dummy.py"
        win._llm_py = tmp_path / "dummy-python"
        win._llm_root = tmp_path

        def fake_run(cmd, **_kw):
            manifest_path = Path(cmd[cmd.index("--manifest") + 1])
            out_path = Path(cmd[cmd.index("--out") + 1])
            manifest = json.loads(manifest_path.read_text())
            manifests.append(manifest)
            captured.append(sorted(manifest["views"].keys()))
            out_path.write_text(json.dumps({"views": {}}))
            class R:
                returncode = 0
                stdout = ""
                stderr = ""
            return R()

        monkeypatch.setattr(pw.subprocess, "run", fake_run)
        win.run_local_llm(apply=False, refresh=False)
        assert len(captured) == 1
        plan_names = sorted(v["name"] for v in win.project.views if v["role"] in ("top", "bottom"))
        assert captured[0] == plan_names
        assert all("front" not in n for n in captured[0])
        roles_by_name = {v["name"]: v["role"] for v in win.project.views}
        assert {name: e["project_role"] for name, e in manifests[0]["views"].items()} == {
            name: roles_by_name[name] for name in plan_names
        }
        assert set(manifests[0]["views"][plan_names[0]].keys()) >= {"path", "project_role"}
        win.run_local_llm(apply=False, refresh=False, include_side=True)
        assert len(captured) == 2
        assert len(captured[1]) == len(win.project.views)
        assert {e["project_role"] for e in manifests[1]["views"].values()} >= {"top", "bottom", "front"}

        # apply=True must run both the view-hints script and the parts script.
        def fake_run_apply(cmd, **_kw):
            out_path = Path(cmd[cmd.index("--out") + 1])
            manifest_path = Path(cmd[cmd.index("--manifest") + 1])
            if "parts" in manifest_path.name:
                out_path.write_text(json.dumps({"schema": "suwmairka.part_hints.v1", "views": {}}))
            else:
                out_path.write_text(json.dumps({"views": {}}))
            captured.append(sorted(json.loads(manifest_path.read_text())["views"].keys()))
            class R:
                returncode = 0
                stdout = ""
                stderr = ""
            return R()

        (tmp_path / "detect_planes_llm.py").write_text("")
        monkeypatch.setattr(pw.subprocess, "run", fake_run_apply)
        applied = win.run_local_llm(apply=True, refresh=False)
        assert isinstance(applied, dict)
        assert len(captured) == 4  # view hints + parts for the apply=True run
    finally:
        win.close()
        win.deleteLater()


def test_analysis_worker_llm_path_runs_and_degrades_gracefully(qapp, tmp_path: Path, monkeypatch) -> None:
    import io

    import suwmairka.qtapp.analysis_worker as aw

    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top)])
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        win._local_llm_available = lambda: True  # type: ignore[method-assign]
        script = tmp_path / "dummy_views.py"
        script.write_text("")
        (tmp_path / "detect_planes_llm.py").write_text("")
        win._llm_script = script
        win._llm_py = tmp_path / "dummy-python"
        win._llm_root = tmp_path

        calls: list[list[str]] = []
        view_manifests: list[dict] = []

        class FakePopen:
            def __init__(self, cmd, **_kw):
                calls.append(list(cmd))
                out = Path(cmd[cmd.index("--out") + 1])
                if "parts" in out.name:
                    out.write_text(json.dumps({"schema": "suwmairka.part_hints.v1", "views": {}}))
                else:
                    if out.name == "llm_view_hints.json":
                        manifest_path = Path(cmd[cmd.index("--manifest") + 1])
                        view_manifests.append(json.loads(manifest_path.read_text()))
                    out.write_text(json.dumps({"views": {}}))
                self.stdout = io.StringIO("")
                self.returncode = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                return self.returncode

            def terminate(self):
                pass

            def kill(self):
                pass

        monkeypatch.setattr(aw.subprocess, "Popen", FakePopen)
        assert win.start_analysis(run_llm=True, llm_only=True)
        _wait_until_busy_done(qapp, win)
        assert len(calls) == 2  # view hints + parts
        assert "complete" in win.status_label.text().lower()
        assert "failed" not in win.status_label.text().lower()
        assert view_manifests and view_manifests[0]["views"]
        roles_by_name = {v["name"]: v["role"] for v in win.project.views}
        assert all(
            entry.get("project_role") == roles_by_name[name]
            for name, entry in view_manifests[0]["views"].items()
        )

        # When the view-hints script fails, analysis still completes with a
        # persistent warning instead of a hard failure.
        class FailingPopen(FakePopen):
            def __init__(self, cmd, **_kw):
                super().__init__(cmd, **_kw)
                out = Path(cmd[cmd.index("--out") + 1])
                if out.name == "llm_view_hints.json":
                    self.returncode = 1
                    out.unlink(missing_ok=True)
                    self.stdout = io.StringIO("Local AI hints failed: boom\n")

        monkeypatch.setattr(aw.subprocess, "Popen", FailingPopen)
        assert win.start_analysis(run_llm=True, llm_only=True)
        _wait_until_busy_done(qapp, win)
        status = win.status_label.text()
        assert "complete" in status.lower()
        assert "warning" in status.lower()
        assert "ai view hints skipped" in status.lower()
        assert not status.lower().startswith("analysis failed")
    finally:
        win.close()
        win.deleteLater()


def test_outline_bottom_photo_tab_loads_and_edits_shared_mirrored_outline(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    bottom = tmp_path / "bottom.jpg"
    Image.open(top).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom, quality=92)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.project.width_mm, win.project.depth_mm, win.project.height_mm = 100.0, 65.0, 20.0
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(bottom)])
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        win.go_step(2)
        qapp.processEvents()
        keys = [k for k, _v in win._outline_views()]
        assert "top" in keys and "bottom" in keys
        bottom_v = next(v for v in win.project.views if v["role"] == "bottom")
        win.select_outline_view(bottom_v["id"])
        qapp.processEvents()
        assert win._outline_adapter is not None
        assert win._outline_adapter.view["role"] == "bottom"
        assert "BOTTOM" in win.outline_title.text()
        assert "shared" in win.top_bottom_note.text().lower()
        # Edit a vertex in the bottom view's local frame; the top outline must mirror it.
        st = win._outline_adapter
        st.selected_shape_vertex = 0
        win._refresh_outline_point_fields()
        ox, oy = st.shape_draft[0]
        lw, lh = st.board_dims()
        nx = round(ox + 0.2 if ox < lw / 2 else ox - 0.2, 3)
        ny = round(oy + 0.2 if oy < lh / 2 else oy - 0.2, 3)
        _set(win.pt_x, nx)
        _set(win.pt_y, ny)
        win._on_outline_point_edited()
        qapp.processEvents()
        bottom_after = bottom_v["outline_mm"]
        top_after = win.project.top_view()["outline_mm"]
        assert any(abs(float(x) - nx) < 0.02 and abs(float(y) - ny) < 0.02 for x, y in bottom_after)
        assert any(abs(float(x) - (100.0 - nx)) < 0.02 and abs(float(y) - ny) < 0.02 for x, y in top_after)
        # Outline points can move outside the initially analysed PCB edge into the padded margin.
        bounds = st.outline_edit_bounds()
        assert bounds[0] < 0 and bounds[1] < 0 and bounds[2] > 100 and bounds[3] > 65
        st.selected_shape_vertex = 0
        win._refresh_outline_point_fields()
        _set(win.pt_x, "-3.0")
        _set(win.pt_y, "-2.0")
        win._on_outline_point_edited()
        qapp.processEvents()
        assert any(abs(float(x) + 3.0) < 0.02 and abs(float(y) + 2.0) < 0.02 for x, y in bottom_v["outline_mm"])
        assert any(abs(float(x) - 103.0) < 0.02 and abs(float(y) + 2.0) < 0.02 for x, y in win.project.top_view()["outline_mm"])
        # Outline extents and selected-point edge dimensions are shown in the panel.
        assert "Outline extents:" in win.outline_measure_label.text()
        assert "V1→V2" in win.outline_selected_edges.text() and "mm" in win.outline_selected_edges.text()
    finally:
        win.close()
        win.deleteLater()


def test_parts_list_join_split_and_place_on_views(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    make_case(CASES["standard_100x65"], tmp_path / "synth", write_annotated=False)
    top = tmp_path / "top.jpg"
    Image.open(tmp_path / "synth" / "photo.jpg").convert("RGB").save(top, quality=92)
    bottom = tmp_path / "bottom.jpg"
    Image.open(top).transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(bottom, quality=92)
    side = tmp_path / "side.png"
    _side_image(side)
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    win.project.width_mm, win.project.depth_mm, win.project.height_mm = 100.0, 65.0, 20.0
    win.show()
    qapp.processEvents()
    try:
        win.import_photos([str(top), str(bottom), str(side)])
        win.analyze_photos(run_llm=False)
        qapp.processEvents()
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.parts_list.count() == len(
            win.project.joint_parts(include_disabled=True, include_side_only=True, include_side_members=True)
        ) >= 2
        assert win.parts_join_btn is not None and "bottom" in win.parts_view_btns
        # Select two detected components and join them manually.
        win.parts_list.clearSelection()
        win.parts_list.item(0).setSelected(True)
        win.parts_list.item(1).setSelected(True)
        qapp.processEvents()
        before = win.parts_list.count()
        win.join_selected_parts()
        qapp.processEvents()
        assert win.project.manual_joins
        assert win.parts_list.count() == before - 1
        # Split the manually joined component back into its members.
        joined_row = next(
            win.parts_list.item(i) for i in range(win.parts_list.count())
            if (win.parts_list.item(i).data(Qt.ItemDataRole.UserRole) or {}).get("manual_joined")
        )
        win.parts_list.clearSelection()
        joined_row.setSelected(True)
        qapp.processEvents()
        win.split_selected_part()
        qapp.processEvents()
        assert win.project.manual_splits
        assert win.parts_list.count() > before - 1

        # Place the top/bottom part on Bottom via the view chip.
        bottom_v = next(v for v in win.project.views if v["role"] == "bottom")
        win._edit_view_id = bottom_v["id"]
        win._refresh_parts_page()
        qapp.processEvents()

        def select_top_row() -> None:
            win.parts_list.clearSelection()
            for i in range(win.parts_list.count()):
                item = win.parts_list.item(i)
                data = item.data(Qt.ItemDataRole.UserRole) or {}
                if any(str(k).startswith("V1:") for k in data.get("member_keys") or []):
                    item.setSelected(True)
                    return
            raise AssertionError("top part row not found")

        select_top_row()
        qapp.processEvents()
        if not win.parts_view_btns["bottom"].isChecked():
            win.parts_view_btns["bottom"].click()
            qapp.processEvents()
        assigned = [f for f in bottom_v["features"] if str(f.get("source")) == "assigned"]
        assert assigned and str(assigned[0].get("assigned_from", "")).startswith("V1:")
        row = win._selected_part_rows()[0]
        assert "Bottom" in row["views_text"]

        # Place the same part on a side view; the chip creates its wall cutout.
        side_v = next(v for v in win.project.views if v["role"] in ("front", "right", "back", "left"))
        select_top_row()
        qapp.processEvents()
        side_role = side_v["role"]
        if win.parts_view_btns[side_role].isChecked():
            win.parts_view_btns[side_role].click()
            qapp.processEvents()
            select_top_row()
            qapp.processEvents()
        win.parts_view_btns[side_role].click()
        qapp.processEvents()
        linked_side = [
            f for f in side_v["features"]
            if str(f.get("source")) == "assigned"
            and (str(f.get("assigned_from", "")).startswith("V1:") or side_role in str(f.get("wall", "")))
        ]
        assert linked_side and any(f.get("wall") == side_role for f in linked_side)
        assert win.status_label.text()
    finally:
        win.close()
        win.deleteLater()


def test_parts_list_disable_enable_and_remove_redundant_components(qapp, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUWMAIRKA_DISABLE_AUTO_LLM", "1")
    from suwmairka.plane_project import PlaneProject

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj: PlaneProject = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    front = proj.add_photo(blank, role="front")
    top.update({
        "processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}},
    })
    bottom.update({"processed": True, "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]], "plan_alignment": "flipx"})
    front.update({"processed": True, "outline_mm": [[0, 0], [55, 0], [55, 12], [0, 12]], "features": []})
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
        {"id": "C2", "kind": "component", "label": "Redundant blob", "x_mm": 30.0, "y_mm": 8.0, "w_mm": 4.0, "h_mm": 4.0, "height_mm": 1.5, "source": "cv"},
    ])
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "B1", "kind": "connector", "label": "USB-C / micro-USB", "x_mm": 33.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
    ])
    proj.project_cutouts()
    proj.save()
    win.show()
    qapp.processEvents()
    try:
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.parts_list.count() == 2
        assert not win.parts_toggle_btn.isEnabled()
        assert win.parts_toggle_btn.text() == "Disable"

        def select_label(fragment: str) -> None:
            win.parts_list.clearSelection()
            for i in range(win.parts_list.count()):
                item = win.parts_list.item(i)
                data = item.data(Qt.ItemDataRole.UserRole) or {}
                if fragment in str(data.get("label", "")):
                    item.setSelected(True)
                    return
            raise AssertionError(f"row not found: {fragment}")

        # Disable the redundant component: row stays listed but inactive in geometry/exports.
        select_label("Redundant blob")
        qapp.processEvents()
        assert win.parts_toggle_btn.isEnabled() and win.parts_remove_btn.isEnabled()
        win.parts_toggle_btn.click()
        qapp.processEvents()
        assert win.parts_toggle_btn.text() == "Enable"
        assert win.parts_list.count() == 2
        assert any("Hidden" in win.parts_list.item(i).text() for i in range(win.parts_list.count()))
        assert [p["label"] for p in proj.joint_parts()] == ["USB-C / micro-USB"]
        select_label("Redundant blob")
        qapp.processEvents()
        assert win.parts_toggle_btn.text() == "Enable"
        # Re-enable it.
        win.parts_toggle_btn.click()
        qapp.processEvents()
        assert win.parts_toggle_btn.text() == "Disable"
        assert len(proj.joint_parts()) == 2

        # Disable the stale top/bottom USB-C once to prove linked state, then remove the redundant blob.
        select_label("Redundant blob")
        qapp.processEvents()
        win.parts_remove_btn.click()
        qapp.processEvents()
        assert win.parts_list.count() == 1
        assert not any(f["id"] == "C2" for f in top["features"])
        assert [p["label"] for p in proj.joint_parts()] == ["USB-C / micro-USB"]
        # Remove the remaining paired top+bottom component: both plan members disappear.
        item = win.parts_list.item(0)
        win.parts_list.clearSelection()
        item.setSelected(True)
        qapp.processEvents()
        win.parts_remove_btn.click()
        qapp.processEvents()
        assert win.parts_list.count() == 0
        assert not top["features"] and not bottom["features"]
        assert proj.joint_parts() == []
        assert win.status_label.text()
    finally:
        win.close()
        win.deleteLater()


def test_analyze_guidelines_align_view_and_can_be_cleared(qapp, tmp_path: Path) -> None:
    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    pat = Image.new("RGB", (440, 144), (40, 120, 80))
    ImageDraw.Draw(pat).rectangle([30, 20, 240, 90], fill=(200, 100, 50))
    pat.save(blank)
    top = proj.add_photo(blank, role="top")
    rect = [[2.0, 0.0], [52.0, 0.0], [52.0, 18.0], [2.0, 18.0]]
    top.update({
        "processed": True,
        "status": "ok",
        "method": "calibrated_plan",
        "outline_mm": rect,
        "plane_image": str(blank),
        "llm_input": str(blank),
        "image_px": [440, 144],
        "outline_source": "auto",
        "shared_outline": False,
        "metrics": {},
        "llm_origin_mm": [-20.0, -20.0],
        "llm_size_mm": [95.0, 58.0],
        "board": {
            "corners_px": [[0.0, 0.0], [440.0, 0.0], [440.0, 144.0], [0.0, 144.0]],
            "outline_kind": "polygon",
            "outline_mm": rect,
            "width_mm": 55.0,
            "height_mm": 18.0,
            "rectified_px_per_mm": [8.0, 8.0],
            "holes": [],
            "hole_candidates": [],
            "edge_support": [],
        },
        "features": [],
    })
    view_id = top["id"]
    proj.save()
    win._reload_project_from_disk()
    win.show()
    qapp.processEvents()
    try:
        win.go_step(1)
        qapp.processEvents()
        assert win._guide_rows["X"]["tag"].isVisible() and win._guide_rows["Y"]["tag"].isVisible()
        assert not win._guide_rows["Z"]["tag"].isVisible()
        assert not win._guide_rows["Z"]["box"].isVisible()
        assert win._guide_rows["X"]["length"].placeholderText() == "auto 55"
        # Analyze preview supports zoom + fit and keeps the zoom control in sync.
        assert win.analyze_zoom.label.text() == "1.0×"
        win.analyze_preview.zoom_in()
        qapp.processEvents()
        assert win.analyze_preview.view.zoom > 1.0
        assert win.analyze_zoom.label.text() != "1.0×"
        win.analyze_zoom.fit_btn.click()
        qapp.processEvents()
        assert win.analyze_preview.view.zoom == 1.0
        assert not win._guide_rows["X"]["length"].isEnabled() and not win._guide_rows["X"]["clear"].isEnabled()
        win._on_guide_committed("X", [2.0, 9.0], [52.0, 9.0])
        qapp.processEvents()
        top = win.project.view(view_id)
        assert top["outline_measurements"]["width_mm"] == pytest.approx(55.0)
        assert win._guide_rows["X"]["btn"].text() == "Redraw"
        assert win._guide_rows["X"]["length"].isEnabled()
        # Enter a precise caliper length for the guide.
        win._guide_rows["X"]["length"].setText("22")
        win._on_guide_length_changed("X")
        qapp.processEvents()
        top = win.project.view(view_id)
        assert top["guides"]["X"]["length_mm"] == pytest.approx(22.0)
        assert top["guides"]["X"]["p2"][0] - top["guides"]["X"]["p1"][0] == pytest.approx(22.0)
        # Clear restores the raw geometry.
        win._on_guide_clear("X")
        qapp.processEvents()
        top = win.project.view(view_id)
        assert top["guides"] == {} and "guide_transform" not in top
        assert top["outline_measurements"]["width_mm"] == pytest.approx(50.0)
        # Guide edits are undoable and restore the warped image files too.
        img_before = Path(blank).read_bytes()
        win._on_guide_committed("X", [2.0, 9.0], [52.0, 9.0])
        qapp.processEvents()
        img_after = Path(blank).read_bytes()
        assert img_after != img_before and win.undo_btn.isEnabled()
        win.undo()
        qapp.processEvents()
        assert win.project.view(view_id).get("guides") in ({}, None)
        assert Path(blank).read_bytes() == img_before
        win.redo()
        qapp.processEvents()
        assert win.project.view(view_id)["guides"]["X"]["length_mm"] is None
        assert Path(blank).read_bytes() == img_after
        win.undo()
        qapp.processEvents()
        assert win.project.view(view_id).get("guides") in ({}, None)
        # Drawing mode toggles pending state and cancels on Escape via canvas.
        win._on_guide_draw("X")
        qapp.processEvents()
        assert win._guide_pending_axis == "X" and win._guide_rows["X"]["btn"].text() == "Cancel"
        assert "Cancel" in win._guide_rows["X"]["btn"].toolTip()
        QApplication.sendEvent(
            win.analyze_preview,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        qapp.processEvents()
        assert win._guide_pending_axis is None
        assert win._guide_rows["X"]["btn"].text() == "Draw"
    finally:
        win.close()
        win.deleteLater()


def test_undo_redo_component_removal_preserves_zoom_and_holes_edit_bottom(qapp, tmp_path: Path) -> None:
    from suwmairka.plane_project import PlaneProject

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj: PlaneProject = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (230, 230, 225)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    for v in (top, bottom):
        v.update({
            "processed": True,
            "method": "calibrated_plan",
            "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
            "plane_image": str(blank),
            "image_px": [440, 144],
            "shared_outline": True,
            "outline_source": "manual_edit",
            "metrics": {},
            "board": {
                "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
                "corners_px": [[0.0, 0.0], [440.0, 0.0], [440.0, 144.0], [0.0, 144.0]],
                "width_mm": 55.0, "height_mm": 18.0, "holes": [],
                "rectified_px_per_mm": [8.0, 8.0],
            },
            "features": [],
            "plan_alignment": "flipx",
        })
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
    ])
    bottom["features"] = proj._retag_features(bottom, [
        {"id": "B1", "kind": "connector", "label": "USB-C", "x_mm": 33.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.2, "source": "cv"},
    ])
    proj.manual_joins = [["V1:C1", "V2:B1"]]
    proj.update_plan_holes([{"id": "H1", "x_mm": 20.0, "y_mm": 9.0, "diameter_mm": 4.0, "source": "manual"}])
    proj.save()
    win.show()
    qapp.processEvents()
    try:
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.parts_list.count() == 1
        win.edit_canvas.zoom_at(QPointF(200.0, 140.0), 3.0)
        qapp.processEvents()
        zoom = win.edit_canvas.view.zoom
        assert zoom == pytest.approx(3.0)
        win.parts_list.clearSelection()
        win.parts_list.item(0).setSelected(True)
        qapp.processEvents()
        # Backspace on the canvas removes the selected component without resetting zoom.
        QApplication.sendEvent(win.edit_canvas, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier))
        qapp.processEvents()
        assert win.parts_list.count() == 0
        assert win.edit_canvas.view.zoom == pytest.approx(zoom)
        assert win.undo_btn.isEnabled() and not win.redo_btn.isEnabled()
        assert "Remove component" in win.undo_btn.toolTip()
        assert any(hint in win.undo_btn.toolTip() for hint in ("⌘Z", "Ctrl+Z"))
        win.undo()
        qapp.processEvents()
        assert win.parts_list.count() == 1
        assert win.edit_canvas.view.zoom == pytest.approx(zoom)
        assert win.redo_btn.isEnabled()
        assert "Remove component" in win.redo_btn.toolTip()
        assert any(hint in win.redo_btn.toolTip() for hint in ("⌘⇧Z", "⇧⌘Z", "Ctrl+Shift+Z"))
        assert any(str(k) == "V1:C1" for k in (win.parts_list.item(0).data(Qt.ItemDataRole.UserRole) or {}).get("member_keys") or [])
        win.redo()
        qapp.processEvents()
        assert win.parts_list.count() == 0
        win.undo()
        qapp.processEvents()
        assert win.parts_list.count() == 1

        # Holes can be edited on both top and bottom; bottom edits mirror to top.
        win.set_edit_scope("holes")
        qapp.processEvents()
        assert win.edit_view_combo.isEnabled() and win.edit_view_combo.count() == 2
        assert "mirror" in win.edit_hint.text().lower()
        # Add-hole mode label resets when cancelled with Escape.
        win.edit_add_btn.click()
        qapp.processEvents()
        assert win.edit_add_btn.text() != "+ Add hole"
        win._edit_escape()
        qapp.processEvents()
        assert win.edit_add_btn.text() == "+ Add hole"
        bottom_idx = win.edit_view_combo.findData("V2")
        assert bottom_idx >= 0
        win.edit_view_combo.setCurrentIndex(bottom_idx)
        qapp.processEvents()
        assert win._edit_adapter is not None and win._edit_adapter.view["id"] == "V2"
        bh = win._edit_adapter.hole_draft[0]
        assert bh.x_mm == pytest.approx(55.0 - 20.0)
        win._edit_adapter.selected_hole_id = bh.id
        win._refresh_edit_inspector()
        qapp.processEvents()
        _set(win.h_x, "34.0")
        qapp.processEvents()
        top_hole = (win.project.top_view().get("board") or {}).get("holes")[0]
        bottom_hole = next(v for v in win.project.views if v["role"] == "bottom")["board"]["holes"][0]
        assert top_hole["x_mm"] == pytest.approx(21.0)
        assert bottom_hole["x_mm"] == pytest.approx(34.0)
        win.undo()
        qapp.processEvents()
        assert (win.project.top_view().get("board") or {}).get("holes")[0]["x_mm"] == pytest.approx(20.0)
        assert next(v for v in win.project.views if v["role"] == "bottom")["board"]["holes"][0]["x_mm"] == pytest.approx(35.0)
    finally:
        win.close()
        win.deleteLater()


def test_parts_canvas_selection_syncs_list_and_joins_side_cutouts(qapp, tmp_path: Path) -> None:
    from suwmairka.plane_project import PlaneProject

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj: PlaneProject = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    front = proj.add_photo(blank, role="front")
    top.update({
        "processed": True, "method": "calibrated_plan", "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "plane_image": str(blank), "image_px": [440, 144],
        "board": {"outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]], "holes": []}, "features": [],
    })
    front.update({
        "processed": True, "method": "paper_foreground", "outline_mm": [[0, 0], [55, 0], [55, 12], [0, 12]],
        "plane_image": str(blank), "image_px": [440, 144], "features": [],
    })
    top["features"] = proj._retag_features(top, [
        {"id": "F100", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "cv"},
    ])
    front["features"] = proj._retag_features(front, [
        {"id": "F3618", "kind": "connector", "label": "USB-C cutout", "x_mm": 10.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
        {"id": "F3737", "kind": "connector", "label": "USB-C cutout", "x_mm": 30.0, "y_mm": 7.0, "w_mm": 8.0, "h_mm": 4.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
    ])
    proj.save()
    win._reload_project_from_disk()
    win.show()
    qapp.processEvents()
    try:
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.parts_list.count() == 3  # plan + two side cutouts (non-overlapping)
        front_idx = win.edit_view_combo.findData(front["id"])
        assert front_idx >= 0
        win.edit_view_combo.setCurrentIndex(front_idx)
        qapp.processEvents()
        assert win._edit_adapter is not None and win._edit_adapter.view["id"] == front["id"]

        # Selecting a component on the photo selects its row in the right list.
        win._edit_adapter.selected_plane_id = "F3618"
        win._on_edit_canvas_changed("selection")
        qapp.processEvents()
        selected_rows = win._selected_part_rows()
        assert len(selected_rows) == 1
        assert f"{front['id']}:F3618" in selected_rows[0]["member_keys"]
        # Selecting a different box on the photo follows.
        win._edit_adapter.selected_plane_id = "F3737"
        win._on_edit_canvas_changed("selection")
        qapp.processEvents()
        assert any(f"{front['id']}:F3737" in r["member_keys"] for r in win._selected_part_rows())

        # Select the plan row and both side cutout rows, then Join into one part.
        win.parts_list.clearSelection()
        for i in range(win.parts_list.count()):
            win.parts_list.item(i).setSelected(True)
        qapp.processEvents()
        assert win.parts_join_btn.isEnabled()
        win.parts_join_btn.click()
        qapp.processEvents()
        assert win.parts_list.count() == 1
        row = win._selected_part_rows()[0] if win._selected_part_rows() else (win.parts_list.item(0).data(Qt.ItemDataRole.UserRole) or {})
        assert set(row["member_keys"]) == {f"{top['id']}:F100", f"{front['id']}:F3618", f"{front['id']}:F3737"}
        row_text = win.parts_list.item(0).text()
        assert "USB-C" in row_text and "Top, Front" in row_text
        assert row["roles_tag"] == "TOP+FRONT" and "F100" in row["ids_text"] and "F3618" in row["ids_text"]
        # Selecting a cutout on the photo now highlights the single merged row.
        win.parts_list.clearSelection()
        win._edit_adapter.selected_plane_id = "F3618"
        win._on_edit_canvas_changed("selection")
        qapp.processEvents()
        assert win.parts_list.item(0).isSelected()
        # List selection maps back to the canvas feature in the current front view.
        win.parts_list.clearSelection()
        win._edit_adapter.selected_plane_id = None
        win.parts_list.item(0).setSelected(True)
        qapp.processEvents()
        assert win._edit_adapter.selected_plane_id == "F3618"
        # Escape clears canvas + list selection together.
        win._edit_escape()
        qapp.processEvents()
        assert win._edit_adapter.selected_plane_id is None
        assert not win._selected_part_rows()
        # Re-select and check split leaves no confusing multi-selection.
        win.parts_list.item(0).setSelected(True)
        qapp.processEvents()
        # Undo/redo the join without losing zoom.
        win.edit_canvas.zoom_at(QPointF(200.0, 140.0), 2.5)
        qapp.processEvents()
        zoom = win.edit_canvas.view.zoom
        win.undo()
        qapp.processEvents()
        assert win.parts_list.count() == 3
        assert win.edit_canvas.view.zoom == pytest.approx(zoom)
        win.redo()
        qapp.processEvents()
        assert win.parts_list.count() == 1
        win.parts_list.item(0).setSelected(True)
        qapp.processEvents()
        win.parts_split_btn.click()
        qapp.processEvents()
        assert win.parts_list.count() == 3
        assert not win._selected_part_rows()
    finally:
        win.close()
        win.deleteLater()


def test_parts_list_ux_states_hints_and_double_click_switch(qapp, tmp_path: Path) -> None:
    from suwmairka.plane_project import PlaneProject

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj: PlaneProject = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    front = proj.add_photo(blank, role="front")
    top.update({
        "processed": True, "method": "calibrated_plan", "outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]],
        "plane_image": str(blank), "image_px": [440, 144],
        "board": {"outline_mm": [[0, 0], [55, 0], [55, 18], [0, 18]], "holes": []}, "features": [],
    })
    front.update({
        "processed": True, "method": "paper_foreground", "outline_mm": [[0, 0], [55, 0], [55, 12], [0, 12]],
        "plane_image": str(blank), "image_px": [440, 144], "features": [],
    })
    top["features"] = proj._retag_features(top, [
        {"id": "F100", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "cv"},
    ])
    front["features"] = proj._retag_features(front, [
        {"id": "F3618", "kind": "connector", "label": "USB-C cutout", "x_mm": 10.0, "y_mm": 7.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
        {"id": "F3737", "kind": "connector", "label": "USB-C cutout", "x_mm": 30.0, "y_mm": 7.0, "w_mm": 8.0, "h_mm": 4.0, "height_mm": 3.0, "source": "assigned", "confirmed": True, "wall": "front"},
    ])
    proj.save()
    win._reload_project_from_disk()
    win.show()
    qapp.processEvents()
    try:
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.parts_list.count() == 3
        assert win.parts_list.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        assert win.parts_list_summary.text() == "3 parts"
        assert "Ctrl" in win.parts_list_hint.text() and "Join" in win.parts_list_hint.text()
        # Empty selection: field grid is collapsed into a concise hint.
        win.parts_list.clearSelection()
        qapp.processEvents()
        assert win.part_empty_box.isVisible() and not win.part_fields.isVisible()
        assert "No part selected" in win.part_empty_title.text()

        def select_row(member_key: str) -> None:
            win.parts_list.clearSelection()
            for i in range(win.parts_list.count()):
                item = win.parts_list.item(i)
                keys = (item.data(Qt.ItemDataRole.UserRole) or {}).get("member_keys") or []
                if member_key in keys:
                    item.setSelected(True)
                    return
            raise AssertionError(f"row missing member {member_key}")

        # A row only present in FRONT explains why the TOP canvas has no box to highlight.
        select_row(f"{front['id']}:F3618")
        qapp.processEvents()
        row = win._selected_part_rows()[0]
        assert row["in_current_view"] is False
        assert row["roles_tag"] == "FRONT" and "F3618" in row["ids_text"]
        assert "double-click" in win.parts_list.item(1).toolTip().lower()
        assert win.parts_list_summary.text() == "3 parts · 1 selected"
        assert win.parts_view_btns["front"].isChecked() and win.parts_view_btns["front"].isEnabled()
        assert "view" in win.parts_views_hint.text().lower()
        assert "FRONT" in win.part_empty_title.text()
        assert "Double-click" in win.part_empty_hint.text()
        assert win._edit_adapter.selected_plane_id is None

        # Double-click switches to the FRONT view and selects the matching cutout box.
        win.parts_list.itemDoubleClicked.emit(win.parts_list.item(1))
        qapp.processEvents()
        assert win._edit_adapter.view["id"] == front["id"]
        assert win._edit_adapter.selected_plane_id == "F3618"
        assert win.part_fields.isVisible() and not win.part_empty_box.isVisible()

        # Multi-select exposes Join, updates the summary and shows a multi-select hint.
        win.parts_list.clearSelection()
        for i in range(win.parts_list.count()):
            win.parts_list.item(i).setSelected(True)
        qapp.processEvents()
        assert win.parts_list_summary.text() == "3 parts · 3 selected"
        assert win.parts_join_btn.isEnabled() and not win.parts_split_btn.isEnabled()
        assert "Merge" in win.parts_join_btn.toolTip()
        assert "3 parts selected" in win.part_empty_title.text()
        win.parts_join_btn.click()
        qapp.processEvents()
        assert win.parts_list.count() == 1
        merged_item = win.parts_list.item(0)
        merged = merged_item.data(Qt.ItemDataRole.UserRole) or {}
        assert merged["roles_tag"] == "TOP+FRONT"
        assert merged["manual_joined"] is True
        assert merged["in_current_view"] is True
        assert "F100" in merged["ids_text"] and "F3618" in merged["ids_text"]
        assert "Joined manually" in merged_item.toolTip()
        assert win.parts_split_btn.isEnabled() and not win.parts_join_btn.isEnabled()
        assert win._edit_adapter.selected_plane_id == "F3618"

        # Disabling collapses the inspector with an explicit disabled state.
        win.parts_list.clearSelection()
        win.parts_list.item(0).setSelected(True)
        qapp.processEvents()
        win.parts_toggle_btn.click()
        qapp.processEvents()
        assert win.parts_toggle_btn.text() == "Enable"
        assert "Include" in win.parts_toggle_btn.toolTip()
        assert "Part disabled" in win.part_empty_title.text()
        assert not win.part_fields.isVisible()
        win.undo()
        qapp.processEvents()
        assert win.parts_toggle_btn.text() == "Disable"
    finally:
        win.close()
        win.deleteLater()


def test_parts_view_chips_place_bottom_and_right_and_draw_part_refreshes_list(qapp, tmp_path: Path) -> None:
    from suwmairka.plane_project import PlaneProject

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj: PlaneProject = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    front = proj.add_photo(blank, role="front")
    right = proj.add_photo(blank, role="right")
    for v, rect in (
        (top, [[0, 0], [55, 0], [55, 18], [0, 18]]),
        (bottom, [[0, 0], [55, 0], [55, 18], [0, 18]]),
        (front, [[0, 0], [55, 0], [55, 12], [0, 12]]),
        (right, [[0, 0], [18, 0], [18, 12], [0, 12]]),
    ):
        v.update({
            "processed": True, "outline_mm": rect, "plane_image": str(blank),
            "image_px": [440, 144], "board": {"outline_mm": rect, "holes": []}, "features": [],
        })
    top["plan_alignment"] = bottom["plan_alignment"] = "flipx"
    top["metrics"] = {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}}
    top["features"] = proj._retag_features(top, [
        {"id": "C1", "kind": "connector", "label": "USB-C", "x_mm": 10.0, "y_mm": 0.0, "w_mm": 12.0, "h_mm": 5.0, "height_mm": 3.0, "source": "cv"},
    ])
    proj.project_cutouts()
    proj.save()
    win._reload_project_from_disk()
    top = win.project.view(top["id"])
    bottom = win.project.view(bottom["id"])
    front = win.project.view(front["id"])
    right = win.project.view(right["id"])
    win.show()
    qapp.processEvents()
    try:
        win.go_step(3)
        win.set_edit_scope("parts")
        qapp.processEvents()
        assert win.parts_list.count() == 1
        win.parts_list.clearSelection()
        win.parts_list.item(0).setSelected(True)
        qapp.processEvents()
        # The connector auto-projected onto Front; Top and Front chips are checked.
        assert win.parts_view_btns["top"].isChecked() and win.parts_view_btns["front"].isChecked()
        assert not win.parts_view_btns["bottom"].isChecked() and not win.parts_view_btns["right"].isChecked()

        # Check Right: adds a placement and keeps the existing auto Front cutout.
        win.parts_view_btns["right"].click()
        qapp.processEvents()
        assert win._edit_adapter is not None and win._edit_adapter.view["id"] == right["id"]
        assert win._edit_adapter.selected_plane_id is not None
        assert win.parts_view_btns["right"].isChecked() and win.parts_view_btns["front"].isChecked()
        assert win._selected_part_rows()[0]["views_text"] == "Top, Front, Right"
        assert "Placed USB-C on Right" in win.status_label.text()
        assert len(front["features"]) == 1
        assert any(f.get("wall") == "right" and f.get("assigned_from") == f"{top['id']}:C1" for f in right["features"])

        # Check Bottom: adds a mirrored linked copy and lists all four views.
        win.parts_view_btns["bottom"].click()
        qapp.processEvents()
        assert win._edit_adapter.view["id"] == bottom["id"] and win._edit_adapter.selected_plane_id is not None
        assert win._selected_part_rows()[0]["views_text"] == "Top, Bottom, Front, Right"
        assert any(f.get("assigned_from") == f"{top['id']}:C1" for f in bottom["features"])

        # Uncheck Right: removes only the Right placement.
        win.parts_view_btns["right"].click()
        qapp.processEvents()
        assert not win.parts_view_btns["right"].isChecked() and win.parts_view_btns["front"].isChecked()
        assert not any("USB-C" in str(f.get("label")) for f in right["features"])
        assert "Removed USB-C from Right" in win.status_label.text()
        assert win._selected_part_rows()[0]["views_text"] == "Top, Bottom, Front"

        # Undo restores the right placement; redo removes it again.
        win.undo()
        qapp.processEvents()
        assert win.parts_view_btns["right"].isChecked()
        assert any("USB-C" in str(f.get("label")) for f in win.project.view(right["id"])["features"])
        win.redo()
        qapp.processEvents()
        assert not win.parts_view_btns["right"].isChecked()
        assert not any("USB-C" in str(f.get("label")) for f in win.project.view(right["id"])["features"])

        # Unchecking the last side view removes its cutout too.
        win.parts_view_btns["front"].click()
        qapp.processEvents()
        assert not win.parts_view_btns["front"].isChecked()
        assert not win.project.view(front["id"])["features"]
        assert win._selected_part_rows()[0]["views_text"] == "Top, Bottom"

        # + Add part adds a box that immediately appears and is selected in the list.
        win._edit_view_id = top["id"]
        win._refresh_parts_page()
        qapp.processEvents()
        before = win.parts_list.count()
        win.edit_add_btn.click()
        qapp.processEvents()
        assert win.parts_list.count() == before + 1
        assert win._selected_part_rows() and win._selected_part_rows()[0]["label"] == "Connector"
        assert win._edit_adapter.selected_plane_id is not None
    finally:
        win.close()
        win.deleteLater()


def test_holes_list_candidates_and_plan_hole_normalization(qapp, tmp_path: Path) -> None:
    from PySide6.QtTest import QTest
    from suwmairka.plane_project import PlaneProject

    win = ProjectWindow(tmp_path / "work", auto_llm=False)
    proj: PlaneProject = win.project
    proj.width_mm, proj.depth_mm, proj.height_mm = 55.0, 18.0, 12.0
    blank = tmp_path / "blank.png"
    Image.new("RGB", (440, 144), (200, 200, 195)).save(blank)
    top = proj.add_photo(blank, role="top")
    bottom = proj.add_photo(blank, role="bottom")
    rect = [[0, 0], [55, 0], [55, 18], [0, 18]]
    top.update({
        "processed": True, "outline_mm": rect, "plane_image": str(blank), "image_px": [440, 144],
        "plan_alignment": "flipx", "metrics": {"outline_fusion": {"fused": True, "alignment": "flipx", "partner": bottom["id"]}},
        "board": {
            "outline_mm": rect,
            "holes": [{"id": "H1", "x_mm": 20.0, "y_mm": 9.0, "diameter_mm": 4.0, "source": "detected"}],
            "hole_candidates": [
                {"id": "H1", "x_mm": 20.0, "y_mm": 9.0, "diameter_mm": 4.0, "source": "detected", "accepted": True},
                {"id": "H9", "x_mm": 30.0, "y_mm": 5.0, "diameter_mm": 2.5, "source": "detected", "accepted": False},
            ],
        },
        "features": [],
    })
    bottom.update({
        "processed": True, "outline_mm": rect, "plane_image": str(blank), "image_px": [440, 144],
        "plan_alignment": "flipx",
        # Same ID as top H1 but far away in the top frame after mirroring: must survive.
        "board": {"outline_mm": rect, "holes": [{"id": "H1", "x_mm": 10.0, "y_mm": 4.0, "diameter_mm": 2.0, "source": "detected"}]},
        "features": [],
    })
    proj.save()
    win._reload_project_from_disk()
    top = win.project.view(top["id"])
    bottom = win.project.view(bottom["id"])
    win.show()
    qapp.processEvents()
    try:
        win.go_step(3)
        win.set_edit_scope("holes")
        qapp.processEvents()
        # Both holes survive normalization with unique IDs, mirrored on both plan views.
        top_holes = top["board"]["holes"]
        bottom_holes = bottom["board"]["holes"]
        assert len(top_holes) == 2 and len(bottom_holes) == 2
        assert len({str(h["id"]) for h in top_holes}) == 2
        assert win.holes_list.count() == 2
        assert win.holes_list_summary.text() == "2 holes"
        assert "dashed ring" in win.holes_list_hint.text().lower()
        assert not win.edit_uncut_check.isVisible() and win.edit_delete_btn.isVisible()

        # Selecting a row in the holes list selects the hole on the canvas/inspector.
        win.holes_list.clearSelection()
        win.holes_list.item(0).setSelected(True)
        qapp.processEvents()
        selected = win._edit_adapter.selected_hole_id
        assert selected == top_holes[0]["id"]
        assert "mirror" in win.h_meta.text()

        # Rejected candidate is visible and clickable on the canvas; accepting adds it to the list.
        assert win._edit_adapter.show_all_detected is True
        assert any(str(c.get("id")) == "H9" for c in win._edit_adapter.result.get("hole_candidates") or [])
        # Candidate H1 overlaps the accepted top H1 and must not be hit/added again.
        known_pos = win.edit_canvas.to_widget(20.0, 9.0).toPoint()
        assert win.edit_canvas._candidate_hit(QPointF(known_pos)) is None
        pos = win.edit_canvas.to_widget(30.0, 5.0).toPoint()
        assert win.edit_canvas._candidate_hit(QPointF(pos)) is not None
        QTest.mouseClick(win.edit_canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)
        qapp.processEvents()
        assert win.holes_list.count() == 3
        assert any(h["id"] == "H9" for h in top["board"]["holes"])
        assert not win.edit_error.isVisible()
    finally:
        win.close()
        win.deleteLater()


def test_project_window_migrates_legacy_squeezed_side_views(qapp, tmp_path: Path) -> None:
    from test_side_z import _front_side_image, _manual_top_project
    from suwmairka.plane_project import PlaneProject

    proj, _ = _manual_top_project(tmp_path / "seed")
    side = tmp_path / "front.png"
    _front_side_image(side)
    proj.add_photo(side, role="front")
    proj.view("V2")["role_source"] = "manual"
    proj.process_all()
    # Persist as a legacy project with the old squeezed Z-guide transform.
    v = proj.view("V2")
    v.pop("side_geometry_version", None)
    v["guide_transform"] = [[1.0, 0.0, 0.0], [0.0, 0.3125, 10.0], [0.0, 0.0, 1.0]]
    v["guides"] = {"Z": {"p1": [50.0, 10.4], "p2": [50.0, 12.0], "length_mm": None}}
    work = tmp_path / "work"
    (work / "project").mkdir(parents=True)
    shutil.copytree(proj.dir, work / "project", dirs_exist_ok=True)
    win = ProjectWindow(work, auto_llm=False)
    win.show()
    qapp.processEvents()
    try:
        front = win.project.view("V2")
        assert front.get("side_geometry_version") == 2
        assert "guide_transform" not in front
        assert "Z" not in (front.get("guides") or {})
        # The front cutouts were regenerated from the plan connectors.
        assert any(f.get("source") == "projected" for f in front.get("features") or [])
        assert win._edit_adapter is not None or not win.project.views[0].get("processed")
    finally:
        win.close()
        win.deleteLater()
