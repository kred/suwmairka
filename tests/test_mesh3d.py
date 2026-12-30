from __future__ import annotations

import json
import math
import struct
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from suwmairka.mesh3d import (
    _box_mesh,
    _slab,
    build_project_meshes,
    export_3mf,
    export_glb,
    export_stl,
)
from suwmairka.plane_project import PlaneProject


def _simple_project(tmp_path: Path) -> PlaneProject:
    proj = PlaneProject(tmp_path / "proj", width_mm=55.0, depth_mm=18.0, height_mm=12.0, board_top_z_mm=0.0)
    img = tmp_path / "top.png"
    Image.new("RGB", (440, 144), (40, 120, 80)).save(img)
    top = proj.add_photo(img, role="top")
    rect = [[0.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]]
    top.update({
        "processed": True,
        "status": "ok",
        "method": "calibrated_plan",
        "outline_mm": rect,
        "plane_image": str(img),
        "image_px": [440, 144],
        "outline_source": "auto",
        "shared_outline": False,
        "metrics": {},
        "board": {
            "outline_kind": "polygon",
            "outline_mm": rect,
            "width_mm": 55.0,
            "height_mm": 18.0,
            "holes": [{"id": "H1", "x_mm": 10.0, "y_mm": 9.0, "diameter_mm": 4.0}],
            "hole_candidates": [],
            "edge_support": [],
            "rectified_px_per_mm": [10.0, 10.0],
        },
    })
    top["features"] = proj._retag_features(top, [
        {"kind": "connector", "label": "USB-A", "x_mm": 20.0, "y_mm": 0.0, "w_mm": 14.0, "h_mm": 6.0, "height_mm": 5.0, "source": "cv"},
        {"kind": "shielded", "label": "Inductor", "x_mm": 5.0, "y_mm": 3.0, "w_mm": 8.0, "h_mm": 8.0, "height_mm": 3.0, "source": "cv"},
    ])
    return proj


def _edge_counts(mesh) -> Counter:
    counts: Counter = Counter()
    for tri in mesh.triangles:
        pts = [tuple(np.round(mesh.vertices[i], 4)) for i in tri]
        for i in range(3):
            counts[tuple(sorted((pts[i], pts[(i + 1) % 3])))] += 1
    return counts


def _signed_volume(mesh) -> float:
    return float(sum(np.dot(mesh.vertices[a], np.cross(mesh.vertices[b], mesh.vertices[c])) / 6.0 for a, b, c in mesh.triangles))


def test_board_mesh_cuts_holes_and_is_watertight() -> None:
    outline = [[0.0, 0.0], [55.0, 0.0], [55.0, 18.0], [0.0, 18.0]]
    mesh = _slab("PCB", outline, [{"x_mm": 10.0, "y_mm": 9.0, "diameter_mm": 4.0}], 0.0, -1.6, 18.0)
    assert len(mesh.triangles) > 20
    counts = _edge_counts(mesh)
    assert set(counts.values()) == {2}
    expected = 55.0 * 18.0 * 1.6 - 0.5 * 24 * 2.0 * 2.0 * math.sin(2 * math.pi / 24) * 1.6
    assert _signed_volume(mesh) == pytest.approx(expected, rel=1e-3)


def test_project_meshes_have_separate_named_parts_and_colors(tmp_path: Path) -> None:
    proj = _simple_project(tmp_path)
    meshes = build_project_meshes(proj)
    assert [m.name for m in meshes] == ["PCB", "Inductor (top)", "USB-A (top)"]
    assert meshes[0].kind == "board" and meshes[0].color == "#1f7a52"
    assert meshes[1].color == "#facc15" and meshes[2].color == "#f97316"
    for mesh in meshes:
        assert set(_edge_counts(mesh).values()) == {2}
        assert _signed_volume(mesh) > 0
    box = _box_mesh("P", "connector", "#ff0000", 2, 3, 10, 4, 0, 5, 18)
    assert _signed_volume(box) == pytest.approx(10 * 4 * 5, rel=1e-6)


def test_stl_3mf_and_glb_exports_are_valid_multi_component_files(tmp_path: Path) -> None:
    proj = _simple_project(tmp_path)
    meshes = build_project_meshes(proj)
    out = tmp_path / "out"
    stl = export_stl(meshes, out / "assembly.stl")
    raw = stl.read_bytes()
    count = struct.unpack("<I", raw[80:84])[0]
    assert count == sum(len(m.triangles) for m in meshes)
    assert len(raw) == 84 + count * 50
    ascii_stl = export_stl(meshes, out / "assembly_ascii.stl", binary=False)
    assert ascii_stl.read_text().startswith("solid suwmairka") and "facet normal" in ascii_stl.read_text()

    threemf = export_3mf(meshes, out / "assembly.3mf")
    with zipfile.ZipFile(threemf) as zf:
        assert {"[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"} <= set(zf.namelist())
        model = ET.fromstring(zf.read("3D/3dmodel.model"))
    ns = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
    assert model.tag == f"{ns}model" and model.attrib["unit"] == "millimeter"
    objs = model.findall(f"{ns}resources/{ns}object")
    assert [o.attrib["name"] for o in objs] == ["PCB", "Inductor (top)", "USB-A (top)"]
    assert len(model.findall(f"{ns}resources/{ns}basematerials/{ns}base")) == 3
    assert len(model.findall(f"{ns}build/{ns}item")) == 3
    for obj in objs:
        mesh = obj.find(f"{ns}mesh")
        nv = len(mesh.find(f"{ns}vertices"))
        tris = mesh.findall(f"{ns}triangles/{ns}triangle")
        assert tris and all(max(int(t.attrib[k]) for k in ("v1", "v2", "v3")) < nv for t in tris)

    glb = export_glb(meshes, out / "assembly.glb")
    data = glb.read_bytes()
    magic, version, total = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and total == len(data)
    jlen, jtype = struct.unpack("<I4s", data[12:20])
    assert jtype == b"JSON"
    doc = json.loads(data[20 : 20 + jlen])
    assert [m["name"] for m in doc["meshes"]] == ["PCB", "Inductor (top)", "USB-A (top)"]
    assert [n["name"] for n in doc["nodes"]] == ["PCB", "Inductor (top)", "USB-A (top)"]
    assert doc["asset"]["version"] == "2.0" and len(doc["materials"]) == 3
    # glTF stores metres and is Y-up: board 0.055 x 0.018 m, thickness 0.0016 m along Y.
    board_acc = doc["accessors"][0]
    assert board_acc["max"][0] == pytest.approx(0.055, abs=1e-5)
    assert board_acc["max"][1] == pytest.approx(0.0, abs=1e-5)
    assert board_acc["min"][1] == pytest.approx(-0.0016, abs=1e-5)
    assert board_acc["min"][2] == pytest.approx(-0.018, abs=1e-5)


def test_project_export_all_writes_3d_formats(tmp_path: Path) -> None:
    proj = _simple_project(tmp_path)
    files = proj.export_all(tmp_path / "export")
    for key, suffix in (("obj", ".obj"), ("stl", ".stl"), ("threemf", ".3mf"), ("glb", ".glb")):
        path = Path(files[key])
        assert path.is_file() and path.suffix == suffix and path.stat().st_size > 100
    index = json.loads((tmp_path / "export" / "index.json").read_text())
    assert {"stl", "threemf", "glb", "obj"} <= set(index)


def test_part_mesh_and_obj_honor_explicit_straddling_z_range(tmp_path: Path) -> None:
    proj = _simple_project(tmp_path)
    usb = next(f for f in proj.top_view()["features"] if f["label"] == "USB-A")
    usb["z_min_mm"] = -3.0
    usb["z_max_mm"] = 5.0
    usb["height_mm"] = 8.0
    meshes = build_project_meshes(proj)
    usb_mesh = next(m for m in meshes if m.name == "USB-A (top)")
    assert float(usb_mesh.bounds[0][2]) == pytest.approx(-3.0)
    assert float(usb_mesh.bounds[1][2]) == pytest.approx(5.0)
    files = proj.export_all(tmp_path / "export_z")
    obj = Path(files["obj"]).read_text().splitlines()
    zs: list[float] = []
    cur = ""
    target = ""
    for line in obj:
        if line.startswith("g "):
            cur = line[2:].strip()
        elif line.startswith("# USB-A"):
            target = cur
        elif line.startswith("v ") and target and cur == target:
            zs.append(float(line.split()[3]))
    assert zs and min(zs) == pytest.approx(-3.0) and max(zs) == pytest.approx(5.0)
    ports = json.loads(Path(files["ports"]).read_text())["ports"]
    usb_port = next(p for p in ports if p["label"] == "USB-A")
    assert usb_port["z_min_mm"] == pytest.approx(-3.0)
    assert usb_port["z_max_mm"] == pytest.approx(5.0)
