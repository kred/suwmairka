"""3D mesh generation and CAD/3D-printing exports for Suwmairka projects.

The scene mirrors the 3D preview: a solid PCB slab with mounting holes, plus
one extruded box per component.  Parts use explicit world-Z bounds when set
(``z_min_mm``/``z_max_mm``, allowing connectors that straddle the PCB top and
bottom) and otherwise fall back to top/bottom side + ``height_mm``.  Coordinates
are millimetres in a right-handed CAD frame (X right, Y up, Z up).  OBJ keeps
the loose reference planes; STL, 3MF and GLB contain the printable/solid
assembly.
"""

from __future__ import annotations

import json
import math
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from xml.etree import ElementTree as ET

import numpy as np

from .planes import KIND_COLORS
from .shape import normalize_outline_mm, point_in_polygon, triangulate_polygon_2d

_BOARD_COLOR = "#1f7a52"
_DEFAULT_COLOR = "#a78bfa"
_3MF_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_HOLE_SEGMENTS = 24


@dataclass
class Mesh:
    name: str
    kind: str
    color: str
    vertices: np.ndarray
    triangles: np.ndarray

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)


@dataclass
class Solid:
    """A closed solid part built as vertex/index arrays."""

    vertices: list[tuple[float, float, float]]
    triangles: list[tuple[int, int, int]]

    def add_vertex(self, x: float, y: float, z: float) -> int:
        self.vertices.append((float(x), float(y), float(z)))
        return len(self.vertices) - 1

    def add_triangle(self, a: int, b: int, c: int, normal_hint: Sequence[float] | None = None) -> None:
        if normal_hint is not None:
            pa, pb, pc = (np.asarray(self.vertices[i], dtype=float) for i in (a, b, c))
            n = np.cross(pb - pa, pc - pa)
            if float(np.linalg.norm(n)) < 1e-12:
                return
            if float(np.dot(n, np.asarray(normal_hint, dtype=float))) < 0.0:
                b, c = c, b
        self.triangles.append((a, b, c))

    def add_quad(self, a: int, b: int, c: int, d: int, normal_hint: Sequence[float]) -> None:
        self.add_triangle(a, b, c, normal_hint)
        self.add_triangle(a, c, d, normal_hint)

    def to_mesh(self, name: str, kind: str, color: str) -> Mesh:
        return Mesh(
            name=name,
            kind=kind,
            color=_normalize_color(color),
            vertices=np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3),
            triangles=np.asarray(self.triangles, dtype=np.int64).reshape(-1, 3),
        )


def _normalize_color(color: Any, fallback: str = _DEFAULT_COLOR) -> str:
    s = str(color or fallback).strip()
    if re.fullmatch(r"#[0-9a-fA-F]{3}", s):
        s = "#" + "".join(ch * 2 for ch in s[1:])
    if re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        return s.lower()
    return fallback


def _segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    def orient(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    if max(min(a[0], b[0]), min(c[0], d[0])) > min(max(a[0], b[0]), max(c[0], d[0])) + 1e-9:
        return False
    if max(min(a[1], b[1]), min(c[1], d[1])) > min(max(a[1], b[1]), max(c[1], d[1])) + 1e-9:
        return False
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    eps = 1e-9
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def _ring_area(points: Sequence[Sequence[float]]) -> float:
    x = [float(p[0]) for p in points]
    y = [float(p[1]) for p in points]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def triangulate_polygon_with_holes(
    outline: Sequence[Sequence[float]], holes: Sequence[Sequence[Sequence[float]]],
) -> tuple[list[list[float]], list[tuple[int, int, int]]]:
    """Bridge simple holes into an outer ring, then ear-clip the merged ring."""

    outer = [[float(p[0]), float(p[1])] for p in outline]
    if len(outer) < 3:
        return [], []
    if _ring_area(outer) < 0:
        outer.reverse()
    ring = list(outer)
    for raw in holes:
        hole = [[float(p[0]), float(p[1])] for p in raw]
        if len(hole) < 3:
            continue
        if _ring_area(hole) > 0:
            hole.reverse()
        if not point_in_polygon(float(np.mean([p[0] for p in hole])), float(np.mean([p[1] for p in hole])), outer):
            continue
        hidx = max(range(len(hole)), key=lambda i: (hole[i][0], hole[i][1]))
        h = hole[hidx]
        best: tuple[float, int] | None = None
        fallback: tuple[float, int] | None = None
        for i, p in enumerate(ring):
            d2 = (p[0] - h[0]) ** 2 + (p[1] - h[1]) ** 2
            if d2 < 1e-12:
                continue
            if fallback is None or d2 < fallback[0]:
                fallback = (d2, i)
            blocked = False
            for source, skip in ((ring, {i}), (hole, {hidx})):
                n = len(source)
                for k in range(n):
                    if k in skip or (k + 1) % n in skip:
                        continue
                    if _segments_intersect(h, p, source[k], source[(k + 1) % n]):
                        blocked = True
                        break
                if blocked:
                    break
            if blocked:
                continue
            mid = ((h[0] + p[0]) * 0.5, (h[1] + p[1]) * 0.5)
            if not point_in_polygon(mid[0], mid[1], ring):
                continue
            if best is None or d2 < best[0]:
                best = (d2, i)
        chosen = best or fallback
        if chosen is None:
            continue
        i = chosen[1]
        hole_frac = [hole[(hidx + k) % len(hole)] for k in range(len(hole) + 1)]
        ring = ring[: i + 1] + hole_frac + ring[i:]
    return ring, triangulate_polygon_2d(ring)


def _slab(mesh_name: str, outline: Sequence[Sequence[float]], holes: Sequence[dict[str, Any]], top_z: float, bot_z: float, depth: float) -> Mesh:
    ring = normalize_outline_mm(outline)
    if len(ring) < 3:
        ring = [[0.0, 0.0], [50.0, 0.0], [50.0, 30.0], [0.0, 30.0]]
    hole_rings: list[list[list[float]]] = []
    hole_centres: list[tuple[float, float]] = []
    for hole in holes:
        try:
            cx, cy, dia = float(hole["x_mm"]), float(hole["y_mm"]), float(hole["diameter_mm"])
        except (KeyError, TypeError, ValueError):
            continue
        if dia <= 0.05 or not point_in_polygon(cx, cy, ring):
            continue
        r = dia / 2.0
        hole_rings.append(
            [[cx + r * math.cos(2 * math.pi * k / _HOLE_SEGMENTS), cy + r * math.sin(2 * math.pi * k / _HOLE_SEGMENTS)] for k in range(_HOLE_SEGMENTS)]
        )
        hole_centres.append((cx, cy))
    merged_pts, tris = triangulate_polygon_with_holes(ring, hole_rings)
    solid = Solid([], [])
    coord_ids: dict[tuple[float, float, float], int] = {}

    def vid(x: float, y: float, z: float) -> int:
        key = (round(float(x), 5), round(float(y), 5), round(float(z), 5))
        if key not in coord_ids:
            coord_ids[key] = solid.add_vertex(x, depth - y, z)
        return coord_ids[key]

    for ia, ib, ic in tris:
        if max(ia, ib, ic) >= len(merged_pts):
            continue
        a, b, c = merged_pts[ia], merged_pts[ib], merged_pts[ic]
        ta = vid(a[0], a[1], top_z)
        tb = vid(b[0], b[1], top_z)
        tc = vid(c[0], c[1], top_z)
        solid.add_triangle(ta, tb, tc, (0.0, 0.0, 1.0))
        ba = vid(a[0], a[1], bot_z)
        bb = vid(b[0], b[1], bot_z)
        bc = vid(c[0], c[1], bot_z)
        solid.add_triangle(ba, bb, bc, (0.0, 0.0, -1.0))
    # Outer side walls. Polygon ring has positive signed area in the y-down
    # board frame; outward normal in the right-handed CAD frame is (dy, dx).
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        hint = (dy, dx, 0.0)
        p0 = vid(a[0], a[1], top_z); p1 = vid(b[0], b[1], top_z)
        p2 = vid(b[0], b[1], bot_z); p3 = vid(a[0], a[1], bot_z)
        solid.add_quad(p0, p1, p2, p3, hint)
    # Hole inner walls; normal points toward the hole axis (into empty space).
    for hr, (cx, cy) in zip(hole_rings, hole_centres):
        m = len(hr)
        for i in range(m):
            a, b = hr[i], hr[(i + 1) % m]
            mx, my = (a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5
            hint = (cx - mx, -(cy - my), 0.0)
            p0 = vid(a[0], a[1], top_z); p1 = vid(b[0], b[1], top_z)
            p2 = vid(b[0], b[1], bot_z); p3 = vid(a[0], a[1], bot_z)
            solid.add_quad(p0, p1, p2, p3, hint)
    return solid.to_mesh(mesh_name, "board", _BOARD_COLOR)


def _box_mesh(name: str, kind: str, color: str, x: float, y: float, w: float, h: float, z0: float, z1: float, depth: float) -> Mesh:
    if w <= 0.02 or h <= 0.02 or abs(z1 - z0) <= 0.02:
        return Mesh(name, kind, _normalize_color(color), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    solid = Solid([], [])
    # Board frame corners -> CAD frame (x, depth - y, z).
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    b = [solid.add_vertex(cx, depth - cy, z0) for cx, cy in corners]
    t = [solid.add_vertex(cx, depth - cy, z1) for cx, cy in corners]
    solid.add_quad(t[0], t[1], t[2], t[3], (0.0, 0.0, 1.0))
    solid.add_quad(b[0], b[1], b[2], b[3], (0.0, 0.0, -1.0))
    cx, cy = x + w / 2.0, y + h / 2.0
    faces = [
        (0, 1, (cx, cy - h / 2.0)),  # board top edge y minimum -> CAD +Y
        (1, 2, (cx + w / 2.0, cy)),
        (2, 3, (cx, cy + h / 2.0)),
        (3, 0, (cx - w / 2.0, cy)),
    ]
    for i, j, (mx, my) in faces:
        hint = (mx - cx, -(my - cy), 0.0)
        solid.add_quad(b[i], b[j], t[j], t[i], hint)
    return solid.to_mesh(name, kind, color)


def part_z_range(part: dict[str, Any], top_z: float, bot_z: float) -> tuple[float, float]:
    """Return world Z bounds for a part, honoring explicit straddling z fields."""
    try:
        z0 = float(part.get("z_min_mm"))
        z1 = float(part.get("z_max_mm"))
        if math.isfinite(z0) and math.isfinite(z1) and z1 - z0 > 1e-6:
            return z0, z1
    except (TypeError, ValueError):
        pass
    try:
        height = max(0.0, float(part.get("height_mm", 0.0) or 0.0))
    except (TypeError, ValueError):
        height = 0.0
    if str(part.get("side", "top")) == "bottom":
        return bot_z - height, bot_z
    return top_z, top_z + height


def build_project_meshes(project: Any) -> list[Mesh]:
    """Return the solid PCB + component meshes matching the 3D preview scene."""
    W = float(project.width_mm)
    D = float(project.depth_mm)
    top_z = float(project.board_top_z_mm)
    thick = max(0.2, float(project.board_thickness_mm))
    bot_z = top_z - thick
    top = project.top_view()
    outline = (top or {}).get("outline_mm") or [[0.0, 0.0], [W, 0.0], [W, D], [0.0, D]]
    holes = ((top or {}).get("board") or {}).get("holes") or []
    meshes: list[Mesh] = [_slab("PCB", outline, holes, top_z, bot_z, D)]
    names: set[str] = {"PCB"}
    parts = sorted(
        [p for p in (project.joint_parts() or []) if isinstance(p, dict)],
        key=lambda p: (str(p.get("side", "")), str(p.get("label", "")), str(p.get("kind", "")), str(p.get("id", ""))),
    )
    for part in parts:
        try:
            x, y = float(part.get("x_mm", 0.0)), float(part.get("y_mm", 0.0))
            w, h = float(part.get("w_mm", 0.0)), float(part.get("h_mm", 0.0))
        except (TypeError, ValueError):
            continue
        side = "bottom" if str(part.get("side", "top")) == "bottom" else "top"
        z0, z1 = part_z_range(part, top_z, bot_z)
        kind = str(part.get("kind", "component"))
        label = str(part.get("label") or part.get("id") or kind).strip() or kind
        base = f"{label} ({side})"
        name = base
        n = 2
        while name in names:
            name = f"{base} #{n}"
            n += 1
        names.add(name)
        color = _normalize_color(part.get("color") or KIND_COLORS.get(kind, _DEFAULT_COLOR))
        meshes.append(_box_mesh(name, kind, color, x, y, w, h, z0, z1, D))
    return [m for m in meshes if len(m.triangles) > 0]


def _triangles_world(meshes: Sequence[Mesh]) -> np.ndarray:
    chunks = [m.vertices[m.triangles] for m in meshes if len(m.triangles)]
    if not chunks:
        return np.zeros((0, 3, 3), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _tri_normals(tris: np.ndarray) -> np.ndarray:
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, lengths, out=np.zeros_like(n), where=lengths > 1e-15)
    return n


def export_stl(meshes: Sequence[Mesh], path: str | Path, *, binary: bool = True) -> Path:
    """Write a combined STL mesh (binary by default)."""
    tris = _triangles_world(meshes)
    normals = _tri_normals(tris)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        header = b"Suwmairka STL (millimetres)".ljust(80, b" ")
        with out.open("wb") as fh:
            fh.write(header)
            fh.write(struct.pack("<I", len(tris)))
            for tri, norm in zip(tris, normals):
                vals = [float(norm[0]), float(norm[1]), float(norm[2])]
                vals += [float(v) for v in tri[0]] + [float(v) for v in tri[1]] + [float(v) for v in tri[2]]
                fh.write(struct.pack("<12fH", *vals, 0))
        return out
    lines = ["solid suwmairka"]
    for tri, norm in zip(tris, normals):
        lines.append(f"  facet normal {norm[0]:.6g} {norm[1]:.6g} {norm[2]:.6g}")
        lines.append("    outer loop")
        for v in tri:
            lines.append(f"      vertex {v[0]:.6g} {v[1]:.6g} {v[2]:.6g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid suwmairka")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_3mf(meshes: Sequence[Mesh], path: str | Path, *, title: str = "Suwmairka PCB assembly") -> Path:
    """Write a 3MF package with one named, coloured object per component."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.register_namespace("", _3MF_NS)
    model = ET.Element(f"{{{_3MF_NS}}}model", {"unit": "millimeter", "xml:lang": "en-US"})
    metadata = ET.SubElement(model, f"{{{_3MF_NS}}}metadata", {"name": "Title"})
    metadata.text = title
    resources = ET.SubElement(model, f"{{{_3MF_NS}}}resources")
    materials = ET.SubElement(resources, f"{{{_3MF_NS}}}basematerials", {"id": "1"})
    colors: list[str] = []
    for mesh in meshes:
        if mesh.color not in colors:
            colors.append(mesh.color)
        ET.SubElement(
            materials,
            f"{{{_3MF_NS}}}base",
            {"name": mesh.kind, "displaycolor": mesh.color.upper() + "FF"},
        )
    build = ET.SubElement(model, f"{{{_3MF_NS}}}build")
    for index, mesh in enumerate(meshes):
        obj_id = str(index + 2)
        obj = ET.SubElement(
            resources,
            f"{{{_3MF_NS}}}object",
            {"id": obj_id, "type": "model", "name": mesh.name, "pid": "1", "pindex": str(colors.index(mesh.color))},
        )
        mesh_el = ET.SubElement(obj, f"{{{_3MF_NS}}}mesh")
        verts = ET.SubElement(mesh_el, f"{{{_3MF_NS}}}vertices")
        for x, y, z in mesh.vertices:
            ET.SubElement(verts, f"{{{_3MF_NS}}}vertex", {"x": f"{float(x):.5f}", "y": f"{float(y):.5f}", "z": f"{float(z):.5f}"})
        tris = ET.SubElement(mesh_el, f"{{{_3MF_NS}}}triangles")
        for a, b, c in mesh.triangles:
            ET.SubElement(tris, f"{{{_3MF_NS}}}triangle", {"v1": str(int(a)), "v2": str(int(b)), "v3": str(int(c))})
        ET.SubElement(build, f"{{{_3MF_NS}}}item", {"objectid": obj_id})
    model_xml = ET.tostring(model, encoding="utf-8", xml_declaration=True)
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", model_xml)
    return out


def _linear_rgba(color: str) -> list[float]:
    s = _normalize_color(color)
    rgb = [int(s[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]

    def conv(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return [round(conv(c), 5) for c in rgb] + [1.0]


def export_glb(meshes: Sequence[Mesh], path: str | Path, *, title: str = "Suwmairka PCB assembly") -> Path:
    """Write a binary glTF 2.0 scene with named component nodes and colours.

    glTF uses metres by convention; geometry is exported at 0.001 scale from
    millimetres so viewers see true-scale dimensions.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gl_meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    material_by_color: dict[str, int] = {}

    def append_view(data: bytes, target: int, *, byte_stride: int | None = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        offset = len(blob)
        blob.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target}
        if byte_stride is not None:
            bv["byteStride"] = byte_stride
        buffer_views.append(bv)
        return len(buffer_views) - 1

    for mesh in meshes:
        if len(mesh.triangles) == 0:
            continue
        # CAD frame (X right, Y up, Z up) -> glTF right-handed Y-up, metres:
        # (X, Y, Z) -> (X, Z, -Y) * 0.001 (proper rotation, winding preserved).
        gl_verts = np.column_stack([mesh.vertices[:, 0], mesh.vertices[:, 2], -mesh.vertices[:, 1]]) * 0.001
        flat = gl_verts[mesh.triangles]
        pos = flat.reshape(-1, 3).astype("<f4")
        normals = _tri_normals(flat).reshape(-1, 1, 3).repeat(3, axis=1).reshape(-1, 3).astype("<f4")
        pv = append_view(pos.tobytes(), 34962)
        nv = append_view(normals.tobytes(), 34962)
        accessors.append({
            "bufferView": pv, "componentType": 5126, "count": int(pos.shape[0]), "type": "VEC3",
            "min": [float(x) for x in pos.min(axis=0)], "max": [float(x) for x in pos.max(axis=0)],
        })
        pos_acc = len(accessors) - 1
        accessors.append({"bufferView": nv, "componentType": 5126, "count": int(normals.shape[0]), "type": "VEC3"})
        nrm_acc = len(accessors) - 1
        if mesh.color not in material_by_color:
            materials.append({
                "name": mesh.kind or "component",
                "pbrMetallicRoughness": {"baseColorFactor": _linear_rgba(mesh.color), "metallicFactor": 0.0, "roughnessFactor": 0.75},
                "doubleSided": False,
            })
            material_by_color[mesh.color] = len(materials) - 1
        gl_meshes.append({
            "name": mesh.name,
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "material": material_by_color[mesh.color],
                "mode": 4,
            }],
        })
        nodes.append({"name": mesh.name, "mesh": len(gl_meshes) - 1})
    while len(blob) % 4:
        blob.append(0)
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Suwmairka", "extras": {"units": "mm", "scaleToMeters": 0.001}},
        "scene": 0,
        "scenes": [{"name": title, "nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(blob)}],
    }
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total = 12 + 8 + len(json_bytes) + 8 + len(blob)
    with out.open("wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        fh.write(json_bytes)
        fh.write(struct.pack("<I4s", len(blob), b"BIN\x00"))
        fh.write(bytes(blob))
    return out
