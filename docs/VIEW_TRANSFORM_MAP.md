# View / Wall Transform Map and Front-View X Mirroring Audit

**Date:** 2026-12-31  
**Scope:** multi-view geometry (`top`, `bottom`, `front`, `back`, `left`, `right`), component/cutout placement, guides, and exports.  
**Status:** Root cause reproduced and fixed; regression tests in `tests/test_view_transforms.py`.

Three independent geometry/spatial-representation reviews were run against the saved
user project `.tmp/projects/project/project.json` and synthetic reproductions. They
all converged on the same failure chain (unstable `wall_u_flipped` + frozen stale
cutouts), and additionally found the right/left nominal wall formulas were swapped
relative to the physical exterior view.

---

## 1. Physical 3D Frame and Exterior Wall Views

Board frame: millimetres, origin at top-left of the top view, **X right**, **Y down
(front edge y=0 -> back edge y=D)**, **Z up from the board top**. A box is
`x..x+w`, `y..y+h`, `z_min..z_max`.

Standing **outside** each wall looking inward, with screen up = +Z, screen right is
`view_direction × up`:

| View | Board wall / observer | Looking | Screen right | Nominal raw `u` (`wall_u_flipped=False`) | Flipped (`wall_u_flipped=True`) |
|---|---|---|---|---|---|
| top | above, looking down | `-Z` | `+X` | `u = x`, `v = y` | n/a |
| bottom | below / photo flipped | `+Z` | encoded by `plan_alignment` | local bottom `(x, y)` -> top via alignment `M` | n/a |
| front | wall `y=0`, observer `y<0` | `+Y` | **-X** | `u = [W-(x+w), W-x]` | `[x, x+w]` |
| back | wall `y=D`, observer `y>D` | `-Y` | **+X** | `u = [x, x+w]` | `[W-(x+w), W-x]` |
| right | wall `x=W`, observer `x>W` | `-X` | **-Y** | `u = [D-(y+h), D-y]` | `[y, y+h]` |
| left | wall `x=0`, observer `x<0` | `+X` | **+Y** | `u = [y, y+h]` | `[D-(y+h), D-y]` |

Key point: the **front** wall is intentionally mirrored relative to top-view X.
The front photo in the saved project confirms this physically: top view has
USB-C left / USB-A right; the front photo has USB-A left / USB-C right. The front
nominal formula is correct. The late bug was not the front formula itself.

`wall_u_flipped=True` means the oriented side photo is horizontally reversed
relative to the nominal exterior view; the displayed local coordinate is then the
complement `u' = lw - u` inside the same wall interval.

Side vertical axis: `v = H - Z`; the PCB slab top is anchored at
`v = H - board_top_z_mm`; top parts extend upward (`v` decreases), bottom parts
below the slab. Guides map calibrated local `q = T r` (`T = guide_transform`,
diagonal scale/offset) from the raw rectified frame `r`; `T` must be applied to
image/outline/part coordinates consistently.

### Centralized implementation

`src/suwmairka/plane_project.py`:

- `wall_u_interval(role, W, D, x, y, w, h, flipped=...)` — one forward wall map.
- `wall_u_to_world_axis(role, W, D, u0, uw, flipped=...)` — exact inverse.
- Used by `_wall_interval_for_box`, `_side_box_for_world`,
  `_side_feature_to_world_axis`, `_apply_linked_geometry` delta signs,
  `assign_part_to_view`, OBJ `face_map`, guide projection, and ports export.

---

## 2. Data Flow (Plan <-> Side)

1. **Plan edit -> top-world:** `_plan_box_to_top_world` converts selected view
   `q -> r` via inverse `T`, maps bottom -> top with `plan_alignment`
   (`same`, `flipx`, `flipy`, `rot180`), then `r -> top q` via top `T`.
2. **Top-world -> side local:** `_side_box_for_world`:
   top `q -> raw top x/y/w/h` -> `wall_u_interval(..., flipped=view.wall_u_flipped)`
   -> side raw `u` -> side `q = T_side r_side`; vertical from explicit
   `z_min_mm/z_max_mm` or height via `_z_range_to_side_y` / `_side_vertical_rect`.
3. **Side edit -> top-world:** `_side_feature_to_world_axis`:
   side `q -> raw side` -> `wall_u_to_world_axis(flipped=...)` -> raw top box
   -> top `q`.
4. **Drag propagation:** `_apply_linked_geometry` shifts side raw `u` by the top
   world delta (divided by top guide scale) with derivatives: front `-dx`, back
   `+dx`, right `-dy`, left `+dy`; each negated when `wall_u_flipped=True`.
5. **Guides:** `axis_guides.project_guide` maps source `q -> raw -> physical` and
   `physical -> raw -> target q`, now passing each side view's `wall_u_flipped`.
6. **Exports:** side cutout rects remain wall-local calibrated mm; ports JSON now
   records `wall_u_flipped` (`wall_rects_by_view` / port-level); OBJ reference
   plane sheets use the same physical map including the flag.

---

## 3. Root Cause of the Front-View X Mirroring

Evidence from the saved project (width 55 mm):

```text
front V29 wall_u_flipped=False, rotation=0, flip_h=False
  F31 USB-A cutout  stored x=10.76 w=15.66 locked=True confirmed=True  linked=top:F1
      current expected x=28.92  DIFF=-18.16   (matches wall_u_flipped=True formula)
  F32 USB-C         stored x=35.96 w=11.88 locked=True confirmed=True  linked=V27:F35
      current expected x=8.92   DIFF=+27.04
  F39 JST cutout    stored x=11.35 w=14.23 locked=True confirmed=True  linked=top:F36
      current expected x=11.31  DIFF=+0.04
  F38 USB-A cutout  stored x=34.78 w=11.52 confirmed=False             linked=top:F2
      current expected x=34.78  DIFF=0.00
```

The photo itself measures the `top:F1` connector at `u = 28.924..44.584`, matching
`wall_u_flipped=False`. `F31`/`F32` are stale mirrored cutouts from an earlier
`wall_u_flipped=True` state / pre-convention migration.

### Failure chain

1. `analyze_side_views()` re-inferred `wall_u_flipped` on **every** call from a
   connector-silhouette template score. With symmetric front clusters, direct vs
   mirrored scores are nearly tied: saved project `1.071` vs `1.057`; recomputed
   `1.0886` vs `1.0884`. Moving one top connector by `0.2–0.3 mm` flipped the flag:

   ```text
   baseline: direct=1.089 mirrored=1.088 -> False
   top V27:F1 x +0.3 mm -> direct=1.100 mirrored=1.100 -> True
   top V27:F36 x -0.5 mm -> direct=1.107 mirrored=1.106 -> False
   top V27:F36 x +1.0 mm -> direct=1.051 mirrored=1.052 -> True
   ```

   When it flipped, `project_cutouts()` moved unconfirmed front cutouts to the
   opposite side (`V29:F38` moved `34.776 -> 9.047` after only a 0.3 mm plan edit).
2. Cutouts that were `confirmed`, `assigned`, `geometry_locked`, or created on
   another wall had their coordinates frozen. `migrate_side_geometry()` marked
   preserved legacy confirmed/assigned linked cutouts `geometry_locked=True`, so
   old mirrored coordinates survived reprocessing and reload forever.
3. `assign_part_to_view` side->plan ignored the side flag and both guide
   transforms; guide projection and OBJ/ports exports ignored `wall_u_flipped`.
4. The old right/left nominal table was also swapped relative to the physical
   exterior view; the matcher hid that by setting `wall_u_flipped=True` for normal
   right/left photos, but other paths placed those walls mirrored.
5. Orientation changes (`Flip H`, rotation, role Apply) did not remap preserved
   side features, and `apply_view_role_transform` did not clear `wall_u_flipped`.

---

## 4. Fixes Applied

- **Stable orientation:** `analyze_side_views()` now requires meaningful score
  margin (`>= 0.05`); within a near-tie it keeps the previously accepted flag (or
  nominal on first analysis). No connector/wall evidence preserves the existing
  flag instead of forcing `False`. Non-connector parts explicitly placed on a wall
  now contribute silhouette evidence too.
- **Lifecycle:** `wall_u_flipped` is cleared on role/orientation changes
  (`set_transform`, `apply_view_role_transform`, `classify_side_roles` strips the
  stale flag while scoring, `set_photo_role`, LLM role verification).
- **Orientation reprojection:** on rotation/flip/role change, preserved side
  features are remapped by the exact orientation delta (`side_orientation_delta`);
  linked auto-projection locks are cleared so they regenerate from the plan.
- **Projection refresh:** confirmed linked projected cutouts store a wall-map
  signature (role, flag, top/side guide, `plan_alignment`); if that signature
  changes, the rectangle is regenerated while keeping id/confirmation.
- **Join/assign:** joining no longer forces `geometry_locked`; reusing a side
  placement through the view chips no longer auto-locks it. Side->plan and
  plan->plan assignment now go through top-world coordinates and guide transforms.
- **Physical right/left convention:** fixed in projection, reverse mapping, drag
  deltas, guides, OBJ sheets, and ports export. `SIDE_MAPPING_VERSION = 1`
  migration toggles legacy right/left `wall_u_flipped` so existing raw mappings
  and cutouts stay on the same pixel side.
- **Legacy healing:** `migrate_side_geometry()` repairs locked/confirmed linked
  side cutouts whose stored `x` equals the complementary mirror of the current
  projection (within 2.5 mm) while preserving manual geometry. On the saved user
  project this changes `V29:F31 10.76 -> 28.92` and `F32 35.96 -> 8.92`, leaves
  `F39`/`F38` unchanged, and toggles `V30` left's flag to preserve its projection.
- **Exports/guides:** `project_guide` respects `wall_u_flipped`; OBJ plane sheets
  and ports metadata include the flag.

---

## 5. Verification

New regression tests in `tests/test_view_transforms.py` cover:

- physical four-wall interval map and inverse for nominal/flipped with guides;
- round-trip forward/reverse side projection all walls/flags/guides;
- near-tie hysteresis, clear-winner flip, and no-evidence preservation;
- non-connector wall part detection of a mirrored photo;
- confirmed cutout refresh on wall-map change;
- `Flip H` orientation remap of a locked confirmed cutout;
- side->plan and plan->plan assignment with flags and guides;
- guide projection with `wall_u_flipped`;
- legacy migration healing and right/left flag toggle preserving projection;
- OBJ front plane sheet and ports export `wall_u_flipped`.

Commands run:

```text
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q tests/test_view_transforms.py
13 passed

QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q \
  tests/test_side_z.py tests/test_axis_guides.py tests/test_joint_geometry.py tests/test_plane_project.py
76 passed
```

Full suite:

```text
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
266 passed in 188.51s
```
