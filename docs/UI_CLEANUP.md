# UI Cleanup – Actionable Change List

Investigation of `src/suwmairka/qtapp/project_window.py` (3751 lines),
`view3d.py`, `widgets.py` and `theme.py`.  Every item is a concrete,
independently executable change.  Smaller model: implement them in order.

---

## 1 · Remove the "Suwmairka" brand label from the window header

**File:** `project_window.py` line ~243  
**Code:** `head.addWidget(make_label("Suwmairka", role="sectionTitle"))`  
**Problem:** The app name already appears in the OS window title bar.  Repeating it
wastes ~100 px in the step-pill row every step of the workflow.  
**Fix:** Delete that one `addWidget` call and the `addSpacing(12)` after it.

---

## 2 · Remove the "Photos stay on this computer." privacy-theater label

**File:** `project_window.py` line ~324  
**Code:** `ll.addWidget(make_label("Photos stay on this computer.", role="tiny", wrap=True))`  
**Problem:** This is a local desktop application.  The reassurance is condescending
and wastes vertical space in the photos left panel.  
**Fix:** Delete the `addWidget` call.

---

## 3 · Replace the `board_size_note` explanation label with a tooltip

**File:** `project_window.py` lines ~583–600  
**Current code:**
```python
self.board_size_note = make_label(
    "Real board size in mm — applying sets the outline extents to these X/Y sizes and re-runs photo analysis.",
    role="tiny", wrap=True,
)
rl.addWidget(self.board_size_note)
```
Then later `self.apply_dims_btn = make_button("Apply board size", ...)`.  
**Problem:** A two-line explanation label takes up panel space permanently.  The
"Apply board size" button already communicates the intent; details belong on its
tooltip.  
**Fix:**
- Delete `self.board_size_note` and its `addWidget` call.
- Add `tooltip="Set the board outline to these X/Y mm dimensions and re-run analysis."` to `make_button("Apply board size", ...)`.

---

## 4 · Remove the `ai_hint_note` floating label below the AI hint buttons

**File:** `project_window.py` lines ~403–404  
**Code:**
```python
self.ai_hint_note = make_label("", role="tiny", wrap=True)
ll.addWidget(self.ai_hint_note)
```
Updated in `_refresh_analyze_page` with text that duplicates the `run_llm_btn`
tooltip verbatim.  
**Problem:** Repeats tooltip text as a persistent inline label.  When AI hints are
unavailable the same message appears in `status_label`.  
**Fix:** Delete the widget and all references to `self.ai_hint_note`
(also the two `self.ai_hint_note.setText(...)` calls in `_refresh_analyze_page`).

---

## 5 · Remove the `analyze_remove_btn` from the Analyze step

**File:** `project_window.py` line ~375  
**Code:** `self.analyze_remove_btn = make_button("Remove", variant="ghost", size="small")`  
**Problem:** Step 1 (Photos) already has a "Remove" button that is the canonical
place to manage photos.  Having a second Remove button in the Analyze panel
duplicates that responsibility and confuses the workflow.  
**Fix:**
- Delete the `addWidget` call for `analyze_remove_btn`.
- Delete all wiring (`_connect`, `_set_busy`, `remove_selected_analyze_photo`) that
  references `analyze_remove_btn`.  Keep the `remove_selected_analyze_photo` *method*
  since it may be called via keyboard shortcut — just don't expose the button.

---

## 6 · Replace "Cleaned / Original" pair of toggle buttons with a single checkbox

**File:** `project_window.py` lines ~437–444  
**Current code:**
```python
self.cleaned_btn = make_button("Cleaned", variant="ghost", size="small")
self.original_btn = make_button("Original", variant="ghost", size="small")
...
for b in (self.cleaned_btn, self.original_btn):
    b.setCheckable(True); b.setProperty("role", "modeToggle"); prow.addWidget(b)
```
**Problem:** Two mutually exclusive toggle buttons for a simple binary state is
redundant.  The "Cleaned" state is always the default and meaningful state;
"Original" is the exception.  
**Fix:**
- Delete `self.cleaned_btn` and `self.original_btn` and their `addWidget` calls.
- Add `self.show_original_check = QCheckBox("Original photo")` in their place
  and add it to `prow`.
- In `_connect`: `self.show_original_check.toggled.connect(lambda c: self.set_preview_mode(cleaned=not c))`
- In `_refresh_analyze_selection`: replace the two `QSignalBlocker(self.cleaned_btn/original_btn)` blocks with
  `self.show_original_check.setChecked(not use_clean)`.
- Delete `set_preview_mode`'s body calls to `repolish(self.cleaned_btn/original_btn)`.

---

## 7 · Auto-apply role/rotate/flip in the Analyze panel (remove the "Apply" button)

**File:** `project_window.py` lines ~390, ~920–921  
**Code:**
```python
self.apply_role_btn = make_button("Apply", variant="outline", size="small")
ll.addWidget(self.apply_role_btn)
...
self.apply_role_btn.clicked.connect(self.apply_role_transform)
```
**Problem:** Step 1 (Photos) auto-applies role/rotate/flip on change.  Step 2 (Analyze)
requires a separate "Apply" button for the same controls — inconsistent.  
**Fix:**
- Delete `apply_role_btn` and its `addWidget` / `connect` calls.
- Wire the three controls to `apply_role_transform` on change:
  ```python
  self.role_combo.currentIndexChanged.connect(lambda _: self.apply_role_transform())
  self.rotate_combo.currentIndexChanged.connect(lambda _: self.apply_role_transform())
  self.flip_check.toggled.connect(lambda _: self.apply_role_transform())
  ```
- Remove the existing no-op lambda `lambda _i: None` on `role_combo`.

---

## 8 · Remove the `outline_edges_label` ("All edges (mm): …") verbose table

**File:** `project_window.py` lines ~578–580  
**Code:**
```python
self.outline_edges_label = make_label("", role="tiny", wrap=True)
self.outline_edges_label.setTextInteractionFlags(...)
rl.addWidget(self.outline_edges_label)
```
Updated in `_refresh_outline_measurements` to show every edge as "V1→V2 55.00 · V2→V3 18.00 …".  
**Problem:** Exhaustive edge list in the inspector panel.  The board extents and
perimeter line above it (`outline_measure_label`) already gives the useful summary;
the per-edge list adds noise without supporting any user action.  
**Fix:** Delete the widget and its `addWidget` call.  In `_refresh_outline_measurements`
delete the `edges = …` block that populates it.

---

## 9 · Merge the static "Selected point" section header into `outline_point_title`

**File:** `project_window.py` lines ~563–564  
**Code:**
```python
rl.addWidget(make_label("Selected point", role="cardTitle"))
self.outline_point_title = make_label("Click a point on the outline.", role="tiny")
rl.addWidget(self.outline_point_title)
```
**Problem:** Two consecutive labels for one section.  The static header is redundant
when `outline_point_title` already describes state dynamically.  
**Fix:** Delete the `addWidget(make_label("Selected point", ...))` line.
Change `outline_point_title` from `role="tiny"` to `role="cardTitle"` so it
carries visual weight on its own.

---

## 10 · Merge "Board size" and "PCB thickness" into one section

**File:** `project_window.py` lines ~582–612  
**Problem:** Two separate titled sections ("Board size" with "Apply board size" /
"PCB thickness" with thickness field + "Use 1.6 mm" button) separated by a
separator line, when PCB thickness is just one more board dimension.  
**Fix:**
- Remove `rl.addWidget(make_separator())` and `rl.addWidget(make_label("PCB thickness", role="cardTitle"))` between the two.
- Add `self.thickness_edit` and `self.fr4_btn` as a third row inside the existing
  `dg` grid layout (or directly after `drow`), labelled "Thickness mm".
- The "Apply board size" button already applies thickness, so the fr4_btn
  convenience shortcut `self.fr4_btn = make_button("1.6 mm", ...)` stays (shrink label).

---

## 11 · Fix the duplicate "Enclosure height" label in Step 3

**File:** `project_window.py` lines ~614–618  
**Code:**
```python
rl.addWidget(make_label("Enclosure height (optional)", role="cardTitle"))
eg.addWidget(make_label("Enclosure height (Z) mm", role="tiny"), 0, 0)
eg.addWidget(make_label("Board top Z mm", role="tiny"), 0, 1)
```
**Problem:** The word "Enclosure height" appears on the section header *and* on the
grid sub-label one line below — visual stutter.  
**Fix:** Change the grid sub-label from `"Enclosure height (Z) mm"` to `"Height mm"`.
The section header "Enclosure height (optional)" remains unchanged.

---

## 12 · Remove the internal part ID from the inspector `f_meta` label

**File:** `project_window.py` line ~3444  
**Code:**
```python
self.f_meta.setText(
    f"ID {f.get('id')}"
    + (" · Overhangs board edge" if outside else "")
    + ...
)
```
**Problem:** IDs like "N1", "C3", "P7" are auto-generated internal keys the user
never assigned.  Showing "ID N1" in the inspector is developer noise.  
**Fix:** Remove `f"ID {f.get('id')}"` from the beginning of the setText string.
Adjust the join logic so the remaining lines ("Overhangs board edge", etc.) still
render correctly without a leading `" · "`.

---

## 13 · Remove the ✓ prefix from "Shown on views" placement buttons

**File:** `project_window.py` line ~2827  
**Code:**
```python
btn.setText(("✓ " if checked else "") + role.capitalize())
```
**Problem:** The `modeToggle` button style already renders checked buttons in
green with a different background — the ✓ prefix is redundant and wastes
label space in the small 2×3 grid of view buttons.  
**Fix:** Change to `btn.setText(role.capitalize())`.

---

## 14 · Move the export format list out of the UI into a tooltip

**File:** `project_window.py` line ~892  
**Code:**
```python
rl.addWidget(make_label("SVG, DXF, STL, 3MF, GLB, OBJ, JSON · mm", role="tiny", wrap=True))
```
**Problem:** A list of seven file formats as an inline label is developer self-praise
rather than user information.  Most users don't care about the specific formats until
they open the folder.  
**Fix:**
- Delete the `addWidget` call.
- Add `tooltip="Exports SVG, DXF, STL, 3MF, GLB, OBJ and JSON (all in mm)."` to `self.export_primary_btn`.

---

## 15 · Remove the photo count from `export_summary`

**File:** `project_window.py` line ~3644–3646  
**Code:**
```python
self.export_summary.setText(
    f"Board {self.project.width_mm:g} × {self.project.depth_mm:g} mm · PCB {self.project.board_thickness_mm:g} mm\n"
    f"Enclosure height {self.project.height_mm:g} mm · {n_views} photo{'s' if n_views != 1 else ''}"
)
```
**Problem:** At export time, the photo count ("3 photos") is not actionable.  Users
are not about to add or remove photos in Step 5.  
**Fix:** Remove ` · {n_views} photo{'s' if n_views != 1 else ''}` from the f-string.

---

## 16 · Simplify the export checks panel — remove implementation jargon

**File:** `project_window.py` lines ~3633–3641  
**Problem:** The checks panel shows internal language like "4 points", "(all sides: 7
connectors)".  Rewrite for the end user:  
**Fix:** Replace the `checks` list construction with:
```python
checks = [
    ("✓" if top is not None else "!") + " Top view outline",
    ("✓" if both and fused else "•") + (" Bottom view: shared outline" if both else " No Bottom photo"),
    ("✓" if self.project.top_connectors() else "!") + f" Connectors: {len(conns)}",
    ("✓" if parts else "!") + f" Parts: {n_top_parts + n_bot_parts} ({n_top_parts} top / {n_bot_parts} bottom)",
    ("✓" if top_holes else "•") + f" Mounting holes: {top_holes}",
    ("✓" if {"front", "right"} <= roles_have else "•") + f" Side views: {', '.join(sorted(roles_have & {'front', 'right', 'left', 'back'})) or 'none'}",
    ("✓" if side_cal else "•") + f" Heights from side views: {n_measured} parts measured",
]
```

---

## 17 · Replace "Shown on" prefix in part row delegate with compact view names

**File:** `project_window.py` line ~169 (inside `_PartRowDelegate.paint`)  
**Code:**
```python
views_text = views_fm.elidedText(
    "Shown on " + str(data.get("views_text") or "?"),
    ...
)
```
**Problem:** "Shown on " consumes 9 characters of limited row width for no benefit.
The view names ("Top, Front") are self-explanatory.  
**Fix:** Remove the `"Shown on " +` prefix — use `str(data.get("views_text") or "?")` directly.

---

## 18 · Replace the "not in this view" chip with muted text color

**File:** `project_window.py` lines ~126–147 (inside `_PartRowDelegate.paint`)  
**Code:**
```python
chip_text = ""
...
elif not data.get("in_current_view", True):
    chip_text = "not in this view"
    chip_fg, chip_bg, chip_border = "#6c7f99", "#0a1422", "#1e2b3d"
```
**Problem:** The chip label "not in this view" is a band-aid for the fact that the
parts list shows all views globally.  It duplicates information already in the
muted second line and clutters row reading.  
**Fix:**
- Delete the `elif not data.get("in_current_view", True):` branch entirely (keep only the `if disabled:` branch for the HIDDEN chip).
- When `not in_current_view`, draw the label text in `#4f6070` (extra-muted) instead of `#eef5ff`.  Add this after the existing `painter.setPen(QColor("#74869c" if disabled else "#eef5ff"))` line:
  ```python
  if not data.get("in_current_view", True) and not disabled:
      painter.setPen(QColor("#4f6070"))
  ```

---

## 19 · Merge the two bottom-of-window text areas into one

**File:** `project_window.py` lines ~276–287  
**Current layout:**
```
self.guidance_label   (bottom strip, role="tiny", wrapping, hidden on step 5)
nav row:
    back_btn  |  status_label  |  next_btn
```
**Problem:** Two text areas — `guidance_label` (project warnings) and `status_label`
(action feedback) — sit at the very bottom of the window, often empty, and compete
for attention.  On narrow windows they stack.  
**Fix:**
- Delete `self.guidance_label` and its `rl.addWidget` call.
- In `_refresh_guidance`, instead of updating `guidance_label`, build the same
  `lines` string and push it into `self.status_label` only when
  `self.status_label.text() == ""` (i.e. don't overwrite an action message).
- In `undo()`/`redo()` and other `_set_status(...)` callers that produce transient
  messages, start a `QTimer.singleShot(5000, lambda: self._refresh_guidance())`
  after each call so guidance re-appears after 5 s of inactivity.
- Remove the `self.guidance_label.setVisible(...)` call from `_refresh_guidance`.

---

## 20 · Simplify dynamic hint labels to static one-liners

The following three labels change dynamically based on selection state to offer
various context-sensitive help sentences.  Most of these sentences duplicate
button tooltips.  Replace with a fixed, minimal instruction:

### 20a · `parts_list_hint`
**File:** `project_window.py` lines ~693–695; dynamic update at ~2862–2877  
**Fix:** Replace with a single static label: `"Ctrl/⌘-click to multi-select · Join merges · Split separates."`  
Delete the `parts_list_hint.setText(...)` block inside `_update_parts_list_buttons`.

### 20b · `parts_views_hint`
**File:** `project_window.py` lines ~744–747; dynamic update at ~2829–2840  
**Fix:** Replace with: `"Check a view to add/remove this part there."`  
Delete the `parts_views_hint.setText(...)` block inside `_update_part_view_buttons`.

### 20c · `holes_list_hint`
**File:** `project_window.py` lines ~762–765; dynamic update at ~2929–2935  
**Fix:** Replace with: `"Click a dashed ring on the photo to add a hole."`  
Delete the `holes_list_hint.setText(...)` block inside `_refresh_holes_list`.

---

## Summary table

| # | What | Where | Action |
|---|------|--------|--------|
| 1 | "Suwmairka" header label | line ~243 | Delete |
| 2 | "Photos stay on this computer." | line ~324 | Delete |
| 3 | `board_size_note` explanation label | lines ~583–586 | Delete → tooltip on Apply button |
| 4 | `ai_hint_note` label | lines ~403–404 | Delete + all setText calls |
| 5 | `analyze_remove_btn` | line ~375 | Delete button (keep method) |
| 6 | "Cleaned/Original" button pair | lines ~437–444 | Replace with single checkbox |
| 7 | "Apply" button in Analyze panel | line ~390 | Delete → auto-apply on change |
| 8 | `outline_edges_label` | lines ~578–580 | Delete + data-building code |
| 9 | Static "Selected point" header | line ~563 | Delete (keep dynamic label) |
| 10 | "Board size" / "PCB thickness" split | lines ~582–612 | Merge into one section |
| 11 | "Enclosure height (Z) mm" dup label | line ~618 | Rename to "Height mm" |
| 12 | Internal ID ("ID N1") in inspector | line ~3444 | Remove from f-string |
| 13 | ✓ prefix on view placement buttons | line ~2827 | Remove prefix text |
| 14 | Format list label under Export button | line ~892 | Delete → tooltip on button |
| 15 | Photo count in export_summary | line ~3645 | Remove from f-string |
| 16 | Export checks – jargon text | lines ~3633–3641 | Rewrite in user language |
| 17 | "Shown on " prefix in part rows | line ~169 | Remove prefix string |
| 18 | "not in this view" chip | lines ~130–132 | Delete chip → dim text color |
| 19 | `guidance_label` + `status_label` | lines ~276–287 | Merge into one bottom bar |
| 20a | `parts_list_hint` dynamic text | lines ~2862–2877 | Static one-liner |
| 20b | `parts_views_hint` dynamic text | lines ~2829–2840 | Static one-liner |
| 20c | `holes_list_hint` dynamic text | lines ~2929–2935 | Static one-liner |
