"""STA-02: interactive 3D tube/area labelling for STA STAR tables.

A tool to manually label points in a STAR file with Tube IDs using PyVista for
3D visualization.  Features include point picking, lasso selection, rotation
controls, and saving labeled data.

Provenance
----------
Original source: ``BB_STA/2Manual_TubeandBundle_Label_pyvista_v5.py``
(STA-02, byte-identical source SHA-256
``250ec1509419e22e86be32f8bba912af755c31cb30e0934997b531126abbbb8d``).
Authors: Luosj with aid of GitHub-copilot (initial version 2025-11-29).

Command line
------------
::

    python 02_label_tubes_gui.py --input <file-or-dir> --output-dir <dir>
    python 02_label_tubes_gui.py --input <file-or-dir> --validate-only
    python 02_label_tubes_gui.py --input one.star --output one_labeled.star

PyVista/VTK is imported only when a GUI session actually starts, so ``--help``
and ``--validate-only`` work on a headless machine.  Importing this module
creates no directory and writes no file.  Existing labelled outputs are never
replaced unless ``--overwrite`` is given.

Interactive keys retained from the source
-----------------------------------------
``p`` point picking, ``l`` lasso/box selection, ``n`` new TubeID, ``u`` clear
TubeID, ``r`` undo TubeID, ``m`` new AreaID, ``t`` undo AreaID, ``s`` save,
``q`` quit; ``1``-``6`` rotate by 5 degrees, ``o`` reset rotation.

This is a manual annotation step, not an ArtiaX replacement.  It writes
``rlnHelicalTubeID`` and ``rlnAreaID`` into the particles table and does not
change coordinates or orientations.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

try:  # running as a script from this directory
    from _common import (
        OutputCollisionError,
        OutputExistsError,
        StarContractError,
        add_overwrite_argument,
        add_validate_argument,
        iter_star_files,
        read_star,
        require_columns,
        validate_output_plan,
        write_star,
    )
except ImportError:  # imported as part of a package-like layout
    from ._common import (  # type: ignore
        OutputCollisionError,
        OutputExistsError,
        StarContractError,
        add_overwrite_argument,
        add_validate_argument,
        iter_star_files,
        read_star,
        require_columns,
        validate_output_plan,
        write_star,
    )

# ---- Defaults (no project path or batch name is baked in) ----
DEFAULT_RE3_MODE = 1
DEFAULT_CONTAIN_STARHEADER = 0
DEFAULT_CONTINUE = True
DEFAULT_WINDOW_SIZE = (1200, 800)
DEFAULT_POINT_SCALE_RATIO = 0.04
DEFAULT_INITIAL_ROTATION = (0.0, 0.0, 0.0)

# Optional VTK import; if unavailable, will fall back to observer-only strategy
try:
    from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera  # noqa: F401

    vtk_style_available = True
except Exception:
    vtk_style_available = False


def pick_col(df, base):
    if base in df.columns:
        return base
    alt = '_' + base
    if alt in df.columns:
        return alt
    raise KeyError(f"Missing column {base} or _{base}")

def get_vtk_interactor(plotter):
    """
    Try to find the underlying VTK interactor object (with AddObserver/RemoveObserver or SetInteractorStyle).
    Return the object or None.
    """
    candidates = []
    try:
        candidates.append(plotter.iren)
    except Exception:
        pass
    for attr in ('_iren', '_Iren', 'interactor', '_interactor', 'GetInteractor',
                 'render_window_interactor', '_vtk_interactor'):
        try:
            val = getattr(plotter, attr)
            if callable(val):
                try:
                    v = val()
                except Exception:
                    v = val
            else:
                v = val
            candidates.append(v)
        except Exception:
            pass
    # Try to get from render window
    try:
        rw = plotter.renderer.GetRenderWindow()
        if rw is not None:
            try:
                candidates.append(rw.GetInteractor())
            except Exception:
                pass
    except Exception:
        pass

    for c in candidates:
        if c is None:
            continue
        try:
            if hasattr(c, 'AddObserver') and callable(getattr(c, 'AddObserver')):
                return c
        except Exception:
            pass
        try:
            inner = getattr(c, 'iren', None)
            if inner is not None and hasattr(inner, 'AddObserver') and callable(getattr(inner, 'AddObserver')):
                return inner
        except Exception:
            pass
        try:
            if hasattr(c, 'SetInteractorStyle') and hasattr(c, 'GetInteractorStyle'):
                return c
        except Exception:
            pass
    return None

# ----------------- I/O helpers to support re3_mode and contain_starheader -----------------
def _has_coordinate_columns(tbl):
    """Return True if a DataFrame has coordinate columns (allow underscore-prefixed variants)."""
    if not isinstance(tbl, pd.DataFrame):
        return False
    bases = ('rlnCoordinateX', 'rlnCoordinateY', 'rlnCoordinateZ')
    for b in bases:
        if b in tbl.columns or ('_' + b) in tbl.columns:
            return True
    return False

def load_star_particles(starpath, re3_mode=DEFAULT_RE3_MODE):
    """
    Read a star file and determine the DataFrame to use as the particles table.
    Returns (orig_obj, particles_df, key)
      - orig_obj: the raw object returned by starfile.read() (DataFrame or dict)
      - particles_df: the DataFrame used for visualization/modification
      - key: when orig_obj is a dict and particles_df is from a specific key, that key (else None)
    Behavior depends on re3_mode:
      - If re3_mode == 1: prefer `orig_obj['particles']` if present; otherwise find first table with coords.
      - If re3_mode != 1: behave like original script (prefer top-level DataFrame or first table with coords).
    """
    obj, particles, key = read_star(starpath)
    if int(re3_mode) == 1 and key is None:
        # A single-table STAR is treated as one particles table when labelled.
        return {'particles': particles.copy()}, particles.copy(), 'particles'
    return obj, particles.copy(), key

def write_star_output(
    orig_obj,
    particles_df,
    key,
    out_path,
    re3_mode=DEFAULT_RE3_MODE,
    contain_starheader=DEFAULT_CONTAIN_STARHEADER,
    overwrite=False,
):
    """
    Write labeled particles back to disk with an explicit overwrite policy.

    - ``contain_starheader == 1`` keeps the original multi-block STAR (for
      example ``optics`` + ``particles``) when that is available.
    - Otherwise only the particles table is written.

    ``starfile`` 0.5.x silently ignores an ``overwrite`` keyword, so the guard
    is enforced by :func:`_common.write_star`.
    """
    if int(re3_mode) != 1 or int(contain_starheader) == 0:
        data = particles_df
    elif isinstance(orig_obj, dict) and key is not None:
        data = dict(orig_obj)
        data[key] = particles_df
    else:
        data = particles_df
    return write_star(data, out_path, overwrite=overwrite)


def validate_file(starpath, re3_mode=DEFAULT_RE3_MODE):
    """Check one STAR table for the columns the GUI needs; write nothing."""
    _obj, df, _key = load_star_particles(starpath, re3_mode=re3_mode)
    x = 'rlnCoordinateX' if 'rlnCoordinateX' in df.columns else '_rlnCoordinateX'
    y = 'rlnCoordinateY' if 'rlnCoordinateY' in df.columns else '_rlnCoordinateY'
    z = 'rlnCoordinateZ' if 'rlnCoordinateZ' in df.columns else '_rlnCoordinateZ'
    require_columns(df, (x, y, z), f'{starpath} (STA-02 needs 3D XYZ)')
    tube = 'rlnHelicalTubeID' if 'rlnHelicalTubeID' in df.columns else '_rlnHelicalTubeID'
    area = 'rlnAreaID' if 'rlnAreaID' in df.columns else '_rlnAreaID'
    n_tube = int(df[tube].nunique(dropna=True)) if tube in df.columns else 0
    n_area = int(df[area].nunique(dropna=True)) if area in df.columns else 0
    print(
        f'[validate] {os.path.basename(str(starpath))}: particles={len(df)} '
        f'tube_ids={n_tube} area_ids={n_area} xyz=ok'
    )
    return len(df)


def run_on_file(
    starpath,
    out_dir,
    out_path=None,
    re3_mode=DEFAULT_RE3_MODE,
    contain_starheader=DEFAULT_CONTAIN_STARHEADER,
    window_size=DEFAULT_WINDOW_SIZE,
    point_scale_ratio=DEFAULT_POINT_SCALE_RATIO,
    initial_rotation=DEFAULT_INITIAL_ROTATION,
    overwrite=False,
):
    import pyvista as pv  # lazy: --help and --validate-only do not need VTK

    try:
        orig_obj, df, table_key = load_star_particles(starpath, re3_mode=re3_mode)
    except Exception as e:
        print(f"Failed to read STAR or find particles table: {starpath} -> {e}")
        return

    if df is None:
        print(f"Failed to read STAR: {starpath}")
        return
    if len(df) == 0:
        print(f"STAR file is empty: {starpath}")
        return

    # unified labeled output path under out_dir, e.g. 0442_labeled.star
    base_name = os.path.basename(starpath)
    name_no_ext, _ = os.path.splitext(base_name)
    if out_path is not None:
        labeled_outpath = out_path
    else:
        labeled_outpath = os.path.join(out_dir, name_no_ext + '_labeled.star')
    if os.path.exists(labeled_outpath) and not overwrite:
        print(f'[skip] existing output (use --overwrite to replace): {labeled_outpath}')
        return

    try:
        cx = pick_col(df, 'rlnCoordinateX')
        cy = pick_col(df, 'rlnCoordinateY')
        cz = pick_col(df, 'rlnCoordinateZ')
    except KeyError as e:
        print('Coordinate column missing:', e)
        return

    # TubeID column
    preferred = 'rlnHelicalTubeID'
    alt = '_' + preferred
    if preferred in df.columns:
        tube_col = preferred
    elif alt in df.columns:
        tube_col = alt
    else:
        tube_col = preferred
        df[tube_col] = -1

    # AreaID column (new)
    area_pref = 'rlnAreaID'
    area_alt = '_' + area_pref
    if area_pref in df.columns:
        area_col = area_pref
    elif area_alt in df.columns:
        area_col = area_alt
    else:
        area_col = area_pref
        df[area_col] = -1

    pts_arr = df[[cx, cy, cz]].values.astype(float) if len(df) > 0 else np.zeros((0, 3))
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 3:
        print('Unexpected coordinate array shape:', pts_arr.shape)
        return

    finite_mask = np.isfinite(pts_arr).all(axis=1)
    if not finite_mask.all():
        removed = (~finite_mask).sum()
        print(f'Found {removed} points containing NaN/Inf; removed')
        pts_arr = pts_arr[finite_mask]
        df = df.loc[finite_mask].reset_index(drop=True)

    N = len(pts_arr)
    print(f'Number of points: {N}')
    if N == 0:
        print('No valid points to display')
        return

    base_pts = pts_arr.copy()
    pts_arr_display = pts_arr.copy()

    tube_ids = df[tube_col].fillna(-1).astype(int).values if N > 0 else np.array([], dtype=int)
    next_tube_id = int(np.max(tube_ids)) + 1 if N > 0 else 1
    if next_tube_id <= 0:
        next_tube_id = 1

    # AreaID array and next id
    area_ids = df[area_col].fillna(-1).astype(int).values if N > 0 else np.array([], dtype=int)
    next_area_id = int(np.max(area_ids)) + 1 if N > 0 else 1
    if next_area_id <= 0:
        next_area_id = 1

    # histories
    history = []        # for TubeID
    area_history = []   # for AreaID
    current_selection = np.zeros(N, dtype=bool)

    # colors:
    #   gray: no tube, no area
    #   blue: tube only
    #   green: area only
    #   cyan: both tube and area
    unlabeled_color = np.array([0.7, 0.7, 0.7], dtype=float)
    tube_color = np.array([0.2, 0.2, 1.0], dtype=float)
    area_color = np.array([0.2, 0.8, 0.2], dtype=float)
    both_color = np.array([0.0, 0.9, 0.9], dtype=float)

    if N > 0:
        colors = np.empty((N, 3), dtype=float)
    else:
        colors = np.zeros((0, 3), dtype=float)

    def recompute_colors():
        if N == 0:
            return
        colors[:] = unlabeled_color
        has_tube = tube_ids != -1
        has_area = area_ids != -1
        only_tube = has_tube & ~has_area
        only_area = has_area & ~has_tube
        both = has_tube & has_area
        colors[only_tube] = tube_color
        colors[only_area] = area_color
        colors[both] = both_color

    if N > 0:
        recompute_colors()

    p = pv.Plotter(window_size=window_size, title=os.path.basename(starpath))
    p.set_background('white')

    try:
        extent = np.max(np.ptp(pts_arr_display, axis=0))
        if extent <= 0:
            extent = 1.0
    except Exception:
        extent = 1.0
    sphere_radius = max(extent * point_scale_ratio, 0.1)

    cloud = pv.PolyData(pts_arr_display)
    sphere = pv.Sphere(radius=float(sphere_radius), theta_resolution=16, phi_resolution=16)

    points_actor = None
    sel_name = 'selected_mesh'

    try:
        center = pts_arr_display.mean(axis=0)
        p.set_focus(center.tolist())
        p.reset_camera()
        try:
            p.camera_position = [
                (center[0], center[1], center[2] + extent * 2.5),
                (center[0], center[1], center[2]),
                (0, 1, 0),
            ]
        except Exception:
            pass
        print('Camera center:', center.tolist(), 'extent:', float(extent), 'sphere_radius:', float(sphere_radius))
    except Exception as e:
        print('Failed to set camera position (ignored):', e)

    picking_enabled = False

    def build_points_actor():
        nonlocal points_actor, cloud
        try:
            p.remove_actor('points_mesh')
        except Exception:
            pass

        cloud = pv.PolyData(pts_arr_display)
        try:
            cloud['colors'] = colors.astype(float)
        except Exception:
            pass

        try:
            glyphs = cloud.glyph(geom=sphere, scale=False)
            p.add_mesh(
                glyphs,
                scalars='colors',
                rgb=True,
                name='points_mesh',
                smooth_shading=False,
            )
            points_actor = 'points_mesh'
        except Exception:
            try:
                p.add_points(
                    cloud,
                    scalars='colors',
                    rgb=True,
                    render_points_as_spheres=True,
                    point_size=max(2, int(sphere_radius)),
                    name='points_mesh',
                )
                points_actor = 'points_mesh'
            except Exception:
                points_actor = None
        p.render()

    build_points_actor()

    def refresh_display():
        """Show selected points as larger yellow spheres on top of base points."""
        try:
            p.remove_actor(sel_name)
        except Exception:
            pass
        try:
            if current_selection.sum() > 0:
                sel_pts = pts_arr_display[current_selection]
                sel_pd = pv.PolyData(sel_pts)
                sel_sphere = pv.Sphere(
                    radius=float(sphere_radius * 1.6),
                    theta_resolution=12,
                    phi_resolution=12,
                )
                sel_glyphs = sel_pd.glyph(geom=sel_sphere, scale=False)
                p.add_mesh(sel_glyphs, color='yellow', name=sel_name)
        except Exception as e:
            print('Failed to refresh selection display:', e)
        p.render()

    def nearest_index(pt):
        if N == 0:
            return None
        d2 = np.sum((pts_arr_display - np.asarray(pt)) ** 2, axis=1)
        idx = int(np.argmin(d2))
        return idx

    def on_pick(point):
        try:
            idx = nearest_index(point)
        except Exception:
            idx = None
        if idx is None:
            print("No point picked")
            return
        current_selection[idx] = ~current_selection[idx]
        print(f"Point {idx} {'selected' if current_selection[idx] else 'deselected'}")
        refresh_display()

    current_rotation = np.array(initial_rotation, dtype=float)

    def euler_to_matrix(rx_deg, ry_deg, rz_deg):
        rx = np.deg2rad(rx_deg)
        ry = np.deg2rad(ry_deg)
        rz = np.deg2rad(rz_deg)
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(rx), -np.sin(rx)],
                       [0, np.sin(rx), np.cos(rx)]])
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)],
                       [0, 1, 0],
                       [-np.sin(ry), 0, np.cos(ry)]])
        Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                       [np.sin(rz), np.cos(rz), 0],
                       [0, 0, 1]])
        return Rz @ Ry @ Rx

    def apply_rotation_to_points(rx_deg, ry_deg, rz_deg):
        nonlocal pts_arr_display, current_rotation
        R = euler_to_matrix(rx_deg, ry_deg, rz_deg)
        center = base_pts.mean(axis=0)
        rotated = (base_pts - center) @ R.T + center
        pts_arr_display = rotated
        current_rotation = np.array([rx_deg, ry_deg, rz_deg], dtype=float)
        build_points_actor()
        refresh_display()

    def adjust_rotation(dx=0.0, dy=0.0, dz=0.0):
        new = current_rotation + np.array([dx, dy, dz], dtype=float)
        apply_rotation_to_points(new[0], new[1], new[2])

    def reset_rotation():
        apply_rotation_to_points(initial_rotation[0], initial_rotation[1], initial_rotation[2])

    try:
        if any(abs(v) > 1e-9 for v in initial_rotation):
            apply_rotation_to_points(initial_rotation[0], initial_rotation[1], initial_rotation[2])
    except Exception as e:
        print('Failed to apply initial rotation:', e)

    # ========== Lasso (observer-only) ==========
    lasso_enabled = False
    _lasso_obs_ids = {}
    _lasso_screen = []
    _lasso_line_name = 'lasso_line'

    def _point_in_poly(x, y, poly):
        inside = False
        n = len(poly)
        if n < 3:
            return False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
            if intersect:
                inside = not inside
            j = i
        return inside

    def _screen_to_world_points(screen_pts):
        ren = p.renderer
        try:
            cen = pts_arr_display.mean(axis=0).tolist()
            ren.SetWorldPoint(cen[0], cen[1], cen[2], 1.0)
            ren.WorldToDisplay()
            ref_z = ren.GetDisplayPoint()[2]
        except Exception:
            ref_z = 0.0
        world_pts = []
        for sx, sy in screen_pts:
            try:
                ren.SetDisplayPoint(float(sx), float(sy), float(ref_z))
                ren.DisplayToWorld()
                wp = ren.GetWorldPoint()
                if wp[3] != 0:
                    world_pts.append((wp[0] / wp[3], wp[1] / wp[3], wp[2] / wp[3]))
                else:
                    world_pts.append((wp[0], wp[1], wp[2]))
            except Exception:
                world_pts.append((0.0, 0.0, 0.0))
        return np.array(world_pts)

    def _update_lasso_visual():
        try:
            p.remove_actor(_lasso_line_name)
        except Exception:
            pass
        if len(_lasso_screen) < 2:
            p.render()
            return
        world_pts = _screen_to_world_points(_lasso_screen)
        try:
            if len(world_pts) >= 3:
                line = pv.Spline(world_pts, max(3, len(world_pts) * 2))
            else:
                line = pv.Line(world_pts[0], world_pts[-1])
            p.add_mesh(line, color='red', line_width=3, name=_lasso_line_name)
        except Exception:
            pass
        p.render()

    def _on_lasso_start(obj, event):
        nonlocal _lasso_screen
        _lasso_screen = []
        try:
            pos = obj.GetEventPosition()
            _lasso_screen.append((float(pos[0]), float(pos[1])))
        except Exception:
            pass
        _update_lasso_visual()
        try:
            if hasattr(obj, 'AbortFlagOn'):
                obj.AbortFlagOn()
            if hasattr(obj, 'SetAbortFlag'):
                obj.SetAbortFlag(1)
        except Exception:
            pass

    def _on_lasso_move(obj, event):
        nonlocal _lasso_screen
        try:
            pos = obj.GetEventPosition()
        except Exception:
            return
        if len(_lasso_screen) == 0 or (abs(float(pos[0]) - _lasso_screen[-1][0]) +
                                       abs(float(pos[1]) - _lasso_screen[-1][1]) > 2):
            _lasso_screen.append((float(pos[0]), float(pos[1])))
            _update_lasso_visual()
        try:
            if hasattr(obj, 'AbortFlagOn'):
                obj.AbortFlagOn()
            if hasattr(obj, 'SetAbortFlag'):
                obj.SetAbortFlag(1)
        except Exception:
            pass

    def _on_lasso_end(obj, event):
        nonlocal _lasso_screen
        try:
            pos = obj.GetEventPosition()
            _lasso_screen.append((float(pos[0]), float(pos[1])))
        except Exception:
            pass

        if len(_lasso_screen) < 3:
            print('Lasso too small; no points selected.')
        else:
            try:
                p.render()
            except Exception:
                pass

            ren = p.renderer
            poly = _lasso_screen[:]
            if poly[0] != poly[-1]:
                poly.append(poly[0])

            inside_mask = np.zeros(len(pts_arr_display), dtype=bool)

            for i, (xw, yw, zw) in enumerate(pts_arr_display):
                try:
                    ren.SetWorldPoint(float(xw), float(yw), float(zw), 1.0)
                    ren.WorldToDisplay()
                    disp = ren.GetDisplayPoint()
                    dx, dy = float(disp[0]), float(disp[1])
                except Exception:
                    continue
                try:
                    if _point_in_poly(dx, dy, poly):
                        inside_mask[i] = True
                except Exception:
                    continue

            cnt = int(inside_mask.sum())
            if cnt == 0:
                print('Lasso selection: no points in region')
            else:
                current_selection[inside_mask] = ~current_selection[inside_mask]
                print(f'Lasso selection: toggled selection for {cnt} points')
                refresh_display()

        try:
            p.remove_actor(_lasso_line_name)
        except Exception:
            pass
        _lasso_screen = []
        try:
            if hasattr(obj, 'AbortFlagOn'):
                obj.AbortFlagOn()
            if hasattr(obj, 'SetAbortFlag'):
                obj.SetAbortFlag(1)
        except Exception:
            pass

    def rect_callback(bounds):
        try:
            xmin, xmax, ymin, ymax, zmin, zmax = bounds
        except Exception:
            print('Rectangle callback bounds format unexpected:', bounds)
            return
        xmin, xmax = min(xmin, xmax), max(xmin, xmax)
        ymin, ymax = min(ymin, ymax), max(ymin, ymax)
        zmin, zmax = min(zmin, zmax), max(zmin, zmax)
        mask = (
            (pts_arr_display[:, 0] >= xmin) & (pts_arr_display[:, 0] <= xmax) &
            (pts_arr_display[:, 1] >= ymin) & (pts_arr_display[:, 1] <= ymax) &
            (pts_arr_display[:, 2] >= zmin) & (pts_arr_display[:, 2] <= zmax)
        )
        cnt = int(mask.sum())
        if cnt == 0:
            print('Box selection: no points in region')
            return
        current_selection[mask] = ~current_selection[mask]
        print(f'Box selection: toggled selection for {cnt} points')
        refresh_display()

    def toggle_lasso():
        nonlocal lasso_enabled, _lasso_obs_ids, _lasso_screen
        if not lasso_enabled:
            _lasso_screen = []
            vtk_iren = get_vtk_interactor(p)
            if vtk_iren is None:
                try:
                    widget = p.add_box_widget(callback=rect_callback, bounds=cloud.bounds, color='red')
                    _lasso_obs_ids = {'box': widget}
                    lasso_enabled = True
                    print('Could not obtain underlying interactor; fell back to box selection (press l to toggle).')
                except Exception as e:
                    print('Failed to enable lasso or box selection:', e)
                    _lasso_obs_ids = {}
                    lasso_enabled = False
                return

            try:
                if hasattr(vtk_iren, 'RemoveObservers'):
                    try:
                        vtk_iren.RemoveObservers("RightButtonPressEvent")
                        vtk_iren.RemoveObservers("RightButtonReleaseEvent")
                    except Exception:
                        pass
            except Exception:
                pass

            try:
                start_id = vtk_iren.AddObserver("RightButtonPressEvent", _on_lasso_start)
                move_id = vtk_iren.AddObserver("MouseMoveEvent", _on_lasso_move)
                end_id = vtk_iren.AddObserver("RightButtonReleaseEvent", _on_lasso_end)
                _lasso_obs_ids = {'start': start_id, 'move': move_id, 'end': end_id, '_iren_obj': vtk_iren}
                lasso_enabled = True
                print('Lasso selection (trail mode, draw with right mouse): enabled. Press l to toggle.')
            except Exception as e:
                try:
                    widget = p.add_box_widget(callback=rect_callback, bounds=cloud.bounds, color='red')
                    _lasso_obs_ids = {'box': widget}
                    lasso_enabled = True
                    print('Observer registration failed; fell back to box selection (press l to toggle).', e)
                except Exception as e2:
                    print('Failed to enable lasso:', e, e2)
                    _lasso_obs_ids = {}
                    lasso_enabled = False
        else:
            try:
                if '_iren_obj' in _lasso_obs_ids and _lasso_obs_ids.get('_iren_obj') is not None:
                    vtk_iren = _lasso_obs_ids.get('_iren_obj')
                    try:
                        if hasattr(vtk_iren, 'RemoveObserver'):
                            for key in ('start', 'move', 'end'):
                                obs_id = _lasso_obs_ids.get(key)
                                if obs_id is not None:
                                    vtk_iren.RemoveObserver(obs_id)
                    except Exception:
                        pass
                elif 'box' in _lasso_obs_ids:
                    widget = _lasso_obs_ids.get('box')
                    try:
                        p.remove_widget(widget)
                    except Exception:
                        pass
            except Exception:
                pass

            _lasso_obs_ids = {}
            lasso_enabled = False
            _lasso_screen = []
            try:
                p.remove_actor(_lasso_line_name)
            except Exception:
                pass
            print('Lasso selection: disabled')

    # ========== Point picking toggle ==========
    def toggle_picking():
        nonlocal picking_enabled
        if not picking_enabled:
            try:
                p.enable_point_picking(
                    callback=on_pick,
                    show_message=True,
                    color='yellow',
                    point_size=5,
                    use_mesh=True,
                )
            except Exception:
                try:
                    p.enable_point_picking(
                        callback=on_pick,
                        show_message=True,
                        color='yellow',
                        point_size=5,
                        use_mesh=False,
                    )
                except Exception:
                    print('Failed to enable point picking')
                    return
            picking_enabled = True
            print('Point picking: enabled (click to toggle selection)')
        else:
            try:
                p.disable_point_picking()
            except Exception:
                pass
            picking_enabled = False
            print('Point picking: disabled')

    # Key bindings and handlers
    def key_n():
        nonlocal next_tube_id
        idxs = np.nonzero(current_selection)[0]
        if idxs.size == 0:
            print("No points selected.")
            return
        old = tube_ids[idxs].copy()
        history.append((idxs.copy(), old))
        tube_ids[idxs] = next_tube_id
        print(f"Assigned TubeID {next_tube_id} to {idxs.size} points.")
        next_tube_id += 1
        current_selection[:] = False
        recompute_colors()
        build_points_actor()
        refresh_display()

    def key_u():
        idxs = np.nonzero(current_selection)[0]
        if idxs.size == 0:
            print("No points selected.")
            return
        old = tube_ids[idxs].copy()
        history.append((idxs.copy(), old))
        tube_ids[idxs] = -1
        print(f"Cleared TubeID for {idxs.size} points.")
        current_selection[:] = False
        recompute_colors()
        build_points_actor()
        refresh_display()

    def key_r():
        if not history:
            print("Nothing to undo (TubeID).")
            return
        idxs, old = history.pop()
        tube_ids[idxs] = old
        print(f"Undo TubeID for {len(idxs)} points.")
        recompute_colors()
        build_points_actor()
        refresh_display()

    # AreaID assign (M)
    def key_m():
        nonlocal next_area_id
        idxs = np.nonzero(current_selection)[0]
        if idxs.size == 0:
            print("No points selected for AreaID.")
            return
        old = area_ids[idxs].copy()
        area_history.append((idxs.copy(), old))
        area_ids[idxs] = next_area_id
        print(f"Assigned AreaID {next_area_id} to {idxs.size} points.")
        next_area_id += 1
        current_selection[:] = False
        recompute_colors()
        build_points_actor()
        refresh_display()

    # AreaID undo (T)
    def key_t():
        if not area_history:
            print("Nothing to undo (AreaID).")
            return
        idxs, old = area_history.pop()
        area_ids[idxs] = old
        print(f"Undo AreaID for {len(idxs)} points.")
        recompute_colors()
        build_points_actor()
        refresh_display()

    saved_once = False

    def key_s():
        nonlocal saved_once
        # save labeled star to unified path under out_dir
        df_out = df.copy()
        df_out[tube_col] = tube_ids
        df_out[area_col] = area_ids
        try:
            write_star_output(
                orig_obj,
                df_out,
                table_key,
                labeled_outpath,
                re3_mode=re3_mode,
                contain_starheader=contain_starheader,
                overwrite=overwrite or saved_once,
            )
            saved_once = True
            print(f"Saved labeled star to {labeled_outpath}")
        except Exception as e:
            print(f"Failed to write labeled star: {e}")

    def key_q():
        p.close()

    p.add_key_event('p', lambda: toggle_picking())
    p.add_key_event('l', lambda: toggle_lasso())
    p.add_key_event('1', lambda: adjust_rotation(dx=5.0))
    p.add_key_event('2', lambda: adjust_rotation(dy=5.0))
    p.add_key_event('3', lambda: adjust_rotation(dz=5.0))
    p.add_key_event('4', lambda: adjust_rotation(dx=-5.0))
    p.add_key_event('5', lambda: adjust_rotation(dy=-5.0))
    p.add_key_event('6', lambda: adjust_rotation(dz=-5.0))
    p.add_key_event('o', lambda: reset_rotation())
    p.add_key_event('n', lambda: key_n())
    p.add_key_event('u', lambda: key_u())
    p.add_key_event('r', lambda: key_r())
    p.add_key_event('m', lambda: key_m())
    p.add_key_event('t', lambda: key_t())
    p.add_key_event('s', lambda: key_s())
    p.add_key_event('q', lambda: key_q())

    help_text = (
        "Keys: p point picking | l lasso/box select | "
        "n new TubeID | u clear TubeID | r undo TubeID | "
        "m new AreaID | t undo AreaID | s save | q quit\n"
        "Rotate: 1 +5° X | 2 +5° Y | 3 +5° Z | 4 -5° X | 5 -5° Y | 6 -5° Z | o reset rotation\n"
        "Notes: Hold right mouse button to draw lasso; left mouse keeps default camera interaction; use mouse wheel to zoom.\n"
        "Colors: gray=unlabeled, blue=TubeID only, green=AreaID only, cyan=TubeID+AreaID."
    )
    p.add_text(help_text, position='upper_left', font_size=10, color='black', name='help')

    p.show(interactive=True)

    # Save after exit only when the session did not already save explicitly.
    if not saved_once:
        df[tube_col] = tube_ids
        df[area_col] = area_ids
        try:
            write_star_output(
                orig_obj,
                df,
                table_key,
                labeled_outpath,
                re3_mode=re3_mode,
                contain_starheader=contain_starheader,
                overwrite=overwrite,
            )
        except Exception as e:
            print('Failed to auto-save labeled star:', e)
        else:
            print('Auto-Saved labeled star to', labeled_outpath)
    else:
        print(f'Labels were already saved to {labeled_outpath}')

def _add_gui_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--input', '--input-dir', dest='input', required=True, help='input STAR file or directory of STAR files')
    parser.add_argument('--output-dir', help='output directory for batch mode')
    parser.add_argument('--output', help='explicit output STAR path for single-file mode')
    parser.add_argument('--re3-mode', type=int, choices=(0, 1), default=DEFAULT_RE3_MODE, help='1: prefer the particles block and rewrite it; 0: legacy single-table behaviour (default: %(default)s)')
    parser.add_argument('--preserve-star-header', action='store_true', help='keep the original multi-block STAR (for example optics + particles)')
    parser.add_argument('--no-continue', dest='continue_mode', action='store_false', help='reprocess files even when a labelled output already exists')
    parser.add_argument('--window-size', type=int, nargs=2, metavar=('W', 'H'), default=list(DEFAULT_WINDOW_SIZE), help='GUI window size in pixels (default: %(default)s)')
    parser.add_argument('--point-scale-ratio', type=float, default=DEFAULT_POINT_SCALE_RATIO, help='display sphere radius relative to the point-cloud extent (default: %(default)s)')
    parser.add_argument('--initial-rotation', type=float, nargs=3, metavar=('RX', 'RY', 'RZ'), default=list(DEFAULT_INITIAL_ROTATION), help='initial display rotation in degrees (default: %(default)s)')
    add_overwrite_argument(parser)
    add_validate_argument(parser)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description='STA-02: interactively label tube/area IDs in a 3D STAR table (PyVista GUI).',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_gui_arguments(parser)
    args = parser.parse_args(argv)

    try:
        files = iter_star_files(args.input)
    except (FileNotFoundError, StarContractError) as exc:
        parser.error(str(exc))

    if not files:
        print(f'No STAR files found in {args.input}')
        return 2

    if args.validate_only:
        total = 0
        try:
            for path in files:
                total += validate_file(path, re3_mode=args.re3_mode)
        except (StarContractError, ValueError) as exc:
            print(f'[error] {exc}')
            return 2
        print(f'[validate] {len(files)} file(s), {total} particle row(s); no output written')
        return 0

    single_input = os.path.isfile(args.input)
    if single_input and not args.output and not args.output_dir:
        parser.error('single-file input needs --output or --output-dir')
    if not single_input and not args.output_dir:
        parser.error('directory input needs --output-dir')

    if single_input:
        if args.output:
            planned_output = args.output
            out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.output))
        else:
            out_dir = args.output_dir
            planned_output = os.path.join(
                out_dir,
                os.path.splitext(os.path.basename(args.input))[0] + '_labeled.star',
            )
        try:
            validate_output_plan(
                inputs=files,
                per_file_outputs=[planned_output],
                overwrite=args.overwrite,
                allow_existing=True,
                context='STA-02',
            )
        except (OutputCollisionError, OutputExistsError) as exc:
            print(f'[error] {exc}')
            return 2
        try:
            run_on_file(
                args.input,
                out_dir,
                out_path=planned_output,
                re3_mode=args.re3_mode,
                contain_starheader=1 if args.preserve_star_header else 0,
                window_size=tuple(args.window_size),
                point_scale_ratio=args.point_scale_ratio,
                initial_rotation=tuple(args.initial_rotation),
                overwrite=args.overwrite,
            )
        except Exception as exc:
            print(f'[error] {args.input}: {exc}')
            return 2
        return 0

    # Batch mode: skip outputs that already exist, and never re-label them.
    candidates = [p for p in files if not p.name.endswith('_labeled.star')]
    planned_outputs = [
        os.path.join(args.output_dir, path.stem + '_labeled.star') for path in candidates
    ]
    try:
        validate_output_plan(
            inputs=files,
            per_file_outputs=planned_outputs,
            overwrite=args.overwrite,
            allow_existing=True,
            context='STA-02',
        )
    except (OutputCollisionError, OutputExistsError) as exc:
        print(f'[error] {exc}')
        return 2

    to_process = []
    skipped = 0
    for path, expected in zip(candidates, planned_outputs):
        if args.continue_mode and os.path.exists(expected):
            skipped += 1
            continue
        to_process.append(path)
    print(
        f'Continue mode={"on" if args.continue_mode else "off"}: '
        f'{len(to_process)} file(s) to process, {skipped} file(s) skipped (already labelled)'
    )
    if not to_process:
        print('No unprocessed files found.')
        return 0

    failed = 0
    for path in to_process:
        try:
            run_on_file(
                str(path),
                args.output_dir,
                re3_mode=args.re3_mode,
                contain_starheader=1 if args.preserve_star_header else 0,
                window_size=tuple(args.window_size),
                point_scale_ratio=args.point_scale_ratio,
                initial_rotation=tuple(args.initial_rotation),
                overwrite=args.overwrite,
            )
        except Exception as exc:
            failed += 1
            print(f'[error] {path}: {exc}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
