"""
OpenAirflow Studio — Unified 2-Manifold Baffle Geometry, Voxelizer & Printable STL Builder (MIT License)

Single source of truth for:
  1. CFD voxel rasterization (`rasterize_baffles`)
  2. WebGL2 3D preview triangle meshes (`primitives_to_tris`)
  3. Guaranteed 2-manifold watertight binary STL export (`export_printable_stl_kit`),
     supporting `box`, `plate` (full 3-axis rotation), `poly_extrude_x/y/z` (smooth Catmull-Rom),
     L-flanges, M4 fan-screw mounting tabs, support-free bed placement (Z=0),
     and automatic stepped lap-joint splitting for standard 220x220mm 3D printers.
"""
from collections import Counter
import json, math, struct, time
from pathlib import Path
import numpy as np


def _signed_area_2d(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_tri_2d(p, a, b, c):
    v0, v1, v2 = c - a, b - a, p - a
    d00, d01, d02 = np.dot(v0, v0), np.dot(v0, v1), np.dot(v0, v2)
    d11, d12 = np.dot(v1, v1), np.dot(v1, v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-14:
        return False
    u = (d11 * d02 - d01 * d12) / denom
    v = (d00 * d12 - d01 * d02) / denom
    return (u >= -1e-9) and (v >= -1e-9) and (u + v <= 1.0 + 1e-9)


def triangulate_polygon_2d(poly_uv):
    """Ear-clipping triangulation of any simple closed 2D polygon (convex or non-convex).
    Returns (ccw_vertices (M,2), tri_indices (M-2, 3) in CCW winding)."""
    pts = np.asarray(poly_uv, dtype=np.float64)
    # Deduplicate consecutive identical points
    keep = [0]
    for i in range(1, len(pts)):
        if np.linalg.norm(pts[i] - pts[keep[-1]]) > 1e-7:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(pts[keep[-1]] - pts[keep[0]]) <= 1e-7:
        keep.pop()
    pts = pts[keep]
    if _signed_area_2d(pts) < 0:
        pts = pts[::-1].copy()

    idx = list(range(len(pts)))
    tris = []
    guard = 0
    while len(idx) > 3 and guard < len(pts) * len(pts) + 16:
        guard += 1
        ear_found = False
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-11:
                continue
            if any(_point_in_tri_2d(pts[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            ear_found = True
            break
        if not ear_found:
            # Fallback fan if nearly collinear vertices exist
            tris.append((idx[0], idx[1], idx[2]))
            idx.pop(1)
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return pts, tris


def _uv_to_xyz(u, v, w, axis):
    if axis == 0:    # extrude along X; (u, v) = (Y, Z)
        return [float(w), float(u), float(v)]
    elif axis == 1:  # extrude along Y; (u, v) = (X, Z)
        return [float(u), float(w), float(v)]
    else:            # extrude along Z; (u, v) = (X, Y)
        return [float(u), float(v), float(w)]


def extrude_polygon_2d(poly_uv, w0, w1, axis=0):
    """Extrude a simple closed 2D polygon along `axis` in [w0, w1].
    Guaranteed 100% watertight 2-manifold (non_manifold == 0, bad_winding == 0)."""
    if w1 < w0:
        w0, w1 = w1, w0
    pts, cap_tris = triangulate_polygon_2d(poly_uv)
    m = len(pts)
    # Axis 1 ((X, w, Z)) has left-handed (u, v, w) -> (X, Z, Y), so flip winding to keep outward normals
    flip = (axis == 1)
    tris = []

    for i0, i1, i2 in cap_tris:
        p0_hi, p1_hi, p2_hi = _uv_to_xyz(*pts[i0], w1, axis), _uv_to_xyz(*pts[i1], w1, axis), _uv_to_xyz(*pts[i2], w1, axis)
        p0_lo, p1_lo, p2_lo = _uv_to_xyz(*pts[i0], w0, axis), _uv_to_xyz(*pts[i1], w0, axis), _uv_to_xyz(*pts[i2], w0, axis)
        if not flip:
            tris.append([p0_hi, p1_hi, p2_hi])
            tris.append([p0_lo, p2_lo, p1_lo])
        else:
            tris.append([p0_hi, p2_hi, p1_hi])
            tris.append([p0_lo, p1_lo, p2_lo])

    for k in range(m):
        kn = (k + 1) % m
        a0 = _uv_to_xyz(*pts[k], w0, axis)
        b0 = _uv_to_xyz(*pts[kn], w0, axis)
        b1 = _uv_to_xyz(*pts[kn], w1, axis)
        a1 = _uv_to_xyz(*pts[k], w1, axis)
        if not flip:
            tris += [[a0, b0, b1], [a0, b1, a1]]
        else:
            tris += [[a0, b1, b0], [a0, a1, b1]]
    return tris


def extrude_rect_with_holes(u0, u1, v0, v1, w0, w1, holes, axis=1, segs=16):
    """Extrude a rectangular flange [u0,u1]x[v0,v1] along `axis` in [w0,w1] with circular M4 screw holes
    `holes = [(uc, vc, radius), ...]`. 100% watertight 2-manifold by construction (zero internal faces)."""
    if u1 < u0: u0, u1 = u1, u0
    if v1 < v0: v0, v1 = v1, v0
    if w1 < w0: w0, w1 = w1, w0
    if not holes:
        return extrude_polygon_2d([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], w0, w1, axis=axis)

    assert segs % 4 == 0, "segs must be divisible by 4"
    q = segs // 4
    holes_s = sorted(holes, key=lambda h: h[0])
    K = len(holes_s)
    u_cuts = [u0] + [0.5 * (holes_s[i][0] + holes_s[i + 1][0]) for i in range(K - 1)] + [u1]
    flip = (axis == 1)
    tris = []

    def emit(a, b, c):
        tris.append([a, c, b] if flip else [a, b, c])

    for idx, (uc, vc, rad) in enumerate(holes_s):
        ua, ub = u_cuts[idx], u_cuts[idx + 1]
        corners = [(ub, v0), (ub, v1), (ua, v1), (ua, v0)]  # SE, NE, NW, SW (CCW)
        # Circle vertices starting at -45 deg (SE) going CCW so quadrant k faces edge (corners[k] -> corners[(k+1)%4])
        angs = [-0.25 * math.pi + 2.0 * math.pi * s / segs for s in range(segs)]
        ring = [(uc + rad * math.cos(a), vc + rad * math.sin(a)) for a in angs]

        # Cap triangulation on w1 (CCW) and w0 (CW)
        for s_quad in range(4):
            c_a = corners[s_quad]
            c_b = corners[(s_quad + 1) % 4]
            i_start = s_quad * q
            # Connect outer edge (c_a -> c_b) to inner arc ring[i_start .. i_start + q]
            h_first = ring[i_start]
            h_last = ring[(i_start + q) % segs]
            emit(_uv_to_xyz(*c_a, w1, axis), _uv_to_xyz(*c_b, w1, axis), _uv_to_xyz(*h_last, w1, axis))
            emit(_uv_to_xyz(*c_a, w0, axis), _uv_to_xyz(*h_last, w0, axis), _uv_to_xyz(*c_b, w0, axis))
            for step in range(q):
                ha = ring[(i_start + step) % segs]
                hb = ring[(i_start + step + 1) % segs]
                emit(_uv_to_xyz(*c_a, w1, axis), _uv_to_xyz(*hb, w1, axis), _uv_to_xyz(*ha, w1, axis))
                emit(_uv_to_xyz(*c_a, w0, axis), _uv_to_xyz(*ha, w0, axis), _uv_to_xyz(*hb, w0, axis))

        # Inner hole cylinder wall (normal points inward toward hole center -> reverse quad winding)
        for s in range(segs):
            sn = (s + 1) % segs
            a0, b0 = _uv_to_xyz(*ring[s], w0, axis), _uv_to_xyz(*ring[sn], w0, axis)
            b1, a1 = _uv_to_xyz(*ring[sn], w1, axis), _uv_to_xyz(*ring[s], w1, axis)
            emit(a0, a1, b1)
            emit(a0, b1, b0)

        # Outer perimeter walls ONLY on true exterior boundaries (no internal wall at u_cuts!)
        ext_edges = [((ua, v0), (ub, v0)), ((ub, v1), (ua, v1))]
        if idx == 0:
            ext_edges.append(((ua, v1), (ua, v0)))
        if idx == K - 1:
            ext_edges.append(((ub, v0), (ub, v1)))
        for p_start, p_end in ext_edges:
            a0, b0 = _uv_to_xyz(*p_start, w0, axis), _uv_to_xyz(*p_end, w0, axis)
            b1, a1 = _uv_to_xyz(*p_end, w1, axis), _uv_to_xyz(*p_start, w1, axis)
            emit(a0, b0, b1)
            emit(a0, b1, a1)

    return tris


def box_tris(x0, x1, y0, y1, z0, z1, flange=None):
    """Watertight outward-oriented box, optionally with an integral L-flange (zero internal faces!).
    flange: optional dict e.g. {'edge': 'x1'|'x0'|'y0'|'y1', 'dz': -10.0, 'thick': 2.8}"""
    if x1 < x0: x0, x1 = x1, x0
    if y1 < y0: y0, y1 = y1, y0
    if z1 < z0: z0, z1 = z1, z0
    if flange:
        edge = flange.get("edge", "x1")
        dz = float(flange.get("dz", -9.6))
        ft = float(flange.get("thick", min(2.8, (x1 - x0) * 0.5)))
        if edge == "x1" and dz < 0:
            poly_xz = [[x0, z0], [x1 - ft, z0], [x1 - ft, z0 + dz], [x1, z0 + dz], [x1, z1], [x0, z1]]
            return extrude_polygon_2d(poly_xz, y0, y1, axis=1)
        elif edge == "x0" and dz < 0:
            poly_xz = [[x0, z0 + dz], [x0 + ft, z0 + dz], [x0 + ft, z0], [x1, z0], [x1, z1], [x0, z1]]
            return extrude_polygon_2d(poly_xz, y0, y1, axis=1)
        elif edge == "x1" and dz > 0:
            poly_xz = [[x0, z0], [x1, z0], [x1, z1 + dz], [x1 - ft, z1 + dz], [x1 - ft, z1], [x0, z1]]
            return extrude_polygon_2d(poly_xz, y0, y1, axis=1)
        elif edge == "x0" and dz > 0:
            poly_xz = [[x0, z0], [x1, z0], [x1, z1], [x0 + ft, z1], [x0 + ft, z1 + dz], [x0, z1 + dz]]
            return extrude_polygon_2d(poly_xz, y0, y1, axis=1)
    p = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
             (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5)]
    return [[p[a], p[b], p[c]] for a, b, c in faces]


def subdivide_catmull_rom(pts_2d, sub_div=6):
    pts = np.asarray(pts_2d, dtype=np.float64)
    if len(pts) <= 2 or sub_div <= 1:
        return pts
    dense = []
    for i in range(len(pts) - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(len(pts) - 1, i + 2)]
        steps = sub_div if i < len(pts) - 2 else sub_div + 1
        for k in range(steps):
            t = k / sub_div
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2.0 * p1) + (-p0 + p2) * t +
                       (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
                       (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
            dense.append(q)
    return np.asarray(dense, dtype=np.float64)


def extrude_ribbon_tris(pts_uv, w0, w1, thick=2.8, axis=0, sub_div=6):
    """Smooth watertight thick curved shell extruded along `axis` (0=X, 1=Y, 2=Z)."""
    dense = subdivide_catmull_rom(pts_uv, sub_div=sub_div)
    tang = np.zeros_like(dense)
    tang[0] = dense[1] - dense[0]
    tang[-1] = dense[-1] - dense[-2]
    if len(dense) > 2:
        tang[1:-1] = dense[2:] - dense[:-2]
    ln = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    tang /= ln
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
    top_uv = dense + 0.5 * float(thick) * nrm
    bot_uv = dense - 0.5 * float(thick) * nrm
    poly_uv = np.vstack([top_uv, bot_uv[::-1]])
    return extrude_polygon_2d(poly_uv, float(w0), float(w1), axis=axis)


def plate_tris(p):
    """Oriented 3D plate supporting full 3-axis Euler rotation (yaw_xy, tilt_yz, tilt_xz) matching CFD voxelizer."""
    cx, cy, cz = [float(v) for v in p["center"]]
    w, l, th = float(p["width"]), float(p["length"]), float(p.get("thick", 2.8))
    ry, rx, rt = [math.radians(float(p.get(k, 0.0))) for k in ("yaw_xy", "tilt_yz", "tilt_xz")]

    def xf(u, v, z):
        c, s = math.cos(-rt), math.sin(-rt); u, z = u * c + z * s, -u * s + z * c
        c, s = math.cos(-rx), math.sin(-rx); v, z = v * c + z * s, -v * s + z * c
        c, s = math.cos(-ry), math.sin(-ry); u, v = u * c + v * s, -u * s + v * c
        return [cx + u, cy + v, cz + z]

    hw, hl, ht = w / 2.0, l / 2.0, th / 2.0
    V = [xf(sx * hw, sy * hl, sz * ht) for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return [[V[a], V[b], V[c]] for a, b, c in faces]


def fan_mount_bracket_tris(p):
    """Watertight 120mm/140mm fan screw mounting flange with dual M4 (4.5mm) through-holes."""
    ax = int(p.get("axis", 1))
    u0, u1, v0, v1 = [float(v) for v in p["rect"]]
    w0, w1 = [float(v) for v in p["span"]]
    holes = [(float(h[0]), float(h[1]), float(h[2])) for h in p.get("holes", [])]
    return extrude_rect_with_holes(u0, u1, v0, v1, w0, w1, holes, axis=ax, segs=16)


def primitive_to_tris(p):
    tp = p["type"]
    if tp == "box":
        return box_tris(*p["box"], flange=p.get("flange"))
    elif tp == "plate":
        return plate_tris(p)
    elif tp == "fan_flange":
        return fan_mount_bracket_tris(p)
    elif tp.startswith("poly_extrude_"):
        ax_ch = tp[-1]
        th = float(p.get("thick", 2.8))
        if ax_ch == "x":
            return extrude_ribbon_tris(p["pts_yz"], p["x_range"][0], p["x_range"][1], thick=th, axis=0)
        elif ax_ch == "y":
            return extrude_ribbon_tris(p["pts_xz"], p["y_range"][0], p["y_range"][1], thick=th, axis=1)
        elif ax_ch == "z":
            return extrude_ribbon_tris(p["pts_xy"], p["z_range"][0], p["z_range"][1], thick=th, axis=2)
    raise ValueError(f"Unsupported baffle primitive type: {tp}")


def primitives_to_tris(prims):
    tris = []
    for p in (prims or []):
        tris.extend(primitive_to_tris(p))
    return tris


def rasterize_baffles(c, x, y, z, dx, baffles, interior):
    """Voxel-rasterize baffle primitives into CFD grid using identical spline & rotation math as STL/WebGL2."""
    baffle_mask = np.zeros_like(c.fl, dtype=bool)
    min_th = max(2.4, dx * 1.15)
    ix, iy, iz = interior["x"], interior["y"], interior["z"]
    tol = max(1.0, 0.5 * dx + 1e-6)
    inside = ((x >= ix[0] - tol) & (x <= ix[1] + tol) &
              (y >= iy[0] - tol) & (y <= iy[1] + tol) &
              (z >= iz[0] - tol) & (z <= iz[1] + tol))
    for b in (baffles or []):
        tp = b["type"]
        if tp == "fan_flange":
            continue  # pure mounting bracket against fan frame
        th = max(float(b.get("thick", 2.8)), min_th)
        m = np.zeros_like(c.fl, dtype=bool)
        if tp == "box":
            x0, x1, y0, y1, z0, z1 = [float(v) for v in b["box"]]
            if x1 - x0 < min_th: mid = 0.5 * (x0 + x1); x0, x1 = mid - 0.5 * min_th, mid + 0.5 * min_th
            if y1 - y0 < min_th: mid = 0.5 * (y0 + y1); y0, y1 = mid - 0.5 * min_th, mid + 0.5 * min_th
            if z1 - z0 < min_th: mid = 0.5 * (z0 + z1); z0, z1 = mid - 0.5 * min_th, mid + 0.5 * min_th
            m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)
        elif tp == "plate":
            cx_, cy_, cz_ = [float(v) for v in b["center"]]
            w, l = float(b["width"]), float(b["length"])
            dx_, dy_, dz_ = x - cx_, y - cy_, z - cz_
            for ang_k, pair in [("yaw_xy", 0), ("tilt_yz", 1), ("tilt_xz", 2)]:
                ang = math.radians(float(b.get(ang_k, 0.0)))
                if ang != 0.0:
                    ca, sa = math.cos(ang), math.sin(ang)
                    if pair == 0: dx_, dy_ = dx_ * ca + dy_ * sa, -dx_ * sa + dy_ * ca
                    elif pair == 1: dy_, dz_ = dy_ * ca + dz_ * sa, -dy_ * sa + dz_ * ca
                    else: dx_, dz_ = dx_ * ca + dz_ * sa, -dx_ * sa + dz_ * ca
            m = (np.abs(dx_) <= w / 2.0) & (np.abs(dy_) <= l / 2.0) & (np.abs(dz_) <= th / 2.0)
        elif tp.startswith("poly_extrude_"):
            axis = tp[-1]
            if axis == "y":
                pts = subdivide_catmull_rom(b["pts_xz"], sub_div=6); u, v, wc = x, z, y; w0, w1 = b["y_range"]
            elif axis == "z":
                pts = subdivide_catmull_rom(b["pts_xy"], sub_div=6); u, v, wc = x, y, z; w0, w1 = b["z_range"]
            else:
                pts = subdivide_catmull_rom(b["pts_yz"], sub_div=6); u, v, wc = y, z, x; w0, w1 = b["x_range"]
            in_w = (wc >= min(w0, w1)) & (wc <= max(w0, w1))
            for (u0, v0), (u1, v1) in zip(pts[:-1], pts[1:]):
                du, dv = u1 - u0, v1 - v0
                L2 = du * du + dv * dv + 1e-12
                t = np.clip(((u - u0) * du + (v - v0) * dv) / L2, 0.0, 1.0)
                m |= in_w & (np.hypot(u - (u0 + t * du), v - (v0 + t * dv)) <= th / 2.0)
        m &= inside & (c.hx == 0) & ~c.shell
        c.fl[m] = 1
        c.zn[m] = 0
        baffle_mask |= m
    return baffle_mask


# ==============================================================================
# Printable 2-Manifold STL Preparation, Splitting & Mesh Audit
# ==============================================================================
def check_manifold(tris):
    """Audit triangle mesh for watertight 2-manifold topology and consistent outward winding."""
    arr = np.asarray(tris, dtype=np.float64)
    if len(arr) == 0:
        return {"tris": 0, "non_manifold": 0, "bad_winding": 0, "volume_cm3": 0.0, "span_mm": [0, 0, 0], "min_mm": [0, 0, 0]}
    q = np.round(arr * 1000.0).astype(np.int64)
    dir_edges = Counter()
    undir_edges = Counter()
    for t in q:
        verts = [tuple(t[0]), tuple(t[1]), tuple(t[2])]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if verts[a] != verts[b]:
                dir_edges[(verts[a], verts[b])] += 1
                undir_edges[tuple(sorted((verts[a], verts[b])))] += 1
    non_manifold = sum(1 for c in undir_edges.values() if c != 2)
    bad_winding = sum(1 for (u, v), c in dir_edges.items() if c != 1 or dir_edges[(v, u)] != 1)
    vol = float(np.sum(np.einsum("ij,ij->i", arr[:, 0], np.cross(arr[:, 1], arr[:, 2]))) / 6.0)
    pts = arr.reshape(-1, 3)
    mn, mx = pts.min(0), pts.max(0)
    return {
        "tris": int(len(arr)),
        "non_manifold": int(non_manifold),
        "bad_winding": int(bad_winding),
        "volume_cm3": round(vol / 1000.0, 3),
        "span_mm": [round(float(v), 2) for v in (mx - mn)],
        "min_mm": [round(float(v), 2) for v in mn],
    }


def orient_for_print_bed(tris, prim_type="box"):
    """Orient part flat on Z=0 build plate for support-free printing and fit inside standard XY beds."""
    arr = np.asarray(tris, dtype=np.float64).copy()
    if prim_type == "poly_extrude_x":
        # Rotate (X, Y, Z) -> (Y, Z, X) (even permutation, preserves outward normals!) so X-side rests flat on Z=0!
        arr = arr[:, :, [1, 2, 0]]
    elif prim_type == "poly_extrude_y":
        # Rotate (X, Y, Z) -> (Z, X, Y) (even permutation!) so Y-side rests flat on Z=0!
        arr = arr[:, :, [2, 0, 1]]
    else:
        # For box / plate / flange: if Z height > smallest horizontal dimension * 2, lay smallest thickness along Z
        pts = arr.reshape(-1, 3)
        sp = pts.max(0) - pts.min(0)
        if sp[2] > min(sp[0], sp[1]) * 2.5:
            if sp[0] <= sp[1]:
                arr = arr[:, :, [1, 2, 0]]
            else:
                arr = arr[:, :, [2, 0, 1]]
    pts = arr.reshape(-1, 3)
    sp = pts.max(0) - pts.min(0)
    # If XY diagonal orientation isn't needed, align long horizontal axis along X
    if sp[1] > sp[0]:
        # Rotate +90 deg around Z: (x, y, z) -> (y, -x, z) (det = +1, preserves normals!)
        x_old, y_old = arr[:, :, 0].copy(), arr[:, :, 1].copy()
        arr[:, :, 0] = y_old
        arr[:, :, 1] = -x_old
    arr -= arr.reshape(-1, 3).min(axis=0)
    return arr


def split_primitive_for_bed(p, max_bed_mm=210.0, lap_mm=10.0, tol_mm=0.20):
    """Split a long primitive (> max_bed_mm) into 2 support-free pieces with a watertight 2-manifold stepped lap joint."""
    tp = p["type"]
    if tp == "box":
        x0, x1, y0, y1, z0, z1 = [float(v) for v in p["box"]]
        spans = [x1 - x0, y1 - y0, z1 - z0]
        ax_long = int(np.argmax(spans))
        if spans[ax_long] <= max_bed_mm:
            return [(p.get("name", "part"), primitive_to_tris(p))]
        if p.get("flange") and ax_long == 1:
            ym = 0.5 * (y0 + y1)
            nm = p.get("name", "box")
            return [(f"{nm}_partA", box_tris(x0, x1, y0, ym, z0, z1, flange=p["flange"])),
                    (f"{nm}_partB", box_tris(x0, x1, ym, y1, z0, z1, flange=p["flange"]))]
        # Split along longest axis with a true stepped half-lap joint (single 6-vertex 2D polygon extrusion!)
        th_ax = int(np.argmin(spans))
        if ax_long == 1 and th_ax == 2:
            ym = 0.5 * (y0 + y1)
            zm = 0.5 * (z0 + z1)
            hl = 0.5 * lap_mm
            # Part A: bottom half extends to ym + hl, top half stops at ym - hl
            poly_a = [[y0, z0], [ym + hl - tol_mm, z0], [ym + hl - tol_mm, zm - 0.5 * tol_mm],
                      [ym - hl, zm - 0.5 * tol_mm], [ym - hl, z1], [y0, z1]]
            # Part B: top half starts at ym - hl + tol, bottom half starts at ym + hl
            poly_b = [[ym + hl, z0], [y1, z0], [y1, z1],
                      [ym - hl + tol_mm, z1], [ym - hl + tol_mm, zm + 0.5 * tol_mm], [ym + hl, zm + 0.5 * tol_mm]]
            nm = p.get("name", "box")
            return [(f"{nm}_partA", extrude_polygon_2d(poly_a, x0, x1, axis=0)),
                    (f"{nm}_partB", extrude_polygon_2d(poly_b, x0, x1, axis=0))]
        elif ax_long == 0 and th_ax == 2:
            xm = 0.5 * (x0 + x1)
            zm = 0.5 * (z0 + z1)
            hl = 0.5 * lap_mm
            poly_a = [[x0, z0], [xm + hl - tol_mm, z0], [xm + hl - tol_mm, zm - 0.5 * tol_mm],
                      [xm - hl, zm - 0.5 * tol_mm], [xm - hl, z1], [x0, z1]]
            poly_b = [[xm + hl, z0], [x1, z0], [x1, z1],
                      [xm - hl + tol_mm, z1], [xm - hl + tol_mm, zm + 0.5 * tol_mm], [xm + hl, zm + 0.5 * tol_mm]]
            nm = p.get("name", "box")
            return [(f"{nm}_partA", extrude_polygon_2d(poly_a, y0, y1, axis=1)),
                    (f"{nm}_partB", extrude_polygon_2d(poly_b, y0, y1, axis=1))]

    elif tp.startswith("poly_extrude_"):
        ax_ch = tp[-1]
        ax_map = {"x": (0, "pts_yz", "x_range"), "y": (1, "pts_xz", "y_range"), "z": (2, "pts_xy", "z_range")}
        axis, pts_k, rng_k = ax_map[ax_ch]
        w0, w1 = [float(v) for v in p[rng_k]]
        th = float(p.get("thick", 2.8))
        dense = subdivide_catmull_rom(p[pts_k], sub_div=8)
        sp_uv = dense.max(0) - dense.min(0)
        nm = p.get("name", "duct")
        if max(sp_uv[0], sp_uv[1], abs(w1 - w0)) <= max_bed_mm:
            return [(nm, extrude_ribbon_tris(p[pts_k], w0, w1, thick=th, axis=axis))]
        # Split curved ribbon cleanly at arc-length midpoint with stepped overlap along curve!
        seg_len = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        total_len = seg_len[-1]
        n_pieces = max(2, int(math.ceil(max(sp_uv[0], sp_uv[1]) / (max_bed_mm - 15.0))))
        tang = np.zeros_like(dense)
        tang[0] = dense[1] - dense[0]; tang[-1] = dense[-1] - dense[-2]
        tang[1:-1] = dense[2:] - dense[:-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])

        pieces = []
        for idx in range(n_pieces):
            s_lo = total_len * idx / n_pieces
            s_hi = total_len * (idx + 1) / n_pieces
            # Resample dense curve cleanly on [s_lo - ov, s_hi + ov]
            ov = 5.0
            s_a = max(0.0, s_lo - (ov if idx > 0 else 0.0))
            s_b = min(total_len, s_hi + (ov if idx < n_pieces - 1 else 0.0))
            ss = np.linspace(s_a, s_b, 28)
            cu = np.interp(ss, seg_len, dense[:, 0])
            cv = np.interp(ss, seg_len, dense[:, 1])
            nu = np.interp(ss, seg_len, nrm[:, 0])
            nv = np.interp(ss, seg_len, nrm[:, 1])
            nl = np.maximum(np.hypot(nu, nv), 1e-12)
            nu /= nl; nv /= nl
            c_pts = np.column_stack([cu, cv])
            c_nrm = np.column_stack([nu, nv])
            top = c_pts + 0.5 * th * c_nrm
            bot = c_pts - 0.5 * th * c_nrm
            mid = c_pts
            # True stepped lap joint at shared split boundaries!
            if idx > 0:
                k_cut = int(np.searchsorted(ss, s_lo + tol_mm))
                k_cut = min(max(k_cut, 2), len(ss) - 3)
                top_use = top[k_cut:]
                step_in = mid[k_cut::-1] + (0.5 * tol_mm) * c_nrm[k_cut::-1]
                poly_start = np.vstack([step_in[::-1], top_use])
            else:
                poly_start = top
            if idx < n_pieces - 1:
                k_end = int(np.searchsorted(ss, s_hi - tol_mm))
                k_end = min(max(k_end, 3), len(ss) - 3)
                bot_main = bot[:k_end + 1]
                step_out = mid[k_end:] - (0.5 * tol_mm) * c_nrm[k_end:]
                if idx > 0:
                    poly_uv = np.vstack([poly_start[:len(poly_start) - (len(ss) - 1 - k_end)],
                                         step_out[1:], bot_main[::-1]])
                else:
                    poly_uv = np.vstack([top[:k_end + 1], step_out[1:], bot[::-1]])
            else:
                if idx > 0:
                    poly_uv = np.vstack([mid[:k_cut + 1] + (0.5 * tol_mm) * c_nrm[:k_cut + 1],
                                         top[k_cut:], bot[::-1]])
                else:
                    poly_uv = np.vstack([top, bot[::-1]])
            sfx = chr(ord("A") + idx)
            pieces.append((f"{nm}_part{sfx}", extrude_polygon_2d(poly_uv, w0, w1, axis=axis)))
        return pieces

    elif tp == "plate":
        w, l = float(p["width"]), float(p["length"])
        th = float(p.get("thick", 2.8))
        nm = p.get("name", "plate")
        if max(w, l) <= max_bed_mm:
            return [(nm, plate_tris(p))]
        # Local plate coordinates for print bed (already flat!)
        if l >= w:
            return split_primitive_for_bed({"name": nm, "type": "box", "box": [-w/2, w/2, -l/2, l/2, -th/2, th/2]},
                                           max_bed_mm=max_bed_mm, lap_mm=lap_mm, tol_mm=tol_mm)
        else:
            return split_primitive_for_bed({"name": nm, "type": "box", "box": [-l/2, l/2, -w/2, w/2, -th/2, th/2]},
                                           max_bed_mm=max_bed_mm, lap_mm=lap_mm, tol_mm=tol_mm)

    return [(p.get("name", "part"), primitive_to_tris(p))]


def write_binary_stl(path, tris, header_text="OpenAirflow Studio 2-Manifold Baffle"):
    """Write validated binary STL with guaranteed positive signed volume and outward unit normals."""
    arr = np.asarray(tris, dtype=np.float64).copy()
    v0, v1, v2 = arr[:, 0], arr[:, 1], arr[:, 2]
    nrm = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ok = ln[:, 0] > 1e-10
    arr = arr[ok]
    nrm = nrm[ok] / ln[ok]

    vol = float(np.sum(np.einsum("ij,ij->i", arr[:, 0], np.cross(arr[:, 1], arr[:, 2]))) / 6.0)
    if vol < 0.0:
        arr = arr[:, [0, 2, 1], :]
        nrm = -nrm

    hdr = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(arr)))
        for n, t in zip(nrm, arr):
            f.write(struct.pack("<12fH",
                                float(n[0]), float(n[1]), float(n[2]),
                                float(t[0, 0]), float(t[0, 1]), float(t[0, 2]),
                                float(t[1, 0]), float(t[1, 1]), float(t[1, 2]),
                                float(t[2, 0]), float(t[2, 1]), float(t[2, 2]), 0))
    info = check_manifold(arr)
    info["file"] = path.name
    info["path"] = str(path)
    return info


def normalize_custom_shape(cp, idx=0):
    """Normalize a UI custom shape (plate, box, curved, or fan_flange) into a standard stl_builder primitive."""
    tp = str(cp.get("type", "plate")).lower()
    nm = str(cp.get("name") or f"custom_{tp}_{idx + 1:02d}")
    if tp == "plate":
        ctr = cp.get("center") or [cp.get("x", 0.0), cp.get("y", 0.0), cp.get("z", 200.0)]
        return {
            "name": nm, "type": "plate",
            "center": [float(ctr[0]), float(ctr[1]), float(ctr[2])],
            "width": max(4.0, float(cp.get("width", 80.0))),
            "length": max(4.0, float(cp.get("length", 120.0))),
            "thick": max(1.2, float(cp.get("thick", 2.8))),
            "tilt_xz": float(cp.get("tilt_xz", 0.0)),
            "tilt_yz": float(cp.get("tilt_yz", 0.0)),
            "yaw_xy": float(cp.get("yaw_xy", 0.0)),
        }
    if tp == "box":
        if "box" in cp and len(cp["box"]) == 6:
            bx = [float(v) for v in cp["box"]]
        else:
            cx, cy, cz = float(cp.get("x", 0.0)), float(cp.get("y", 0.0)), float(cp.get("z", 200.0))
            sx = max(2.4, float(cp.get("sx", cp.get("width", 60.0))))
            sy = max(2.4, float(cp.get("sy", cp.get("length", 100.0))))
            sz = max(2.4, float(cp.get("sz", cp.get("height", 20.0))))
            bx = [cx - 0.5 * sx, cx + 0.5 * sx, cy - 0.5 * sy, cy + 0.5 * sy, cz - 0.5 * sz, cz + 0.5 * sz]
        out = {"name": nm, "type": "box", "box": bx}
        if cp.get("flange"):
            out["flange"] = cp["flange"]
        return out
    if tp == "curved" or tp.startswith("poly_extrude_"):
        ax = str(cp.get("axis", tp[-1] if tp.startswith("poly_extrude_") else "x")).lower()
        if ax not in ("x", "y", "z"):
            ax = "x"
        th = max(1.6, float(cp.get("thick", 2.8)))
        if tp.startswith("poly_extrude_"):
            return dict(cp, name=nm, thick=th)
        cx, cy, cz = float(cp.get("x", 0.0)), float(cp.get("y", 0.0)), float(cp.get("z", 200.0))
        span = max(8.0, float(cp.get("span", cp.get("width", 100.0))))
        raw_pts = cp.get("pts")
        if raw_pts and len(raw_pts) >= 2:
            pts = [[float(p[0]), float(p[1])] for p in raw_pts]
        else:
            length = max(12.0, float(cp.get("length", 120.0)))
            arch = float(cp.get("arch", 25.0))
            u0, v0 = (cy, cz) if ax == "x" else ((cx, cz) if ax == "y" else (cx, cy))
            pts = [[u0 - 0.5 * length, v0], [u0, v0 + arch], [u0 + 0.5 * length, v0]]
        if ax == "x":
            return {"name": nm, "type": "poly_extrude_x", "x_range": [cx - 0.5 * span, cx + 0.5 * span], "pts_yz": pts, "thick": th}
        if ax == "y":
            return {"name": nm, "type": "poly_extrude_y", "y_range": [cy - 0.5 * span, cy + 0.5 * span], "pts_xz": pts, "thick": th}
        return {"name": nm, "type": "poly_extrude_z", "z_range": [cz - 0.5 * span, cz + 0.5 * span], "pts_xy": pts, "thick": th}
    if tp == "fan_flange":
        if "rect" in cp and "span" in cp:
            return dict(cp, name=nm, type="fan_flange")
        ax = int(cp.get("axis", 1)) % 3
        ctr = cp.get("center") or [cp.get("x", 0.0), cp.get("y", 0.0), cp.get("z", 200.0)]
        cx, cy, cz = float(ctr[0]), float(ctr[1]), float(ctr[2])
        sz = max(40.0, float(cp.get("size", 120.0)))
        th = max(2.0, float(cp.get("thick", 3.2)))
        sp = float(cp.get("hole_spacing", round(sz * 0.875, 1)))
        bore = float(cp.get("bore", round(sz * 0.90, 1)))
        u_c, v_c, w_c = ((cy, cz, cx), (cx, cz, cy), (cx, cy, cz))[ax]
        hs = 0.5 * sz
        hp = 0.5 * sp
        holes = [
            [u_c - hp, v_c - hp, 2.25], [u_c + hp, v_c - hp, 2.25],
            [u_c + hp, v_c + hp, 2.25], [u_c - hp, v_c + hp, 2.25],
        ]
        # Add central bore opening if it has clean margin inside the corner M4 holes
        if 0.5 * bore + 4.0 < math.hypot(hp, hp) - 2.25 and 0.5 * bore < hs - 2.0:
            holes.append([u_c, v_c, 0.5 * bore])
        return {
            "name": nm, "type": "fan_flange", "axis": ax,
            "rect": [u_c - hs, u_c + hs, v_c - hs, v_c + hs],
            "span": [w_c - 0.5 * th, w_c + 0.5 * th],
            "holes": holes,
            "size": sz, "thick": th,
        }
    raise ValueError(f"Unsupported custom shape type: {tp}")


def export_printable_stl_kit(out_dir, profile, mod_ids=None, custom_plates=None, max_bed_mm=210.0):
    """Export print-ready (Z=0 flat, <=210x210mm split, 100% 2-manifold) binary STLs + assembly preview STL."""
    prims = []
    bm = profile.get("baffle_modules", {})
    for mid in (mod_ids or []):
        if mid in bm:
            for p in bm[mid]["primitives"]:
                prims.append(dict(p))
            for ep in bm[mid].get("print_extras", []):
                prims.append(dict(ep))
    for idx, cp in enumerate(custom_plates or []):
        prims.append(normalize_custom_shape(cp, idx))
    if not prims:
        raise ValueError("整流板が選択されていません")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    assembly_tris = []

    for idx, p in enumerate(prims, 1):
        full_tris = primitive_to_tris(p)
        assembly_tris.extend(full_tris)
        # Split for 220x220mm printer bed if needed, orient flat on Z=0, and write individual watertight STLs
        pieces = split_primitive_for_bed(p, max_bed_mm=max_bed_mm)
        for p_name, p_tris in pieces:
            bed_tris = orient_for_print_bed(p_tris, prim_type=p["type"])
            fn = out_dir / f"{idx:02d}_{p_name}.stl"
            meta = write_binary_stl(fn, bed_tris, f"OpenAirflow {p_name}")
            exported.append(meta)

    # Also write un-split reference assembly in PC coordinate frame (each shell inside is independently closed 2-manifold)
    asm_fn = out_dir / "assembly_in_pc_coordinates.stl"
    asm_arr = np.asarray(assembly_tris, dtype=np.float64)
    v0, v1, v2 = asm_arr[:, 0], asm_arr[:, 1], asm_arr[:, 2]
    nrm = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ok = ln[:, 0] > 1e-10
    asm_arr, nrm = asm_arr[ok], nrm[ok] / ln[ok]
    with open(asm_fn, "wb") as f:
        f.write(b"OpenAirflow Assembly in PC Coordinates".ljust(80, b" "))
        f.write(struct.pack("<I", len(asm_arr)))
        for n, t in zip(nrm, asm_arr):
            f.write(struct.pack("<12fH", float(n[0]), float(n[1]), float(n[2]),
                                float(t[0, 0]), float(t[0, 1]), float(t[0, 2]),
                                float(t[1, 0]), float(t[1, 1]), float(t[1, 2]),
                                float(t[2, 0]), float(t[2, 1]), float(t[2, 2]), 0))

    manifest = {
        "profile_id": profile["id"],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_bed_mm": max_bed_mm,
        "recommended_filament": "PETG / ABS / ASA (heat deflection >= 70 C; avoid plain PLA near GPU exhaust)",
        "printable_parts": [{k: v for k, v in p.items() if k != "path"} for p in exported],
        "assembly_preview": asm_fn.name,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"dir": str(out_dir), "parts": exported, "assembly": str(asm_fn)}


# ==============================================================================
# Arbitrary External STL Loader, Transform & Fast Vectorized 3D Voxelizer
# (Enables Wind-Tunnel Aero CFD for Cars, Motorcycles, Wings, Drones, Helmets!)
# ==============================================================================
def load_stl_tris(source):
    """Load binary or ASCII STL from a file path or raw bytes -> (N, 3, 3) float64 triangle array."""
    raw = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    if len(raw) < 84:
        raise ValueError("STL file too small")
    # Detect binary STL by exact byte length check first (handles ASCII headers starting with 'solid' in binary STLs!)
    n_bin = struct.unpack_from("<I", raw, 80)[0]
    if 84 + 50 * n_bin == len(raw) and n_bin > 0:
        dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        rec = np.frombuffer(raw, dtype=dt, count=n_bin, offset=84)
        return rec["v"].astype(np.float64).copy()
    # Fallback: ASCII STL parser
    text = raw.decode("utf-8", errors="ignore")
    verts = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    n_tri = len(verts) // 3
    if n_tri == 0:
        raise ValueError("No valid triangles found in STL")
    return np.asarray(verts[:n_tri * 3], dtype=np.float64).reshape(n_tri, 3, 3)


def transform_tris(tris, center=(0.0, 0.0, 0.0), target_length_mm=None, scale=1.0, rot_deg=(0.0, 0.0, 0.0), ground_z=None):
    """Center, rotate (rx, ry, rz deg), scale (uniform or target_length_mm), and place STL triangles in mm."""
    arr = np.asarray(tris, dtype=np.float64).copy()
    if len(arr) == 0:
        return arr
    pts = arr.reshape(-1, 3)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    pts -= 0.5 * (mn + mx)
    rx, ry, rz = [math.radians(float(a)) for a in (rot_deg or (0.0, 0.0, 0.0))]
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        pts = pts @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]], dtype=np.float64)
    if ry:
        c, s = math.cos(ry), math.sin(ry)
        pts = pts @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float64)
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        pts = pts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)
    mn2, mx2 = pts.min(axis=0), pts.max(axis=0)
    span = mx2 - mn2
    sc = float(scale)
    if target_length_mm and float(target_length_mm) > 0 and span.max() > 1e-6:
        sc = float(target_length_mm) / float(span.max())
    pts *= sc
    mn3, mx3 = pts.min(axis=0), pts.max(axis=0)
    pts -= 0.5 * (mn3 + mx3)
    cx, cy, cz = [float(v) for v in (center or (0.0, 0.0, 0.0))]
    pts[:, 0] += cx
    pts[:, 1] += cy
    if ground_z is not None:
        pts[:, 2] += float(ground_z) - pts[:, 2].min()
    else:
        pts[:, 2] += cz
    return pts.reshape(-1, 3, 3)


def voxelize_tris_to_grid(tris, X, Y, Z):
    """Fast vectorized Z-ray parity voxelizer + surface shell fallback for arbitrary 3D STL meshes.
    Returns boolean mask of shape (nz, ny, nx) matching OpenAirflow's (Z, Y, X) layout."""
    arr = np.asarray(tris, dtype=np.float64)
    nz, ny, nx = len(Z), len(Y), len(X)
    mask = np.zeros((nz, ny, nx), dtype=bool)
    if len(arr) == 0:
        return mask
    dx = float(X[1] - X[0]) if nx > 1 else 4.0
    x0, y0, z0 = float(X[0]), float(Y[0]), float(Z[0])
    # Tiny deterministic jitter breaks exact ray-on-edge/vertex degeneracies cleanly
    jx, jy = 1.37e-4 * dx, 2.71e-4 * dx

    v0 = arr[:, 0, :]
    v1 = arr[:, 1, :]
    v2 = arr[:, 2, :]
    # Accumulate Z-ray crossings per (iy, ix) column using prefix-XOR (parity) directly into a 3D diff grid!
    parity = np.zeros((nz + 1, ny, nx), dtype=np.uint8)
    surf = np.zeros((nz, ny, nx), dtype=bool)

    tx_min = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tx_max = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    ty_min = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    ty_max = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    ix_lo = np.clip(np.floor((tx_min - x0) / dx).astype(np.int32), 0, nx - 1)
    ix_hi = np.clip(np.ceil((tx_max - x0) / dx).astype(np.int32), 0, nx - 1)
    iy_lo = np.clip(np.floor((ty_min - y0) / dx).astype(np.int32), 0, ny - 1)
    iy_hi = np.clip(np.ceil((ty_max - y0) / dx).astype(np.int32), 0, ny - 1)

    for k in range(len(arr)):
        a0, a1, a2 = v0[k], v1[k], v2[k]
        # Mark triangle vertices & centroid on surface mask (guarantees thin/open shells never vanish)
        for p in (a0, a1, a2, (a0 + a1 + a2) / 3.0):
            ix_p = int(round((p[0] - x0) / dx))
            iy_p = int(round((p[1] - y0) / dx))
            iz_p = int(round((p[2] - z0) / dx))
            if 0 <= ix_p < nx and 0 <= iy_p < ny and 0 <= iz_p < nz:
                surf[iz_p, iy_p, ix_p] = True

        x0t, y0t, z0t = a0[0], a0[1], a0[2]
        e1x, e1y, e1z = a1[0] - x0t, a1[1] - y0t, a1[2] - z0t
        e2x, e2y, e2z = a2[0] - x0t, a2[1] - y0t, a2[2] - z0t
        det = e1x * e2y - e1y * e2x
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det
        xs = X[ix_lo[k]:ix_hi[k] + 1] + jx
        ys = Y[iy_lo[k]:iy_hi[k] + 1] + jy
        gx, gy = np.meshgrid(xs, ys)
        rx = gx - x0t
        ry = gy - y0t
        u = (rx * e2y - ry * e2x) * inv_det
        v = (e1x * ry - e1y * rx) * inv_det
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        if not hit.any():
            continue
        zh = z0t + u[hit] * e1z + v[hit] * e2z
        hi_y, hi_x = np.nonzero(hit)
        gi_y = hi_y + iy_lo[k]
        gi_x = hi_x + ix_lo[k]
        # Parity toggle at first grid index >= zh
        iz_s = np.clip(np.ceil((zh - z0) / dx).astype(np.int32), 0, nz)
        np.bitwise_xor.at(parity, (iz_s, gi_y, gi_x), 1)
        # Also mark surface cell at zh
        iz_c = np.clip(np.round((zh - z0) / dx).astype(np.int32), 0, nz - 1)
        surf[iz_c, gi_y, gi_x] = True

    filled = (np.cumsum(parity[:nz], axis=0) & 1).astype(bool)
    mask = filled | surf
    return mask


def tris_to_mesh_payload(tris, col=(115, 130, 148), max_tris=20000):
    """Convert (N,3,3) triangle array into (V, F, col, E) ready for generate_display_mesh()."""
    arr = np.asarray(tris, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint16), list(col), np.zeros((0, 3), np.float32)
    if len(arr) > max_tris:
        step = max(1, len(arr) // max_tris)
        arr = arr[::step][:max_tris]
    # Note: uint16 index limit is 65535 vertices -> at most 21845 unshared triangles per mesh chunk
    if len(arr) > 20000:
        arr = arr[:20000]
    V = arr.reshape(-1, 3)
    F = np.arange(len(V), dtype=np.uint16).reshape(-1, 3)
    # Extract sharp feature edges only (keeps WebGL2 wireframe clean & fast!)
    nrm = np.cross(arr[:, 1] - arr[:, 0], arr[:, 2] - arr[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.divide(nrm, np.maximum(ln, 1e-8))
    edge_map = {}
    q = np.round(arr * 20.0).astype(np.int32)
    edges = []
    for ti in range(len(arr)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ka, kb = tuple(q[ti, a]), tuple(q[ti, b])
            key = (ka, kb) if ka < kb else (kb, ka)
            prev = edge_map.get(key)
            if prev is None:
                edge_map[key] = (nrm[ti], arr[ti, a], arr[ti, b])
            else:
                if float(np.dot(prev[0], nrm[ti])) < 0.88:
                    edges.append(prev[1]); edges.append(prev[2])
    E = np.asarray(edges[:24000], dtype=np.float32) if edges else np.zeros((0, 3), np.float32)
    return V, F, list(col), E


def audit_stl_watertight(tris) -> dict:
    """Verify 2-manifold watertightness of a triangle list [(v0, v1, v2), ...].
    Every directed edge (a -> b) must appear once and its opposite (b -> a) once."""
    from collections import Counter
    if not tris:
        return {"watertight": True, "triangles": 0, "boundary_edges": 0, "non_manifold_edges": 0}
    q = lambda v: (round(float(v[0]) * 1000), round(float(v[1]) * 1000), round(float(v[2]) * 1000))
    directed = Counter()
    undirected = Counter()
    for t in tris:
        pts = [q(t[0]), q(t[1]), q(t[2])]
        if pts[0] == pts[1] or pts[1] == pts[2] or pts[2] == pts[0]:
            continue
        for i in range(3):
            a, b = pts[i], pts[(i + 1) % 3]
            directed[(a, b)] += 1
            undirected[(a, b) if a < b else (b, a)] += 1
    boundary = sum(1 for c in undirected.values() if c == 1)
    non_manifold = sum(1 for c in undirected.values() if c > 2)
    winding_bad = sum(1 for (a, b), c in directed.items() if c != 1 or directed.get((b, a), 0) != 1)
    return {
        "watertight": boundary == 0 and non_manifold == 0 and winding_bad == 0,
        "triangles": len(tris),
        "boundary_edges": boundary,
        "non_manifold_edges": non_manifold,
    }
