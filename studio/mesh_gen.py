"""
OpenAirflow Studio — 100% Original Procedural 3D Display Mesh Generator (MIT License)
"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

from case_io import ROOT_DIR
from acoustics_pq import apply_custom_fans


def _box_mesh(b, col):
    x0, x1, y0, y1, z0, z1 = b
    V = np.array([
        [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
        [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
    ], dtype=np.float32)
    F = np.array([
        [0,2,1],[0,3,2],[4,5,6],[4,6,7],
        [0,1,5],[0,5,4],[2,3,7],[2,7,6],
        [0,4,7],[0,7,3],[1,2,6],[1,6,5],
    ], dtype=np.uint16)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    E = np.array([[V[a], V[b]] for a, b in edges], dtype=np.float32).reshape(-1, 3)
    return V, F, col, E


def _cyl_mesh(center, axis, radius, length, col, segs=24):
    ang = np.linspace(0, 2 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts = []
    o2 = [k for k in range(3) if k != axis]
    for s in (-0.5, 0.5):
        for i in range(segs):
            p = [0.0, 0.0, 0.0]
            p[axis] = center[axis] + s * length
            p[o2[0]] = center[o2[0]] + radius * ca[i]
            p[o2[1]] = center[o2[1]] + radius * sa[i]
            verts.append(p)
    c0, c1 = list(center), list(center)
    c0[axis] -= 0.5 * length; c1[axis] += 0.5 * length
    verts.append(c0); verts.append(c1)
    V = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(segs):
        j = (i + 1) % segs
        faces += [[i, j, segs + j], [i, segs + j, segs + i]]
        faces += [[2 * segs, j, i], [2 * segs + 1, segs + i, segs + j]]
    F = np.array(faces, dtype=np.uint16)
    edges = []
    for i in range(segs):
        j = (i + 1) % segs
        edges += [V[i], V[j], V[segs + i], V[segs + j]]
    return V, F, col, np.array(edges, dtype=np.float32)


def _fan_ring_mesh(f, col=(90, 102, 118)):
    ax = int(f["axis"])
    c = f["center"]
    sz, r_in, r_hub, th = float(f["size"])/2, float(f["bore"])/2, max(1.0, float(f["hub"])/2), float(f.get("thick", 25))/2
    o2 = [k for k in range(3) if k != ax]
    V, F, _, E = _cyl_mesh(c, ax, r_hub, th * 1.8, col, segs=16)
    ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    e_extra = []
    for s in (-th, th):
        ring = []
        for a in ang:
            p = [0.0, 0.0, 0.0]; p[ax] = c[ax] + s
            p[o2[0]] = c[o2[0]] + r_in * math.cos(a); p[o2[1]] = c[o2[1]] + r_in * math.sin(a)
            ring.append(p)
        for i in range(len(ring)):
            e_extra += [ring[i], ring[(i + 1) % len(ring)]]
        sq = []
        for u, v in ((-sz,-sz),(sz,-sz),(sz,sz),(-sz,sz)):
            p = [0.0, 0.0, 0.0]; p[ax] = c[ax] + s; p[o2[0]] = c[o2[0]] + u; p[o2[1]] = c[o2[1]] + v
            sq.append(p)
        for i in range(4):
            e_extra += [sq[i], sq[(i + 1) % 4]]
    E_all = np.vstack([E, np.array(e_extra, dtype=np.float32)])
    return V, F, list(col), E_all


def generate_display_mesh(profile, custom_fans=None):
    """Generate base.json-compatible WebGL2 mesh+edge payload purely from JSON profile."""
    profile = apply_custom_fans(profile, custom_fans)
    has_dynamic = custom_fans is not None
    custom_rel = None if has_dynamic else (os.environ.get("OAF_MESH_" + profile["id"]) or profile.get("display_mesh"))
    if custom_rel:
        p_raw = Path(custom_rel)
        cp = (p_raw if p_raw.is_absolute() else (ROOT_DIR / p_raw)).resolve()
        if cp.is_file():
            return json.loads(cp.read_text(encoding="utf-8"))

    meshes = []
    edges_all = []

    def add_mesh(V, F, col, E):
        if len(V) == 0 or len(F) == 0:
            return
        v_i16 = np.clip(np.round(V * 50.0), -32767, 32767).astype("<i2")
        f_u16 = F.astype("<u2")
        meshes.append({
            "v": base64.b64encode(v_i16.tobytes()).decode("ascii"),
            "i": base64.b64encode(f_u16.tobytes()).decode("ascii"),
            "c": [int(col[0]), int(col[1]), int(col[2])]
        })
        if E is not None and len(E):
            edges_all.append(E)

    I_box = profile["interior"]
    x0, x1 = I_box["x"]; y0, y1 = I_box["y"]; z0, z1 = I_box["z"]
    _, _, _, E_shell = _box_mesh([x0, x1, y0, y1, z0, z1], [120, 130, 140])
    edges_all.append(E_shell)

    for s in profile.get("solids", []) + profile.get("late_solids", []):
        if s.get("hide_mesh"):
            continue
        col = s.get("color", [96, 108, 122])
        add_mesh(*_box_mesh(s["box"], col))

    for pz in profile.get("porous_zones", []):
        if pz.get("color"):
            add_mesh(*_box_mesh(pz["box"], pz["color"]))

    for hose in profile.get("hoses", []):
        w = np.asarray(hose["pts"], float)
        ts = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w, axis=0), axis=1))]
        qs = CubicSpline(ts, w)(np.linspace(0, ts[-1], 24))
        for i in range(len(qs) - 1):
            edges_all.append(np.array([qs[i], qs[i + 1]], dtype=np.float32))

    for f in profile.get("fans", []):
        add_mesh(*_fan_ring_mesh(f, f.get("color", [82, 94, 110])))

    E_cat = np.vstack(edges_all) if edges_all else np.zeros((0, 3), np.float32)
    e_i16 = np.clip(np.round(E_cat * 50.0), -32767, 32767).astype("<i2")
    return {
        "mesh": meshes,
        "edge": base64.b64encode(e_i16.tobytes()).decode("ascii")
    }
