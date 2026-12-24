"""
OpenAirflow Studio — Universal Profile-Driven Local Desktop Server (MIT License)
Serves the macOS-inspired WebGL2 3D GUI, dynamically generates 100% original procedural 3D meshes
for ANY JSON profile in profiles/, runs RTX/OpenCL GPU simulations live, and exports watertight STLs.
"""
import gzip, json, math, os, re, struct, subprocess, sys, threading, time, urllib.request, webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = STUDIO_DIR.parent
PROFILES_DIR = ROOT_DIR / "profiles"
RESULTS_DIR = ROOT_DIR / "results"
SHOWCASE_DIR = RESULTS_DIR / "showcase"
RUNS_DIR = ROOT_DIR / "runs"
STL_DIR = ROOT_DIR / "stl_exports"
UI_DIR = STUDIO_DIR / "ui"

sys.path.insert(0, str(STUDIO_DIR))
from profile_engine import (
    load_profile, build_from_profile, read_out, analyze_profile,
    generate_display_mesh, export_air_profile, GPU_EXE
)

PORT = 8790
LOCK = threading.Lock()
SEEN = [time.time()]
JOB = {
    "state": "idle", "name": "", "progress": 0.0, "step_text": "",
    "log": deque(maxlen=40), "t0": 0.0, "t1": 0.0, "saved": None,
    "error": "", "proc": None, "cancel": False,
}

# Cache loaded profiles & procedural 3D meshes
PROFILES = {}
MESH_CACHE = {}
BAFFLE_MESH_CACHE = {}


def box_tris(x0, x1, y0, y1, z0, z1):
    p = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(2,3,7),(2,7,6),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]
    return [[p[a], p[b], p[c]] for a, b, c in faces]


def extrude_ribbon_x_tris(pts_yz, x0, x1, thick=2.8, sub_div=5):
    pts = np.asarray(pts_yz, dtype=np.float64)
    dense = []
    for i in range(len(pts) - 1):
        p0, p1 = pts[max(0, i - 1)], pts[i]
        p2, p3 = pts[i + 1], pts[min(len(pts) - 1, i + 2)]
        steps = sub_div if i < len(pts) - 2 else sub_div + 1
        for k in range(steps):
            t = k / sub_div; t2, t3 = t*t, t*t*t
            q = 0.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t2+(-p0+3*p1-3*p2+p3)*t3)
            dense.append(q)
    dense = np.asarray(dense)
    tang = np.zeros_like(dense)
    tang[0] = dense[1] - dense[0]; tang[-1] = dense[-1] - dense[-2]
    tang[1:-1] = dense[2:] - dense[:-2]
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
    top_yz, bot_yz = dense + 0.5*thick*nrm, dense - 0.5*thick*nrm
    tris = []
    q3 = lambda x, yz: [float(x), float(yz[0]), float(yz[1])]
    for i in range(len(dense) - 1):
        a,b,c,d = q3(x0,top_yz[i]),q3(x1,top_yz[i]),q3(x1,top_yz[i+1]),q3(x0,top_yz[i+1]); tris += [[a,b,c],[a,c,d]]
        a,b,c,d = q3(x0,bot_yz[i]),q3(x0,bot_yz[i+1]),q3(x1,bot_yz[i+1]),q3(x1,bot_yz[i]); tris += [[a,b,c],[a,c,d]]
        a,b,c,d = q3(x0,bot_yz[i]),q3(x0,top_yz[i]),q3(x0,top_yz[i+1]),q3(x0,bot_yz[i+1]); tris += [[a,b,c],[a,c,d]]
        a,b,c,d = q3(x1,bot_yz[i]),q3(x1,bot_yz[i+1]),q3(x1,top_yz[i+1]),q3(x1,top_yz[i]); tris += [[a,b,c],[a,c,d]]
    a,b,c,d = q3(x0,bot_yz[0]),q3(x1,bot_yz[0]),q3(x1,top_yz[0]),q3(x0,top_yz[0]); tris += [[a,b,c],[a,c,d]]
    a,b,c,d = q3(x0,bot_yz[-1]),q3(x0,top_yz[-1]),q3(x1,top_yz[-1]),q3(x1,bot_yz[-1]); tris += [[a,b,c],[a,c,d]]
    return tris


def plate_tris(p):
    cx, cy, cz = p["center"]
    w, l, th = float(p["width"]), float(p["length"]), float(p.get("thick", 2.8))
    ry, rx, rt = [math.radians(float(p.get(k, 0.0))) for k in ("yaw_xy", "tilt_yz", "tilt_xz")]
    def xf(u, v, z):
        c, s = math.cos(-rt), math.sin(-rt); u, z = u*c + z*s, -u*s + z*c
        c, s = math.cos(-rx), math.sin(-rx); v, z = v*c + z*s, -v*s + z*c
        c, s = math.cos(-ry), math.sin(-ry); u, v = u*c + v*s, -u*s + v*c
        return [cx + u, cy + v, cz + z]
    hw, hl, ht = w/2, l/2, th/2
    V = [xf(sx*hw, sy*hl, sz*ht) for sz in (-1, 1) for sx, sy in ((-1,-1),(1,-1),(1,1),(-1,1))]
    faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    return [[V[a], V[b], V[c]] for a, b, c in faces]


def primitives_to_tris(prims):
    tris = []
    for p in prims:
        if p["type"] == "box": tris += box_tris(*p["box"])
        elif p["type"] == "poly_extrude_x": tris += extrude_ribbon_x_tris(p["pts_yz"], p["x_range"][0], p["x_range"][1], p.get("thick", 2.8))
        elif p["type"] == "plate": tris += plate_tris(p)
    return tris


def reload_profiles():
    PROFILES.clear(); MESH_CACHE.clear(); BAFFLE_MESH_CACHE.clear()
    for p in sorted(PROFILES_DIR.glob("*.json")):
        prof = load_profile(p)
        pid = prof["id"]
        PROFILES[pid] = prof
        MESH_CACHE[pid] = generate_display_mesh(prof)
        bm = {}
        for mid, minfo in prof.get("baffle_modules", {}).items():
            tris = primitives_to_tris(minfo["primitives"])
            bm[mid] = {"label": minfo["label"], "desc": minfo["desc"],
                       "verts": [round(x, 2) for t in tris for v in t for x in v]}
        BAFFLE_MESH_CACHE[pid] = bm


reload_profiles()

LANDMARKS_META = {}
lm_fn = SHOWCASE_DIR / "landmarks_meta.json"
if lm_fn.exists():
    for item in json.loads(lm_fn.read_text(encoding="utf-8")).get("landmarks_2p5mm", []):
        LANDMARKS_META[item["air_file"]] = item


def read_air_head(path):
    with gzip.open(path, "rb") as f:
        if f.read(4) != b"AIR1": raise ValueError("Invalid AIR1")
        n = struct.unpack("<I", f.read(4))[0]
        return json.loads(f.read(n))


def list_all_results():
    items = []
    seen = set()
    for folder, default_cat in [(RESULTS_DIR, "ユーザー計算結果"), (SHOWCASE_DIR, "2.5mm超精細デモ (FRAME 4500X)")]:
        if not folder.exists(): continue
        for fn in sorted(folder.glob("*.air"), reverse=True):
            rel = str(fn.relative_to(RESULTS_DIR)).replace("\\", "/")
            if rel in seen: continue
            seen.add(rel)
            try:
                h = read_air_head(fn)
            except Exception:
                continue
            meta = h.get("studio_meta")
            lm = LANDMARKS_META.get(fn.name)
            if not meta and lm:
                m = lm["metrics"]
                is_c1 = fn.name in ("20261224_100003.air", "20261224_100004.air")
                meta = {
                    "category": default_cat, "profile_id": "frame4500x_rtx5090_aio360",
                    "Thx_gpu": m["Thx_gpu"], "Tvrm": m["Tvrm"], "Tmem": m["Tmem"], "Tpch": m["Tpch"],
                    "Tcase_avg": m["Tcase_avg"], "noise_db": m["noise_case_db"], "sum_rpm": int(m["sum_case_rpm"]),
                    "fan_flows": lm["fan_flows"], "c1_modules": ["glass_skirt", "mb_lip", "rear_duct"] if is_c1 else [],
                    "custom_plates": []
                }
            elif not meta:
                meta = {"category": default_cat, "profile_id": h.get("profile_id", "frame4500x_rtx5090_aio360"),
                        "c1_modules": [], "custom_plates": []}
            items.append({"id": rel, "h": h, "meta": meta})
    return items


def run_job_thread(req):
    try:
        pid = req.get("profile_id", "frame4500x_rtx5090_aio360")
        prof = PROFILES[pid]
        name = re.sub(r"[\x00-\x1f]", " ", str(req.get("name", ""))).strip()[:64] or "カスタム計算"
        dx, t_sec = {"fast": (5.0, 9.0), "fine": (4.0, 10.0), "ultra": (2.5, 7.0)}.get(req.get("grid", "fast"), (5.0, 9.0))
        rpm_ov = {k: float(v) for k, v in req.get("rpm", {}).items()}
        dir_ov = {k: int(v) for k, v in req.get("dirs", {}).items()}
        w_ov = {"gpu": float(req.get("gpu_w", 500)), "cpu": float(req.get("cpu_w", 131))}
        room = float(req.get("room", prof.get("ambient_c", 22.0)))
        mods = [m for m in req.get("c1_modules", []) if m in prof.get("baffle_modules", {})]
        customs = req.get("custom_plates", [])
        prims = []
        for m in mods: prims.extend(prof["baffle_modules"][m]["primitives"])
        for idx, cp in enumerate(customs):
            prims.append({"name": f"custom_{idx+1}", "type": "plate",
                          "center": [float(cp["x"]), float(cp["y"]), float(cp["z"])],
                          "width": float(cp["width"]), "length": float(cp["length"]),
                          "thick": float(cp.get("thick", 2.8)),
                          "tilt_xz": float(cp.get("tilt_xz", 0)), "tilt_yz": float(cp.get("tilt_yz", 0)), "yaw_xy": float(cp.get("yaw_xy", 0))})

        with LOCK:
            JOB["step_text"] = f"計算格子を生成中 ({dx:g}mm)..."
            JOB["progress"] = 5.0
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"studio_{time.strftime('%Y%m%d_%H%M%S')}"
        c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir = build_from_profile(
            prof, dx=dx, rpm_overrides=rpm_ov, dir_overrides=dir_ov, watts_overrides=w_ov, baffles=prims or None
        )
        bin_fn, out_fn = RUNS_DIR / f"{tag}.bin", RUNS_DIR / f"{tag}.out"
        log_fn = Path(str(out_fn) + ".log")
        c.write(bin_fn)
        steps = int(round(t_sec / (c.dx / c.us)))
        avg_start = int(round(steps * 0.65))

        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        proc = subprocess.Popen([str(GPU_EXE), str(bin_fn), str(out_fn), str(steps), str(avg_start), "-"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
        with LOCK:
            JOB["proc"] = proc
            JOB["step_text"] = f"GPU計算中 ({steps:,}ステップ)..."
            JOB["progress"] = 10.0

        while proc.poll() is None:
            time.sleep(0.5)
            if log_fn.exists():
                try:
                    ln = log_fn.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
                    if ln:
                        st = int(ln[-1].split()[0])
                        pct = min(94.0, 10.0 + 84.0 * st / max(1, steps))
                        with LOCK:
                            JOB["progress"] = round(pct, 1)
                            JOB["step_text"] = f"GPU計算中 ({st:,}/{steps:,}, {pct:.0f}%)"
                except Exception:
                    pass
        out_s, err_s = proc.communicate()
        with LOCK:
            JOB["proc"] = None
            if JOB["cancel"]: JOB["state"] = "stopped"; JOB["t1"] = time.time(); return
        if proc.returncode != 0:
            raise RuntimeError((err_s or out_s)[-400:])

        r = read_out(out_fn, rho=float(prof.get("rho", 1.19)))
        o = analyze_profile(prof, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        air_name = f"{tag}.air"
        meta = {
            "category": "ユーザー計算結果", "profile_id": pid,
            "Thx_gpu": round(o["Thx_gpu"], 2), "Tvrm": round(o["Tvrm"], 2),
            "Tmem": round(o["Tmem"], 2), "Tpch": round(o["Tpch"], 2),
            "Tcase_avg": round(o["Tcase_avg"], 2), "noise_db": o["noise_db"], "sum_rpm": o["sum_rpm"],
            "fan_flows": {f: round(o["Q_" + f], 1) for f in F},
            "c1_modules": mods, "custom_plates": customs
        }
        export_air_profile(RESULTS_DIR / air_name, name, prof, r, c, X, Y, Z, o, used_rpm, used_dir,
                           {k: v["watts"] for k, v in hx_meta.items()}, room=room, studio_meta=meta)
        for tf in (bin_fn, out_fn, log_fn):
            try:
                if tf.exists(): tf.unlink()
            except OSError:
                pass
        with LOCK:
            JOB.update(state="done", progress=100.0, step_text="完了", saved=air_name, t1=time.time())
    except Exception as e:
        with LOCK:
            JOB.update(state="fail", error=str(e), t1=time.time())


def export_stl_for_profile(pid, mods, customs):
    prof = PROFILES[pid]
    prims = []
    for m in (mods or []):
        if m in prof.get("baffle_modules", {}): prims.extend(prof["baffle_modules"][m]["primitives"])
    for idx, cp in enumerate(customs or []):
        prims.append({"name": f"custom_{idx+1}", "type": "plate",
                      "center": [float(cp["x"]), float(cp["y"]), float(cp["z"])],
                      "width": float(cp["width"]), "length": float(cp["length"]),
                      "thick": float(cp.get("thick", 2.8)),
                      "tilt_xz": float(cp.get("tilt_xz", 0)), "tilt_yz": float(cp.get("tilt_yz", 0)), "yaw_xy": float(cp.get("yaw_xy", 0))})
    if not prims: raise ValueError("整流板が選択されていません")
    tris = np.asarray(primitives_to_tris(prims), dtype=np.float64)
    v0, v1, v2 = tris[:,0], tris[:,1], tris[:,2]
    nrm = np.cross(v1 - v0, v2 - v0); ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    ok = ln[:,0] > 1e-9; tris, nrm = tris[ok], nrm[ok] / ln[ok]
    STL_DIR.mkdir(parents=True, exist_ok=True)
    fn = STL_DIR / f"{pid}_baffles_{time.strftime('%Y%m%d_%H%M%S')}.stl"
    with open(fn, "wb") as f:
        f.write(b"OpenAirflow Studio Baffles".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for n, t in zip(nrm, tris):
            f.write(struct.pack("<12fH", float(n[0]), float(n[1]), float(n[2]),
                                float(t[0,0]), float(t[0,1]), float(t[0,2]),
                                float(t[1,0]), float(t[1,1]), float(t[1,2]),
                                float(t[2,0]), float(t[2,1]), float(t[2,2]), 0))
    return fn


def make_handler(port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send_data(self, body, mime="application/json; charset=utf-8", code=200):
            if not isinstance(body, (bytes, bytearray)):
                body = json.dumps(body, ensure_ascii=False, default=float).encode("utf-8")
            self.send_response(code); self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            SEEN[0] = time.time()
            p = self.path.split("?")[0]
            if p == "/": return self.send_data((UI_DIR / "studio.html").read_bytes(), "text/html; charset=utf-8")
            if p == "/api/hello": return self.send_data({"app": "open-airflow-studio", "version": "2.1"})
            if p == "/api/profiles":
                return self.send_data({
                    pid: {
                        "id": pr["id"], "name": pr["name"], "description": pr.get("description", ""),
                        "ambient_c": pr.get("ambient_c", 22.0), "interior": pr["interior"],
                        "fans": pr["fans"], "labels": pr.get("labels", []),
                        "baffle_meshes": BAFFLE_MESH_CACHE[pid],
                    } for pid, pr in PROFILES.items()
                })
            m = re.fullmatch(r"/api/mesh/([A-Za-z0-9_-]+)", p)
            if m and m[1] in MESH_CACHE:
                return self.send_data(MESH_CACHE[m[1]])
            if p == "/api/list": return self.send_data(list_all_results())
            if p == "/api/job":
                with LOCK:
                    r = JOB["state"] == "run"
                    sec = round((time.time() if r else JOB["t1"]) - JOB["t0"], 1) if JOB["t0"] else 0
                    return self.send_data({"state": JOB["state"], "name": JOB["name"], "progress": JOB["progress"],
                                           "step_text": JOB["step_text"], "saved": JOB["saved"], "error": JOB["error"], "sec": sec})
            if p.startswith("/api/result/"):
                rel = p[len("/api/result/"):]
                target = (RESULTS_DIR / rel).resolve()
                if str(target).startswith(str(RESULTS_DIR.resolve())) and target.is_file():
                    return self.send_data(target.read_bytes(), "application/octet-stream")
            self.send_data({"error": "not found"}, code=404)

        def do_POST(self):
            SEEN[0] = time.time()
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(n).decode("utf-8")) if 0 < n < 500_000 else {}
                if self.path == "/api/run":
                    with LOCK:
                        if JOB["state"] == "run": return self.send_data({"error": "他の計算が実行中です"}, code=409)
                        JOB.update(state="run", name=data.get("name", "計算"), progress=1.0, step_text="準備中...", saved=None, error="", t0=time.time(), t1=0.0, cancel=False)
                    threading.Thread(target=run_job_thread, args=(data,), daemon=True).start()
                    return self.send_data({"ok": True})
                if self.path == "/api/stop":
                    with LOCK:
                        JOB["cancel"] = True
                        if JOB["proc"] and JOB["proc"].poll() is None: JOB["proc"].terminate()
                    return self.send_data({"ok": True})
                if self.path == "/api/export_stl":
                    fn = export_stl_for_profile(data.get("profile_id", "frame4500x_rtx5090_aio360"),
                                                data.get("c1_modules", []), data.get("custom_plates", []))
                    return self.send_data({"ok": True, "path": str(fn)})
                self.send_data({"error": "not found"}, code=404)
            except Exception as e:
                self.send_data({"error": str(e)}, code=400)
    return H


def main():
    no_open = "--no-open" in sys.argv
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(PORT))
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{PORT}/"
    print(f"OpenAirflow Studio running at {url}", flush=True)
    if not no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
