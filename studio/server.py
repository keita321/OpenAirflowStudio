"""
OpenAirflow Studio — Universal Profile-Driven Local Desktop Server (MIT License)
Serves the WebGL2 3D GUI, generates procedural (or custom) 3D meshes for ANY JSON profile in profiles/,
runs OpenCL GPU simulations live, and exports 2-manifold 220x220mm split printable STLs.
"""
import atexit, base64, gzip, json, math, os, re, struct, subprocess, sys, threading, time, urllib.request, webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent
ROOT_DIR = STUDIO_DIR.parent
PROFILES_DIR = ROOT_DIR / "profiles"
RESULTS_DIR = ROOT_DIR / "results"
SHOWCASE_DIR = RESULTS_DIR / "showcase"
RUNS_DIR = ROOT_DIR / "runs"
STL_DIR = ROOT_DIR / "stl_exports"
UPLOADS_DIR = ROOT_DIR / "uploads"
UI_DIR = STUDIO_DIR / "ui"

sys.path.insert(0, str(STUDIO_DIR))
from profile_engine import (
    FAN_SIZE_PRESETS, GPU_EXE, analyze_profile, apply_custom_fans, build_from_profile,
    detect_cooling_mode, export_air_profile, generate_display_mesh, load_profile, read_out,
)
from stl_builder import export_printable_stl_kit, load_stl_tris, normalize_custom_shape, primitives_to_tris

DEFAULT_PORT = 8790
LOCK = threading.Lock()
SEEN = [time.time()]
JOB = {
    "state": "idle", "name": "", "progress": 0.0, "step_text": "",
    "log": deque(maxlen=40), "t0": 0.0, "t1": 0.0, "saved": None,
    "error": "", "proc": None, "cancel": False,
}

PROFILES = {}
MESH_CACHE = {}
BAFFLE_MESH_CACHE = {}


def _cleanup_job_proc():
    with LOCK:
        proc = JOB.get("proc")
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass


atexit.register(_cleanup_job_proc)


def _fin(val, lo, hi, label):
    v = float(val)
    if not math.isfinite(v) or v < lo or v > hi:
        raise ValueError(f"{label} の値 ({val}) が範囲外です ({lo}〜{hi})")
    return v


def _clean_custom_plates(customs):
    """Validate & normalize all custom baffle/aero shapes (plate, box, curved, fan_flange)."""
    out = []
    for idx, cp in enumerate((customs or [])[:24]):
        p = normalize_custom_shape(cp, idx)
        # Sanity bounds check on numeric fields
        if p["type"] == "plate":
            for v in p["center"]:
                _fin(v, -1500.0, 1500.0, "板中心")
            _fin(p["width"], 4.0, 900.0, "板幅")
            _fin(p["length"], 4.0, 900.0, "板長さ")
            _fin(p["thick"], 1.2, 40.0, "板厚")
        elif p["type"] == "box":
            for v in p["box"]:
                _fin(v, -1500.0, 1500.0, "ボックス座標")
        elif p["type"].startswith("poly_extrude_"):
            _fin(p["thick"], 1.4, 40.0, "曲面厚み")
        elif p["type"] == "fan_flange":
            for v in p["rect"]:
                _fin(v, -1500.0, 1500.0, "フランジ座標")
            for v in p["span"]:
                _fin(v, -1500.0, 1500.0, "フランジ位置")
        out.append(p)
    return out


def _clean_custom_fans(raw_fans):
    if raw_fans is None:
        return None
    cleaned = []
    for idx, cf in enumerate((raw_fans or [])[:32]):
        if cf.get("deleted") or cf.get("disabled"):
            continue
        ctr = cf.get("center") or [cf.get("x", 0.0), cf.get("y", 0.0), cf.get("z", 200.0)]
        sz = _fin(cf.get("size", 120.0), 40.0, 300.0, "ファンサイズ")
        entry = dict(cf)
        entry["center"] = [_fin(ctr[0], -1200.0, 1200.0, "ファンX"),
                           _fin(ctr[1], -1200.0, 1200.0, "ファンY"),
                           _fin(ctr[2], -1200.0, 1500.0, "ファンZ")]
        entry["size"] = sz
        entry["axis"] = int(cf.get("axis", 1)) % 3
        entry["dir"] = -1 if int(cf.get("dir", 1)) < 0 else 1
        if "rpm" in cf and cf["rpm"] is not None:
            entry["rpm"] = _fin(cf["rpm"], 0.0, 15000.0, "ファンRPM")
        if "qmax" in cf and cf["qmax"] is not None:
            entry["qmax"] = _fin(cf["qmax"], 5.0, 2000.0, "ファンQmax")
        if "pmax" in cf and cf["pmax"] is not None:
            entry["pmax"] = _fin(cf["pmax"], 1.0, 500.0, "ファンPmax")
        cleaned.append(entry)
    return cleaned


def _clean_stl_objects(raw_stls):
    out = []
    root_res = ROOT_DIR.resolve()
    for obj in (raw_stls or [])[:8]:
        rel = str(obj.get("path") or "").strip()
        if not rel:
            continue
        p = (ROOT_DIR / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
        if not p.is_relative_to(root_res) or p.suffix.lower() != ".stl" or not p.is_file():
            continue
        ctr = obj.get("center") or [obj.get("x", 0.0), obj.get("y", 0.0), obj.get("z", 0.0)]
        rot = obj.get("rot_deg") or [obj.get("rx", 0.0), obj.get("ry", 0.0), obj.get("rz", 0.0)]
        item = {
            "path": str(p.relative_to(root_res)).replace("\\", "/"),
            "name": str(obj.get("name") or p.name)[:64],
            "center": [_fin(ctr[0], -1000.0, 1000.0, "STL X"),
                       _fin(ctr[1], -1000.0, 1000.0, "STL Y"),
                       _fin(ctr[2], -1000.0, 1000.0, "STL Z")],
            "length_mm": _fin(obj.get("length_mm", 260.0), 10.0, 1000.0, "STL全長"),
            "rot_deg": [_fin(rot[0], -360.0, 360.0, "STL RX"),
                        _fin(rot[1], -360.0, 360.0, "STL RY"),
                        _fin(rot[2], -360.0, 360.0, "STL RZ")],
            "color": obj.get("color", [165, 185, 210]),
        }
        if obj.get("ground_z") is not None:
            item["ground_z"] = _fin(obj["ground_z"], -200.0, 500.0, "STL地面Z")
        out.append(item)
    return out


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
            bm[mid] = {"label": minfo["label"], "desc": minfo.get("desc", ""),
                       "verts": [round(x, 2) for t in tris for v in t for x in v]}
        BAFFLE_MESH_CACHE[pid] = bm


reload_profiles()


def read_air_head(path):
    with gzip.open(path, "rb") as f:
        if f.read(4) != b"AIR1":
            raise ValueError("Invalid AIR1")
        n = struct.unpack("<I", f.read(4))[0]
        if n > 2_000_000:
            raise ValueError("Header too large")
        return json.loads(f.read(n))


def list_all_results():
    items = []
    seen = set()
    for folder, default_cat in [(RESULTS_DIR, "ユーザー計算結果"), (SHOWCASE_DIR, "2.5mm計算例 (FRAME 4500X)")]:
        if not folder.exists():
            continue
        for fn in sorted(folder.glob("*.air"), reverse=True):
            rel = str(fn.relative_to(RESULTS_DIR)).replace("\\", "/")
            if rel in seen:
                continue
            seen.add(rel)
            try:
                h = read_air_head(fn)
            except Exception:
                continue
            meta = h.get("studio_meta") or {
                "category": default_cat,
                "profile_id": h.get("profile_id", "frame4500x_rtx5090_aio360"),
                "c1_modules": [],
                "custom_plates": [],
            }
            items.append({"id": rel, "h": h, "meta": meta})
    return items


def run_job_thread(req):
    tag = f"studio_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        pid = req.get("profile_id", "frame4500x_rtx5090_aio360")
        if pid not in PROFILES:
            raise ValueError(f"不明なプロファイル: {pid}")
        prof = PROFILES[pid]
        name = re.sub(r"[\x00-\x1f]", " ", str(req.get("name", ""))).strip()[:64] or "カスタム計算"
        dx, t_sec = {"fast": (4.0, 6.0), "fine": (3.0, 8.0), "ultra": (2.5, 10.0)}.get(req.get("grid", "fast"), (4.0, 6.0))
        use_fp16 = bool(req.get("fp16", False))
        rpm_ov = {str(k): _fin(v, 0.0, 15000.0, f"RPM({k})") for k, v in (req.get("rpm") or {}).items()}
        dir_ov = {str(k): (-1 if int(v) < 0 else 1) for k, v in (req.get("dirs") or {}).items()}

        w_ov = {}
        for k, v in (req.get("watts") or {}).items():
            w_ov[str(k)] = _fin(v, 0.0, 3000.0, f"発熱({k})")
        for hid, legacy_k in (("gpu", "gpu_w"), ("cpu", "cpu_w")):
            if hid not in w_ov and req.get(legacy_k) is not None:
                w_ov[hid] = _fin(req[legacy_k], 0.0, 3000.0, legacy_k)

        room = _fin(req.get("room", prof.get("ambient_c", 22.0)), -20.0, 60.0, "室温")
        custom_fans = _clean_custom_fans(req.get("custom_fans"))
        stl_objects = _clean_stl_objects(req.get("stl_objects"))
        wind_speed_ms = _fin(req["wind_speed_ms"], 0.5, 90.0, "風速") if req.get("wind_speed_ms") is not None else None
        prof_eff = apply_custom_fans(prof, custom_fans)
        mods = [m for m in (req.get("c1_modules") or []) if m in prof.get("baffle_modules", {})]
        raw_customs = req.get("custom_plates") or []
        plate_prims = _clean_custom_plates(raw_customs)
        prims = []
        for m in mods:
            prims.extend(prof["baffle_modules"][m]["primitives"])
        prims.extend(plate_prims)

        if not GPU_EXE.exists():
            raise RuntimeError(f"GPUソルバーが見つかりません ({GPU_EXE})。先に python solver/build.py を実行してください。")

        with LOCK:
            JOB["step_text"] = f"計算格子を生成中 ({dx:g}mm)..."
            JOB["progress"] = 5.0
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir = build_from_profile(
            prof, dx=dx, rpm_overrides=rpm_ov, dir_overrides=dir_ov, watts_overrides=w_ov,
            baffles=prims or None, custom_fans=custom_fans, wind_speed_ms=wind_speed_ms, stl_objects=stl_objects or None
        )
        # Shorter physical duration suffices for wind-tunnel convective pass-through
        if str(prof.get("mode", "pc_case")).lower() == "wind_tunnel":
            t_sec = min(t_sec, {"fast": 1.2, "fine": 1.6, "ultra": 2.0}.get(req.get("grid", "fast"), 1.2))
        bin_fn, out_fn = RUNS_DIR / f"{tag}.bin", RUNS_DIR / f"{tag}.out"
        log_fn = Path(str(out_fn) + ".log")
        c.write(bin_fn)
        steps = int(round(t_sec / (c.dx / c.us)))
        avg_start = int(round(steps * 0.60))

        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        env = dict(os.environ)
        env["OAF_FP16"] = "1" if use_fp16 else "0"
        proc = subprocess.Popen([str(GPU_EXE), str(bin_fn), str(out_fn), str(steps), str(avg_start), "-"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, **kw)
        with LOCK:
            JOB["proc"] = proc
            JOB["step_text"] = f"GPU計算中 ({steps:,}ステップ{', FP16' if use_fp16 else ''})..."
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
            if JOB["cancel"]:
                JOB["state"] = "stopped"; JOB["t1"] = time.time(); return
        if proc.returncode != 0:
            raise RuntimeError((err_s or out_s)[-400:])

        r = read_out(out_fn, rho=float(prof.get("rho", 1.19)))
        o = analyze_profile(prof_eff, r, c, X, Y, Z, I, F, hx_meta, total_W, used_rpm, used_dir)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        air_name = f"{tag}.air"
        meta = {
            "category": "ユーザー計算結果", "profile_id": pid,
            "mode": str(prof.get("mode", "pc_case")).lower(),
            "Thx_gpu": round(o["Thx_gpu"], 2), "Tvrm": round(o["Tvrm"], 2),
            "Tmem": round(o["Tmem"], 2), "Tpch": round(o["Tpch"], 2),
            "Tcase_avg": round(o["Tcase_avg"], 2), "noise_db": o["noise_db"], "sum_rpm": o["sum_rpm"],
            "fan_flows": {f["id"]: round(o.get("Q_" + f["id"], 0.0), 1) for f in prof_eff.get("fans", [])},
            "c1_modules": mods, "custom_plates": raw_customs[:24], "fp16": use_fp16, "warnings": I["warnings"],
        }
        if custom_fans is not None:
            meta["custom_fans"] = prof_eff["fans"]
        if stl_objects:
            meta["stl_objects"] = stl_objects
        if "aero" in o:
            meta["aero"] = o["aero"]
            meta["wind_speed_ms"] = o["aero"]["wind_speed_ms"]
        export_air_profile(RESULTS_DIR / air_name, name, prof_eff, r, c, X, Y, Z, o, used_rpm, used_dir,
                           {k: v["watts"] for k, v in hx_meta.items()}, room=room, studio_meta=meta)
        with LOCK:
            JOB.update(state="done", progress=100.0, step_text="完了", saved=air_name, t1=time.time())
    except Exception as e:
        with LOCK:
            JOB.update(state="fail", error=str(e), t1=time.time())
    finally:
        for tf in RUNS_DIR.glob(tag + ".*"):
            try:
                tf.unlink()
            except OSError:
                pass


def export_stl_for_profile(pid, mods, customs):
    if pid not in PROFILES:
        raise ValueError(f"不明なプロファイル: {pid}")
    prof = PROFILES[pid]
    clean_prims = _clean_custom_plates(customs)
    out_dir = STL_DIR / f"{pid}_{time.strftime('%Y%m%d_%H%M%S')}"
    return export_printable_stl_kit(out_dir, prof, mod_ids=mods, custom_plates=clean_prims, max_bed_mm=210.0)


def make_handler(port):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_data(self, body, mime="application/json; charset=utf-8", code=200):
            if not isinstance(body, (bytes, bytearray)):
                body = json.dumps(body, ensure_ascii=False, default=float).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _check_local_origin(self):
            host = (self.headers.get("Host") or "").lower()
            if host and host not in allowed_hosts:
                return False
            origin = (self.headers.get("Origin") or "").lower()
            if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
                return False
            return True

        def do_GET(self):
            if not self._check_local_origin():
                return self.send_data({"error": "forbidden origin"}, code=403)
            SEEN[0] = time.time()
            p = self.path.split("?")[0]
            if p == "/":
                return self.send_data((UI_DIR / "studio.html").read_bytes(), "text/html; charset=utf-8")
            if p == "/api/hello":
                return self.send_data({"app": "open-airflow-studio", "version": "2.0.0"})
            if p == "/api/profiles":
                return self.send_data({
                    pid: {
                        "id": pr["id"], "name": pr["name"], "description": pr.get("description", ""),
                        "mode": str(pr.get("mode", "pc_case")).lower(),
                        "wind_speed_ms": float(pr.get("wind_speed_ms", 15.0)),
                        "cooling": detect_cooling_mode(pr),
                        "ambient_c": pr.get("ambient_c", 22.0), "interior": pr["interior"],
                        "fans": pr.get("fans", []), "labels": pr.get("labels", []),
                        "fan_presets": FAN_SIZE_PRESETS,
                        "baffle_meshes": BAFFLE_MESH_CACHE[pid],
                        "watts": {
                            **{z["hx"]["id"]: z["hx"]["watts"] for z in pr.get("porous_zones", []) if "hx" in z},
                        },
                    } for pid, pr in PROFILES.items()
                })
            m = re.fullmatch(r"/api/mesh/([A-Za-z0-9_-]+)", p)
            if m and m[1] in MESH_CACHE:
                return self.send_data(MESH_CACHE[m[1]])
            if p == "/api/list":
                return self.send_data(list_all_results())
            if p == "/api/job":
                with LOCK:
                    r = JOB["state"] == "run"
                    sec = round((time.time() if r else JOB["t1"]) - JOB["t0"], 1) if JOB["t0"] else 0
                    return self.send_data({"state": JOB["state"], "name": JOB["name"], "progress": JOB["progress"],
                                           "step_text": JOB["step_text"], "saved": JOB["saved"], "error": JOB["error"], "sec": sec})
            if p.startswith("/api/result/"):
                rel = p[len("/api/result/"):]
                target = (RESULTS_DIR / rel).resolve()
                if target.is_relative_to(RESULTS_DIR.resolve()) and target.suffix == ".air" and target.is_file():
                    return self.send_data(target.read_bytes(), "application/octet-stream")
            self.send_data({"error": "not found"}, code=404)

        def do_POST(self):
            if not self._check_local_origin():
                return self.send_data({"error": "forbidden origin"}, code=403)
            SEEN[0] = time.time()
            try:
                n = int(self.headers.get("Content-Length") or 0)
                max_body = 35_000_000 if self.path == "/api/upload_stl" else 1_000_000
                if n <= 0 or n >= max_body:
                    data = {}
                else:
                    data = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/api/run":
                    with LOCK:
                        if JOB["state"] == "run":
                            return self.send_data({"error": "他の計算が実行中です"}, code=409)
                        JOB.update(state="run", name=data.get("name", "計算"), progress=1.0, step_text="準備中...",
                                   saved=None, error="", t0=time.time(), t1=0.0, cancel=False)
                    threading.Thread(target=run_job_thread, args=(data,), daemon=True).start()
                    return self.send_data({"ok": True})
                if self.path == "/api/stop":
                    with LOCK:
                        JOB["cancel"] = True
                        if JOB["proc"] and JOB["proc"].poll() is None:
                            JOB["proc"].terminate()
                    return self.send_data({"ok": True})
                if self.path == "/api/preview_shapes":
                    pid = data.get("profile_id", "")
                    prof = PROFILES.get(pid, {})
                    prims = []
                    for mid in (data.get("c1_modules") or []):
                        if mid in prof.get("baffle_modules", {}):
                            prims.extend(prof["baffle_modules"][mid]["primitives"])
                    prims.extend(_clean_custom_plates(data.get("custom_plates") or []))
                    tris = primitives_to_tris(prims)
                    verts = [round(float(x), 2) for t in tris for v in t for x in v]
                    return self.send_data({"ok": True, "verts": verts})
                if self.path == "/api/preview_mesh":
                    pid = data.get("profile_id", "")
                    if pid not in PROFILES:
                        raise ValueError(f"不明なプロファイル: {pid}")
                    cf = _clean_custom_fans(data.get("custom_fans"))
                    stls = _clean_stl_objects(data.get("stl_objects"))
                    mesh = generate_display_mesh(PROFILES[pid], custom_fans=cf, stl_objects=stls or None)
                    return self.send_data(mesh)
                if self.path == "/api/upload_stl":
                    raw_nm = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(data.get("filename") or "model.stl")).strip("._") or "model.stl"
                    if not raw_nm.lower().endswith(".stl"):
                        raw_nm += ".stl"
                    raw_bytes = base64.b64decode(str(data.get("data_b64") or ""), validate=True)
                    tris = load_stl_tris(raw_bytes)
                    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
                    dst = UPLOADS_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{raw_nm}"
                    dst.write_bytes(raw_bytes)
                    pts = tris.reshape(-1, 3)
                    span = [round(float(v), 1) for v in (pts.max(0) - pts.min(0))]
                    return self.send_data({
                        "ok": True,
                        "path": str(dst.relative_to(ROOT_DIR)).replace("\\", "/"),
                        "name": raw_nm,
                        "tris": int(len(tris)),
                        "span_mm": span,
                    })
                if self.path == "/api/export_stl":
                    res = export_stl_for_profile(data.get("profile_id", "frame4500x_rtx5090_aio360"),
                                                 data.get("c1_modules", []), data.get("custom_plates", []))
                    return self.send_data({"ok": True, "path": res["dir"], "count": len(res["parts"]), "parts": res["parts"]})
                if self.path == "/api/reload_profiles":
                    reload_profiles()
                    return self.send_data({"ok": True, "profiles": list(PROFILES.keys())})
                self.send_data({"error": "not found"}, code=404)
            except Exception as e:
                with LOCK:
                    if self.path == "/api/run" and JOB["state"] == "run" and JOB["proc"] is None:
                        JOB.update(state="idle")
                self.send_data({"error": str(e)}, code=400)
    return H


def open_window(url, app_mode=False):
    if app_mode and os.name == "nt":
        import winreg
        for reg_path in (
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe",
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe",
        ):
            try:
                exe = winreg.QueryValue(winreg.HKEY_LOCAL_MACHINE, reg_path)
                if exe and Path(exe).exists():
                    subprocess.Popen([exe, f"--app={url}", "--window-size=1460,920"])
                    return
            except OSError:
                pass
    webbrowser.open(url)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    no_open = "--no-open" in argv
    app_mode = "--app-window" in argv
    port = DEFAULT_PORT
    if "--port" in argv:
        idx = argv.index("--port")
        if idx + 1 < len(argv):
            port = int(argv[idx + 1])

    srv = None
    chosen = port
    for p in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), make_handler(p))
            srv.daemon_threads = True
            chosen = p
            break
        except OSError:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/hello", timeout=1.2) as r:
                    if json.load(r).get("app") == "open-airflow-studio":
                        if not no_open:
                            open_window(f"http://127.0.0.1:{p}/", app_mode=app_mode)
                        return 0
            except Exception:
                pass
    if not srv:
        print("No free port available", file=sys.stderr)
        return 1

    url = f"http://127.0.0.1:{chosen}/"
    print(f"OpenAirflow Studio v2.0 running at {url}", flush=True)
    if not no_open:
        open_window(url, app_mode=app_mode)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _cleanup_job_proc()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
