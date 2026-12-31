"""
OpenAirflow Studio v2.1 — Universal Profile-Driven Local Desktop Server (MIT License)
Serves the WebGL2 3D GUI, generates procedural (or custom) 3D meshes for ANY JSON profile in profiles/,
runs unified OpenCL GPU simulations with live trace/CI/LES-IQ telemetry, validates profiles & 2-manifold STLs,
and exports <=210x210mm split printable STL kits.
"""
import atexit, json, math, os, re, subprocess, sys, threading, time, urllib.request, webbrowser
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
UI_DIR = STUDIO_DIR / "ui"

sys.path.insert(0, str(STUDIO_DIR))
from profile_engine import (
    FAN_SIZE_PRESETS, GPU_EXE, apply_custom_fans, build_from_profile,
    detect_cooling_mode, export_air_profile, generate_display_mesh,
    invalidate_air_head_cache, load_profile, read_air_head_cached, simulate,
)
from stl_builder import audit_stl_watertight, export_printable_stl_kit, normalize_custom_shape, primitives_to_tris

APP_VERSION = "2.1.0"
DEFAULT_PORT = 8790
LOCK = threading.Lock()
SEEN = [time.time()]
JOB = {
    "state": "idle", "name": "", "progress": 0.0, "step_text": "",
    "log": deque(maxlen=60), "t0": 0.0, "t1": 0.0, "saved": None,
    "error": "", "proc": None, "cancel": False,
}

GRID_PRESETS = {
    "fast": (4.0, 6.0),
    "fine": (3.0, 8.0),
    "ultra": (2.5, 10.0),
    "extreme": (2.0, 10.0),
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

# Backward-compatible alias using mtime+size prefix cache
read_air_head = read_air_head_cached


def list_all_results():
    items = []
    seen = set()
    for folder, default_cat, is_user in [
        (RESULTS_DIR, "ユーザー計算結果", True),
        (SHOWCASE_DIR, "2.5mm計算例 (FRAME 4500X)", False),
    ]:
        if not folder.exists():
            continue
        for fn in sorted(folder.glob("*.air"), reverse=True):
            rel = str(fn.relative_to(RESULTS_DIR)).replace("\\", "/")
            if rel in seen:
                continue
            seen.add(rel)
            try:
                h = read_air_head_cached(fn)
            except Exception:
                continue
            meta = h.get("studio_meta") or {
                "category": default_cat,
                "profile_id": h.get("profile_id", "frame4500x_rtx5090_aio360"),
                "c1_modules": [],
                "custom_plates": [],
            }
            items.append({"id": rel, "h": h, "meta": meta, "deletable": is_user})
    return items


def _parse_common_sim_inputs(req):
    pid = req.get("profile_id", "frame4500x_rtx5090_aio360")
    if pid not in PROFILES:
        raise ValueError(f"不明なプロファイル: {pid}")
    prof = PROFILES[pid]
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
    prof_eff = apply_custom_fans(prof, custom_fans)
    mods = [m for m in (req.get("c1_modules") or []) if m in prof.get("baffle_modules", {})]
    raw_customs = req.get("custom_plates") or []
    plate_prims = _clean_custom_plates(raw_customs)
    prims = []
    for m in mods:
        prims.extend(prof["baffle_modules"][m]["primitives"])
    prims.extend(plate_prims)
    return pid, prof, prof_eff, rpm_ov, dir_ov, w_ov, room, custom_fans, mods, raw_customs, plate_prims, prims


def validate_request_profile(req):
    """Run static CFD sealing/vent validation and 2-manifold STL audit without launching GPU solver."""
    pid, prof, prof_eff, rpm_ov, dir_ov, w_ov, _, custom_fans, mods, _, plate_prims, prims = _parse_common_sim_inputs(req)
    dx_v = _fin(req.get("dx", GRID_PRESETS.get(req.get("grid", "fast"), (4.0, 6.0))[0]), 1.5, 10.0, "格子幅 dx")
    c, X, Y, Z, I, F, hx_meta, total_W, _, _ = build_from_profile(
        prof, dx=dx_v, rpm_overrides=rpm_ov, dir_overrides=dir_ov,
        watts_overrides=w_ov, baffles=prims or None, custom_fans=custom_fans,
    )
    nz, ny, nx = c.sh
    stl_ok = True
    stl_parts = 0
    stl_issues = []
    if mods or plate_prims:
        tris = primitives_to_tris(prims)
        stl_parts = len(prims)
        rep = audit_stl_watertight(tris)
        stl_ok = bool(rep.get("watertight", False))
        if not stl_ok:
            stl_issues.append(f"非水密エッジ: boundary={rep.get('boundary_edges', 0)}, non_manifold={rep.get('non_manifold_edges', 0)}")
    warnings = list(I.get("warnings", [])) + stl_issues
    return {
        "ok": len(warnings) == 0 and stl_ok,
        "profile_id": pid,
        "dx_mm": dx_v,
        "grid_shape": [int(nx), int(ny), int(nz)],
        "total_cells": int(nx * ny * nz),
        "fluid_cells": int((c.fl == 0).sum()),
        "pocket_cells": int(I.get("pocket_cells", 0)),
        "active_fans": len(F),
        "hx_slots": len(c.hW),
        "total_W": round(float(total_W), 1),
        "stl_parts": stl_parts,
        "stl_watertight": stl_ok,
        "warnings": warnings,
    }


def delete_user_result(rel_id: str) -> str:
    """Safely delete a user-generated .air file in RESULTS_DIR root (never showcase/ or outside)."""
    rel = str(rel_id or "").strip().replace("\\", "/")
    if not rel or "/" in rel or ".." in rel or not rel.endswith(".air"):
        raise ValueError("削除できるのはユーザー計算結果 (.air) のみです（サンプル結果は保護されています）。")
    res_root = RESULTS_DIR.resolve()
    target = (RESULTS_DIR / rel).resolve()
    if target.parent != res_root or not target.is_file() or target.is_symlink():
        raise ValueError("指定された結果ファイルが見つからないか、削除対象外です。")
    target.unlink()
    invalidate_air_head_cache(target)
    return rel


def run_job_thread(req):
    tag = f"studio_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        pid, prof, prof_eff, rpm_ov, dir_ov, w_ov, room, custom_fans, mods, raw_customs, _, prims = _parse_common_sim_inputs(req)
        name = re.sub(r"[\x00-\x1f]", " ", str(req.get("name", ""))).strip()[:64] or "カスタム計算"
        dx, t_sec = GRID_PRESETS.get(req.get("grid", "fast"), (4.0, 6.0))
        use_fp16 = bool(req.get("fp16", False))
        use_rad = bool(req.get("rad", False))
        use_pcb = bool(req.get("pcb", False))
        coupling = "twoway" if (str(req.get("coupling", "oneway")).lower() == "twoway" and (use_rad or use_pcb)) else "oneway"

        if not GPU_EXE.exists():
            raise RuntimeError(f"GPUソルバーが見つかりません ({GPU_EXE})。先に python solver/build.py を実行してください。")

        env_extra = {
            "OAF_RAD": "1" if use_rad else "0",
            "OAF_PCB": "1" if use_pcb else "0",
            "OAF_COUPLING": coupling,
        }
        if req.get("hx_zones") is not None:
            env_extra["OAF_HX_ZONES"] = str(max(1, min(3, int(req["hx_zones"]))))

        def _on_prog(pct, txt):
            with LOCK:
                JOB["progress"] = float(pct)
                JOB["step_text"] = txt

        def _is_cancelled():
            with LOCK:
                return bool(JOB["cancel"])

        def _on_proc(p):
            with LOCK:
                JOB["proc"] = p

        def _on_log(line):
            with LOCK:
                JOB["log"].append(str(line)[:200])

        o, sim_meta = simulate(
            prof, dx=dx, seconds=t_sec, tag=tag, avg_from=0.60, fp16=use_fp16, trace=True,
            env_extra=env_extra, progress_cb=_on_prog, cancel_check=_is_cancelled,
            proc_cb=_on_proc, log_cb=_on_log,
            rpm_overrides=rpm_ov, dir_overrides=dir_ov, watts_overrides=w_ov,
            baffles=prims or None, custom_fans=custom_fans,
        )

        with LOCK:
            JOB["progress"] = 95.0
            JOB["step_text"] = "3D .air フィールドを圧縮・保存中..."

        c = sim_meta["c"]
        X, Y, Z = sim_meta["X"], sim_meta["Y"], sim_meta["Z"]
        I, r, hx_meta = sim_meta["I"], sim_meta["r"], sim_meta["hx_meta"]
        used_rpm, used_dir = sim_meta["rpm"], sim_meta["dirs"]

        # Compact stats_ci summary for key UI metrics to keep .air header lightweight
        ci_src = o.get("stats_ci") or {}
        ci_compact = {}
        for k_ci in ("Thx_gpu", "Tin_gpu", "Thx_rad", "Tin_rad", "Tvrm", "Tmem", "Tpch", "Tcase_avg"):
            if k_ci in ci_src and isinstance(ci_src[k_ci], dict):
                s = ci_src[k_ci]
                ci_compact[k_ci] = {
                    "ci95": s.get("ci95"),
                    "std": s.get("std"),
                    "n_eff": s.get("n_eff"),
                    "drift": s.get("drift"),
                    "stationary": s.get("stationary"),
                }

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        air_name = f"{tag}.air"
        meta = {
            "category": "ユーザー計算結果",
            "profile_id": pid,
            "grid_key": req.get("grid", "fast"),
            "Thx_gpu": round(o["Thx_gpu"], 2),
            "Tvrm": round(o["Tvrm"], 2),
            "Tmem": round(o["Tmem"], 2),
            "Tpch": round(o["Tpch"], 2),
            "Tcase_avg": round(o["Tcase_avg"], 2),
            "noise_db": o["noise_db"],
            "system_noise_db": o.get("system_noise_db"),
            "system_noise_prox_db": o.get("system_noise_prox_db"),
            "sum_rpm": o["sum_rpm"],
            "fan_flows": {f["id"]: round(o.get("Q_" + f["id"], 0.0), 1) for f in prof_eff.get("fans", [])},
            "c1_modules": mods,
            "custom_plates": raw_customs[:24],
            "fp16": use_fp16,
            "rad": use_rad,
            "pcb": use_pcb,
            "coupling": coupling,
            "warnings": I["warnings"],
            "mlups": o.get("mlups"),
            "gpu_name": o.get("gpu_name"),
            "les_iq": o.get("les_iq"),
            "stats_ci": ci_compact or None,
        }
        if o.get("radiation", {}).get("enabled"):
            meta["radiation_summary"] = o["radiation"]
        if o.get("pcb", {}).get("enabled"):
            meta["pcb_summary"] = o["pcb"]
        if o.get("twoway_feedback"):
            meta["twoway_feedback"] = o["twoway_feedback"]
        if custom_fans is not None:
            meta["custom_fans"] = prof_eff["fans"]

        export_air_profile(
            RESULTS_DIR / air_name, name, prof_eff, r, c, X, Y, Z, o, used_rpm, used_dir,
            {k: v["watts"] for k, v in hx_meta.items()}, room=room, studio_meta=meta,
        )
        with LOCK:
            JOB.update(state="done", progress=100.0, step_text="完了", saved=air_name, t1=time.time())
    except InterruptedError:
        with LOCK:
            JOB.update(state="stopped", step_text="中止しました", proc=None, t1=time.time())
    except Exception as e:
        with LOCK:
            if JOB.get("cancel"):
                JOB.update(state="stopped", step_text="中止しました", proc=None, t1=time.time())
            else:
                JOB.update(state="fail", error=str(e), proc=None, t1=time.time())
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
                return self.send_data({
                    "app": "open-airflow-studio",
                    "version": APP_VERSION,
                    "features": ["aa_pattern", "vreman_sgs", "batch_means_ci", "les_iq", "radiation_pcb_cht", "grid_2mm"],
                })
            if p == "/api/profiles":
                return self.send_data({
                    pid: {
                        "id": pr["id"], "name": pr["name"], "description": pr.get("description", ""),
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
                    return self.send_data({
                        "state": JOB["state"], "name": JOB["name"], "progress": JOB["progress"],
                        "step_text": JOB["step_text"], "saved": JOB["saved"], "error": JOB["error"],
                        "sec": sec, "log": list(JOB["log"]),
                    })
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
                if n <= 0 or n >= 1_000_000:
                    data = {}
                else:
                    data = json.loads(self.rfile.read(n).decode("utf-8"))
                if self.path == "/api/run":
                    with LOCK:
                        if JOB["state"] == "run":
                            return self.send_data({"error": "他の計算が実行中です"}, code=409)
                        JOB["log"].clear()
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
                if self.path == "/api/validate":
                    return self.send_data(validate_request_profile(data))
                if self.path == "/api/delete_result":
                    deleted = delete_user_result(data.get("id", ""))
                    return self.send_data({"ok": True, "deleted": deleted})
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
                    mesh = generate_display_mesh(PROFILES[pid], custom_fans=cf)
                    return self.send_data(mesh)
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
    print(f"OpenAirflow Studio v{APP_VERSION} running at {url}", flush=True)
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
