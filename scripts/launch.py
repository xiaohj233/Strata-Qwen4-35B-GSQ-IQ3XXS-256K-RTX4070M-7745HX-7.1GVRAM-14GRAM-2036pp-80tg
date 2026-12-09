#!/usr/bin/env python3
"""
Standalone launcher for Strata 0.1.77 + Qwen4-35B-A3B GSQ-IQ3_XXS (256K Universal).
- 100% self-contained relative paths inside the repository root (portable).
- Forces NORMAL_PRIORITY_CLASS to prevent BelowNormal CPU throttling (-28% decode loss).
- Optional GPU thermal watchdog (default 85.0 C) and graceful Ctrl+C unload.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_EXE = ROOT / "bin" / "strata.exe"
RUNTIME_DIR = ROOT / "runtime"
TEMPLATE_CFG = ROOT / "configs" / "config-256k-universal.template.json"
LOGS_DIR = ROOT / "logs"

REQUIRED_ASSETS = [
    BIN_EXE,
    ROOT / "bin" / "cublas64_13.dll",
    ROOT / "bin" / "cublasLt64_13.dll",
    ROOT / "models" / "gsq-pack" / "tokenizer",
    ROOT / "models" / "gsq-trunk40.gguf",
    ROOT / "models" / "Qwen4-35B-A3B-CHiPS-Abliterated-UD-Q8_K_XL-00002-of-00002.gguf",
    ROOT / "models" / "r156-agent-static-hybrid-profile.bin",
    ROOT / "models" / "radixark-cb9d9b2-q4-q4.pack",
    ROOT / "models" / "draft-vocab-r91.bin",
    RUNTIME_DIR / "serve" / "server.py",
]


def resolve_relative_paths(cfg: dict) -> dict:
    """Resolve ./ relative paths inside the template config against ROOT."""
    def res(val: str) -> str:
        if isinstance(val, str) and val.startswith("./"):
            return str((ROOT / val[2:]).resolve())
        return val

    out = json.loads(json.dumps(cfg))
    out["exe"] = res(out["exe"])
    out["cwd"] = res(out["cwd"])
    out["tokenizer"] = res(out["tokenizer"])
    out["log"] = res(out["log"])
    out["args"] = [res(x) for x in out.get("args", [])]
    out["user_args"] = [res(x) for x in out.get("user_args", [])]
    if "dflash2" in out and "pack" in out["dflash2"]:
        out["dflash2"]["pack"] = res(out["dflash2"]["pack"])
    return out


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def get_free_ram_gib() -> float | None:
    try:
        import psutil  # type: ignore
        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        return None


def get_gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def set_normal_priority() -> None:
    """Force Windows NORMAL_PRIORITY_CLASS so child strata.exe never inherits BelowNormal."""
    if os.name != "nt":
        return
    try:
        import ctypes
        NORMAL_PRIORITY_CLASS = 0x00000020
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def check_environment(min_ram_gib: float, host: str, port: int) -> bool:
    ok = True
    for p in REQUIRED_ASSETS:
        if not p.exists():
            print(f"[ERROR] Missing required file: {p}", file=sys.stderr)
            ok = False
    if not TEMPLATE_CFG.is_file():
        print(f"[ERROR] Missing config template: {TEMPLATE_CFG}", file=sys.stderr)
        ok = False
    if port_in_use(host, port):
        print(f"[ERROR] Port {host}:{port} is already in use. Close the existing service or pass --port.", file=sys.stderr)
        ok = False
    ram = get_free_ram_gib()
    if ram is not None:
        print(f"[INFO] Available RAM: {ram:.2f} GiB (recommended >= {min_ram_gib:.1f} GiB for 9.54 GiB pinned experts + 2 GiB KV)")
        if ram < min_ram_gib:
            print(f"[WARN] Available RAM ({ram:.2f} GiB) is below {min_ram_gib:.1f} GiB; if Windows commit hits 100%, close WSL/heavy apps (e.g. `wsl --shutdown`).")
    temp = get_gpu_temp_c()
    if temp is not None:
        print(f"[INFO] GPU current temp: {temp:.1f} C")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone launcher for Strata Qwen4-35B-A3B GSQ-IQ3_XXS 256K")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--max-temp", type=float, default=85.0, help="GPU thermal hard-stop in Celsius (0 to disable)")
    ap.add_argument("--min-ram", type=float, default=14.0, help="Advisory minimum free RAM in GiB")
    ap.add_argument("--check", action="store_true", help="Verify files and port without starting the model")
    args = ap.parse_args()

    set_normal_priority()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    if not check_environment(args.min_ram, args.host, args.port):
        return 2

    if args.check:
        print("[PASS] Standalone environment check passed (ready to launch).")
        return 0

    cfg = resolve_relative_paths(json.loads(TEMPLATE_CFG.read_text(encoding="utf-8-sig")))
    runtime_cfg_path = LOGS_DIR / "runtime-active.json"
    runtime_cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    # Add runtime dir to PYTHONPATH for serve/server.py
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{RUNTIME_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(RUNTIME_DIR)
    env["PYTHONUTF8"] = "1"

    cmd = [
        sys.executable,
        "-B",
        "-u",
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        str(runtime_cfg_path),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--parallel",
        "1",
        "--offline",
    ]

    creationflags = 0x00000020 if os.name == "nt" else 0  # NORMAL_PRIORITY_CLASS
    print(f"[START] Launching Qwen4-35B-A3B GSQ-IQ3_XXS (256K Universal) on http://{args.host}:{args.port}/v1 ...")
    print(f"[INFO] Thermal watchdog: {args.max_temp:.1f} C | Press Ctrl+C to stop cleanly.")

    proc = subprocess.Popen(cmd, cwd=str(RUNTIME_DIR), env=env, creationflags=creationflags)
    stop_event = threading.Event()

    def thermal_watch() -> None:
        if args.max_temp <= 0:
            return
        while not stop_event.is_set() and proc.poll() is None:
            t = get_gpu_temp_c()
            if t is not None and t >= args.max_temp:
                print(f"\n[WATCHDOG] GPU temp {t:.1f} C >= {args.max_temp:.1f} C! Stopping server for hardware safety...", file=sys.stderr, flush=True)
                proc.terminate()
                break
            stop_event.wait(1.0)

    def wait_ready() -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        url = f"http://{args.host}:{args.port}/health"
        while not stop_event.is_set() and proc.poll() is None:
            try:
                with opener.open(url, timeout=0.5) as r:
                    if r.status == 200:
                        print(f"\n[READY] OpenAI API: http://{args.host}:{args.port}/v1 (model: qwen4-35b-a3b-ud-iq3_xxs)", flush=True)
                        return
            except Exception:
                pass
            stop_event.wait(0.5)

    threading.Thread(target=thermal_watch, daemon=True).start()
    threading.Thread(target=wait_ready, daemon=True).start()

    try:
        return proc.wait()
    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C received, shutting down cleanly...")
        stop_event.set()
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0
    finally:
        stop_event.set()


if __name__ == "__main__":
    sys.exit(main())
