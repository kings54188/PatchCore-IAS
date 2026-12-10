#!/usr/bin/env python3
"""AC power guard and CPU frequency/governor telemetry helper for E7 (P-D) rerun."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
ABORT_LOG = OUT_DIR / "ac_power_abort.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception:
        return None


def read_ac_and_battery() -> dict:
    ps_root = Path("/sys/class/power_supply")
    mains_online: int | None = None
    mains_name: str | None = None
    battery_capacity: int | None = None
    battery_status: str | None = None
    battery_name: str | None = None

    if ps_root.is_dir():
        for dev in sorted(ps_root.iterdir()):
            ptype = _read_text(dev / "type")
            if ptype == "Mains":
                val = _read_text(dev / "online")
                if val is not None and val.isdigit():
                    mains_online = int(val)
                    mains_name = dev.name
            elif ptype == "Battery":
                cap = _read_text(dev / "capacity")
                st = _read_text(dev / "status")
                if cap is not None and cap.isdigit():
                    battery_capacity = int(cap)
                    battery_name = dev.name
                if st is not None:
                    battery_status = st

    return {
        "ac_supply": mains_name,
        "ac_online": mains_online,
        "battery_supply": battery_name,
        "battery_capacity_pct": battery_capacity,
        "battery_status": battery_status,
    }


def read_cpu_topology() -> dict:
    cpu_model = platform.processor() or "unknown"
    logical_cores = os.cpu_count()
    physical_cores = None
    cpu_max_mhz = None
    cpu_min_mhz = None
    try:
        env = os.environ.copy()
        env["LC_ALL"] = "C"
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL, env=env)
        cores_per_socket = None
        sockets = None
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = [x.strip() for x in line.split(":", 1)]
            if k == "Model name":
                cpu_model = v
            elif k == "Core(s) per socket":
                cores_per_socket = int(v)
            elif k == "Socket(s)":
                sockets = int(v)
            elif k == "CPU max MHz":
                cpu_max_mhz = float(v)
            elif k == "CPU min MHz":
                cpu_min_mhz = float(v)
        if cores_per_socket and sockets:
            physical_cores = cores_per_socket * sockets
    except Exception:
        pass
    return {
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "cpu_min_mhz": cpu_min_mhz,
        "cpu_max_mhz": cpu_max_mhz,
    }


def read_cpu_freq_policy() -> dict:
    cpu_root = Path("/sys/devices/system/cpu")
    governors: set[str] = set()
    epps: set[str] = set()
    cur_freqs_mhz: list[float] = []

    if cpu_root.is_dir():
        for cpu_dir in sorted(cpu_root.glob("cpu[0-9]*")):
            cpufreq = cpu_dir / "cpufreq"
            if not cpufreq.is_dir():
                continue
            gov = _read_text(cpufreq / "scaling_governor")
            if gov:
                governors.add(gov)
            epp = _read_text(cpufreq / "energy_performance_preference")
            if epp:
                epps.add(epp)
            cur = _read_text(cpufreq / "scaling_cur_freq")
            if cur and cur.isdigit():
                cur_freqs_mhz.append(int(cur) / 1000.0)

    return {
        "scaling_governors": sorted(governors),
        "scaling_governor": sorted(governors)[0] if len(governors) == 1 else ",".join(sorted(governors)),
        "energy_performance_preferences": sorted(epps),
        "energy_performance_preference": sorted(epps)[0] if len(epps) == 1 else ",".join(sorted(epps)),
        "cur_freq_mhz_min": round(min(cur_freqs_mhz), 1) if cur_freqs_mhz else None,
        "cur_freq_mhz_mean": round(sum(cur_freqs_mhz) / len(cur_freqs_mhz), 1) if cur_freqs_mhz else None,
        "cur_freq_mhz_max": round(max(cur_freqs_mhz), 1) if cur_freqs_mhz else None,
    }


def capture_telemetry(stage: str) -> dict:
    power = read_ac_and_battery()
    freq = read_cpu_freq_policy()
    topo = read_cpu_topology()
    return {
        "timestamp": now_iso(),
        "stage": stage,
        **power,
        "cpu_model": topo["cpu_model"],
        "scaling_governor": freq["scaling_governor"],
        "energy_performance_preference": freq["energy_performance_preference"],
        "cur_freq_mhz_min": freq["cur_freq_mhz_min"],
        "cur_freq_mhz_mean": freq["cur_freq_mhz_mean"],
        "cur_freq_mhz_max": freq["cur_freq_mhz_max"],
        "loadavg": [round(x, 3) for x in os.getloadavg()],
    }


def require_ac_online(stage: str, *, fast: bool = False) -> dict:
    """Verify AC power is online (ac_online == 1). Abort immediately and log if offline."""
    if fast:
        power = read_ac_and_battery()
        if power["ac_online"] != 1:
            snap = capture_telemetry(stage)
            snap["reason"] = "AC power lost during E7 benchmark; aborted immediately to prevent battery-mode contamination."
            ABORT_LOG.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            raise RuntimeError(f"AC_POWER_LOST at {stage}: {power}")
        return power

    snap = capture_telemetry(stage)
    if snap["ac_online"] != 1:
        snap["reason"] = "AC power offline at E7 checkpoint; aborted immediately to prevent battery-mode contamination."
        ABORT_LOG.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise RuntimeError(f"AC_POWER_LOST at {stage}: ac_online={snap['ac_online']}, battery={snap['battery_capacity_pct']}%")
    return snap
