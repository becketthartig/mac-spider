import re
import subprocess
import time
import psutil
from mac_spider.handlers.base import HandlerResult


def _get_thermal_status() -> dict:
    """Reads macOS thermal pressure / CPU speed limit without sudo."""
    try:
        proc = subprocess.run(
            ["pmset", "-g", "therm"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        raw = proc.stdout.strip()
        metrics: dict[str, int] = {}
        for key, val in re.findall(r"([A-Za-z_]+)\s*=\s*(\d+)", raw):
            metrics[key] = int(val)

        speed_limit = metrics.get("CPU_Speed_Limit", 100)
        throttled = speed_limit < 100 or (
            "warning" in raw.lower() and "no thermal warning" not in raw.lower()
        )

        return {
            "throttled": throttled,
            "cpu_speed_limit_pct": speed_limit,
            "raw_metrics": metrics,
            "raw_output": raw,
        }
    except Exception as exc:
        return {"throttled": False, "cpu_speed_limit_pct": 100, "error": str(exc)}


def _sample_processes(sample_window: float = 0.5, top_n: int = 5) -> tuple[list[dict], list[dict]]:
    """Samples live CPU% and RSS memory across all processes in one shared window."""
    primed: dict[int, psutil.Process] = {}

    # Pass 1: Prime CPU counters (first call returns 0.0 by design)
    for proc in psutil.process_iter(attrs=["pid", "name"]):
        try:
            proc.cpu_percent(interval=None)
            primed[proc.pid] = proc
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    time.sleep(sample_window)

    # Pass 2: Read CPU delta and memory footprint
    snapshots = []
    for pid, proc in primed.items():
        try:
            with proc.oneshot():
                name = proc.name()
                cpu = proc.cpu_percent(interval=None)
                mem_mb = proc.memory_info().rss / (1024 ** 2)
                snapshots.append({
                    "pid": pid,
                    "name": name,
                    "cpu_pct": round(cpu, 1),
                    "mem_mb": round(mem_mb, 1),
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    top_cpu = sorted(snapshots, key=lambda x: x["cpu_pct"], reverse=True)[:top_n]
    top_mem = sorted(snapshots, key=lambda x: x["mem_mb"], reverse=True)[:top_n]
    return top_cpu, top_mem


def run_thermal_and_load_triage(query: str = "") -> HandlerResult:
    therm = _get_thermal_status()
    top_cpu, top_mem = _sample_processes(sample_window=0.5, top_n=5)

    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    load_1m, load_5m, load_15m = psutil.getloadavg()
    cores = psutil.cpu_count(logical=True) or 8

    ram_used_gb = round((vm.total - vm.available) / (1024 ** 3), 2)
    ram_total_gb = round(vm.total / (1024 ** 3), 2)
    swap_used_gb = round(swap.used / (1024 ** 3), 2)

    # Flag warning if thermally throttled, high load, or heavy swap pressure
    is_warning = (
        therm.get("throttled", False)
        or (top_cpu and top_cpu[0]["cpu_pct"] > 120.0)
        or swap_used_gb > 2.0
    )

    lines = [
        f"Thermal State: {'THROTTLED' if therm.get('throttled') else 'Normal'} "
        f"(CPU Speed Limit: {therm.get('cpu_speed_limit_pct', 100)}%)",
        f"Load Avg (1m/5m/15m): {load_1m:.2f}, {load_5m:.2f}, {load_15m:.2f} across {cores} cores",
        f"Memory: {ram_used_gb}/{ram_total_gb} GB used ({vm.percent}%) | Swap: {swap_used_gb} GB",
        "",
        "Top CPU Consumers:",
    ]
    for p in top_cpu:
        lines.append(f"  - {p['name']} (PID {p['pid']}): {p['cpu_pct']}% CPU | {p['mem_mb']} MB RAM")

    lines.append("\nTop Memory Consumers:")
    for p in top_mem:
        lines.append(f"  - {p['name']} (PID {p['pid']}): {p['mem_mb']} MB RAM | {p['cpu_pct']}% CPU")

    return HandlerResult(
        intent="thermal_and_load_triage",
        status="warning" if is_warning else "ok",
        summary="\n".join(lines),
        data={
            "thermal": therm,
            "load_avg": {"1m": load_1m, "5m": load_5m, "15m": load_15m, "cores": cores},
            "memory": {
                "used_gb": ram_used_gb,
                "total_gb": ram_total_gb,
                "percent": vm.percent,
                "swap_used_gb": swap_used_gb,
            },
            "top_cpu": top_cpu,
            "top_mem": top_mem,
        },
    )
