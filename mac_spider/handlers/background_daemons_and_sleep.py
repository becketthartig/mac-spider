import re
import shutil
import subprocess
from mac_spider.handlers.base import HandlerResult


def _get_sleep_blockers() -> list[dict]:
    """Parses pmset -g assertions to find processes preventing display or system sleep."""
    blockers = []
    try:
        proc = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, timeout=3)
        for line in proc.stdout.splitlines():
            # Example: pid 667(Google Chrome): [0x000123] 00:05:12 PreventUserIdleSystemSleep named: "Video Wake Lock"
            match = re.search(
                r"pid\s+(\d+)\(([^)]+)\):.*?(PreventUserIdleSystemSleep|PreventUserIdleDisplaySleep|PreventSystemSleep)\s+named:\s+\"([^\"]+)\"",
                line,
            )
            if match:
                pid, process_name, assertion_type, reason = match.groups()
                blockers.append({
                    "pid": int(pid),
                    "process": process_name,
                    "assertion": assertion_type,
                    "reason": reason,
                })
    except Exception:
        pass
    return blockers


def _get_brew_services() -> list[dict]:
    """Lists running Homebrew background services if brew is installed."""
    if not shutil.which("brew"):
        return []
    services = []
    try:
        proc = subprocess.run(["brew", "services", "list"], capture_output=True, text=True, timeout=4)
        for line in proc.stdout.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "started":
                services.append({"name": parts[0], "status": parts[1], "user": parts[2] if len(parts) > 2 else ""})
    except Exception:
        pass
    return services


def _get_third_party_launch_agents() -> list[dict]:
    """Lists active third-party user launchd agents (excluding com.apple.*)."""
    agents = []
    try:
        proc = subprocess.run(["launchctl", "list"], capture_output=True, text=True, timeout=3)
        for line in proc.stdout.splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) == 3:
                pid_str, exit_code, label = parts
                if label.startswith("com.apple.") or "application.com.apple." in label:
                    continue
                if pid_str != "-":
                    clean_label = re.sub(r"^application\.", "", label)
                    agents.append({"pid": int(pid_str), "label": clean_label})
    except Exception:
        pass
    return agents[:12]


def run_background_daemons_and_sleep(query: str = "") -> HandlerResult:
    blockers = _get_sleep_blockers()
    brew_svcs = _get_brew_services()
    launch_agents = _get_third_party_launch_agents()

    lines = [f"Active Sleep/Idle Blockers ({len(blockers)}):"]
    if blockers:
        for b in blockers:
            lines.append(f"  - {b['process']} (PID {b['pid']}): {b['assertion']} ({b['reason']})")
    else:
        lines.append("  - None (Mac can sleep normally)")

    lines.append(f"\nRunning Homebrew Services ({len(brew_svcs)}):")
    if brew_svcs:
        for s in brew_svcs:
            lines.append(f"  - {s['name']} (user: {s['user'] or 'default'})")
    else:
        lines.append("  - None running")

    lines.append(f"\nActive Third-Party Background Agents ({len(launch_agents)} shown):")
    if launch_agents:
        for a in launch_agents:
            lines.append(f"  - {a['label']} (PID {a['pid']})")
    else:
        lines.append("  - None detected")

    return HandlerResult(
        intent="background_daemons_and_sleep",
        status="warning" if len(blockers) >= 3 else "ok",
        summary="\n".join(lines),
        data={
            "sleep_blockers": blockers,
            "brew_services": brew_svcs,
            "third_party_agents": launch_agents,
        },
    )
