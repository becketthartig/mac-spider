import re
import socket
import subprocess
import time
from mac_spider.handlers.base import HandlerResult


def _get_wifi_link() -> dict:
    """Reads active Wi-Fi interface stats via system_profiler SPAirPortDataType."""
    info = {"connected": False, "interface": "en0", "ip": None, "channel": None, "snr_db": None, "tx_rate": None}
    try:
        ip_proc = subprocess.run(["ipconfig", "getifaddr", "en0"], capture_output=True, text=True, timeout=2)
        if ip_proc.returncode == 0 and ip_proc.stdout.strip():
            info["ip"] = ip_proc.stdout.strip()
            info["connected"] = True

        sp_proc = subprocess.run(
            ["system_profiler", "SPAirPortDataType"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = sp_proc.stdout
        if "Status: Connected" in out:
            info["connected"] = True

        chan_match = re.search(r"Channel:\s*(.+)", out)
        snr_match = re.search(r"Signal / Noise:\s*(-?\d+\s*dBm\s*/\s*-?\d+\s*dBm)", out)
        rate_match = re.search(r"Transmit Rate:\s*(\d+)", out)

        if chan_match:
            info["channel"] = chan_match.group(1).strip()
        if snr_match:
            info["snr_db"] = snr_match.group(1).strip()
        if rate_match:
            info["tx_rate"] = f"{rate_match.group(1)} Mbps"
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _get_default_gateway() -> str | None:
    try:
        proc = subprocess.run(["route", "-n", "get", "default"], capture_output=True, text=True, timeout=2)
        match = re.search(r"gateway:\s*(\d+\.\d+\.\d+\.\d+)", proc.stdout)
        return match.group(1) if match else None
    except Exception:
        return None


def _ping_ms(host: str) -> float | None:
    try:
        proc = subprocess.run(["ping", "-c", "3", "-W", "1000", host], capture_output=True, text=True, timeout=5)
        match = re.search(r"round-trip min/avg/max/stddev = [\d.]+/([\d.]+)/", proc.stdout)
        return round(float(match.group(1)), 1) if match else None
    except Exception:
        return None


def _dns_lookup_ms(domain: str = "apple.com") -> float | None:
    start = time.perf_counter()
    try:
        socket.gethostbyname(domain)
        return round((time.perf_counter() - start) * 1000, 1)
    except Exception:
        return None


def _scan_lan_arp() -> list[dict]:
    """Reads cached LAN neighbors from the local ARP table."""
    neighbors = []
    try:
        proc = subprocess.run(["arp", "-a"], capture_output=True, text=True, timeout=3)
        for line in proc.stdout.splitlines():
            match = re.search(r"^(\S+)\s+\((\d+\.\d+\.\d+\.\d+)\)\s+at\s+([0-9a-f:]+)\s+on\s+(\S+)", line)
            if match:
                host, ip, mac, iface = match.groups()
                if mac != "(incomplete)" and not ip.endswith(".255") and not ip.startswith("224."):
                    neighbors.append({
                        "hostname": "unknown" if host == "?" else host,
                        "ip": ip,
                        "mac": mac,
                        "interface": iface,
                    })
    except Exception:
        pass
    return neighbors


def run_wifi_and_lan_diagnostics(query: str = "") -> HandlerResult:
    wifi = _get_wifi_link()
    gateway = _get_default_gateway()
    gw_ping = _ping_ms(gateway) if gateway else None
    wan_ping = _ping_ms("1.1.1.1")
    dns_ms = _dns_lookup_ms("apple.com")
    lan_devices = _scan_lan_arp()

    high_latency = (gw_ping is not None and gw_ping > 40.0) or (wan_ping is not None and wan_ping > 100.0)
    is_warning = not wifi["connected"] or high_latency

    lines = [
        f"Wi-Fi Status: {'Connected' if wifi['connected'] else 'Disconnected'} (Local IP: {wifi['ip'] or 'N/A'})",
        f"Link Details: Channel {wifi['channel'] or 'N/A'} | Signal/Noise: {wifi['snr_db'] or 'N/A'} | Tx Rate: {wifi['tx_rate'] or 'N/A'}",
        f"Latency: Router ({gateway or 'N/A'}) = {gw_ping} ms | Internet (1.1.1.1) = {wan_ping} ms | DNS = {dns_ms} ms",
        "",
        f"Active LAN Devices ({len(lan_devices)} found in ARP cache):",
    ]
    for dev in lan_devices[:10]:
        lines.append(f"  - {dev['ip']} ({dev['hostname']}) [{dev['mac']}]")

    return HandlerResult(
        intent="wifi_and_lan_diagnostics",
        status="warning" if is_warning else "ok",
        summary="\n".join(lines),
        data={
            "wifi": wifi,
            "gateway": gateway,
            "latency_ms": {"gateway": gw_ping, "internet": wan_ping, "dns": dns_ms},
            "lan_devices": lan_devices,
        },
    )
