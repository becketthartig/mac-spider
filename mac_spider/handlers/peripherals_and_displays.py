import json
import subprocess
from mac_spider.handlers.base import HandlerResult


def _run_system_profiler(*data_types: str) -> dict:
    """Runs system_profiler with -json for structured hardware parsing."""
    try:
        proc = subprocess.run(
            ["system_profiler", "-json", *data_types],
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    return {}


def _extract_bluetooth(sp_data: dict) -> list[dict]:
    devices: list[dict] = []
    bt_entries = sp_data.get("SPBluetoothDataType", [])
    for entry in bt_entries:
        connected = entry.get("device_connected", [])
        for dev_map in connected:
            for name, details in dev_map.items():
                if not isinstance(details, dict):
                    continue
                battery = (
                    details.get("device_batteryLevelMain")
                    or details.get("device_batteryLevelCase")
                    or details.get("device_batteryPercent")
                )
                devices.append({
                    "name": name,
                    "type": details.get("device_minorType", "Peripheral"),
                    "battery": battery,
                    "address": details.get("device_address", ""),
                })
    return devices


def _extract_displays(sp_data: dict) -> list[dict]:
    displays: list[dict] = []
    for gpu in sp_data.get("SPDisplaysDataType", []):
        for ndrv in gpu.get("spdisplays_ndrvs", []):
            is_builtin = ndrv.get("spdisplays_connection_type") == "spdisplays_internal"
            displays.append({
                "name": ndrv.get("_name", "Unknown Display"),
                "resolution": ndrv.get("_spdisplays_resolution", "Unknown"),
                "pixels": ndrv.get("_spdisplays_pixels", ""),
                "internal": is_builtin,
                "main": ndrv.get("spdisplays_main") == "spdisplays_yes",
            })
    return displays


def _extract_usb(sp_data: dict) -> list[dict]:
    usb_devices: list[dict] = []

    def _walk_usb(items: list[dict]) -> None:
        for item in items:
            name = item.get("_name", "")
            # Filter out internal Apple T2/USB host buses so only real devices appear
            if name and "Bus" not in name and "Host Controller" not in name:
                usb_devices.append({
                    "name": name,
                    "vendor": item.get("manufacturer", "Unknown"),
                    "speed": item.get("device_speed", ""),
                })
            if "_items" in item:
                _walk_usb(item["_items"])

    _walk_usb(sp_data.get("SPUSBDataType", []))
    return usb_devices


def run_peripherals_and_displays(query: str = "") -> HandlerResult:
    raw = _run_system_profiler("SPBluetoothDataType", "SPDisplaysDataType", "SPUSBDataType")
    bt_devices = _extract_bluetooth(raw)
    displays = _extract_displays(raw)
    usb_devices = _extract_usb(raw)

    lines = ["Connected Displays:"]
    if displays:
        for d in displays:
            tag = "Built-in" if d["internal"] else "External"
            lines.append(f"  - {d['name']} ({tag}): {d['resolution']}")
    else:
        lines.append("  - None detected")

    lines.append("\nConnected Bluetooth Peripherals:")
    if bt_devices:
        for b in bt_devices:
            batt_str = f" | Battery: {b['battery']}" if b["battery"] else ""
            lines.append(f"  - {b['name']} [{b['type']}]{batt_str}")
    else:
        lines.append("  - No active Bluetooth devices")

    lines.append("\nUSB Devices:")
    if usb_devices:
        for u in usb_devices:
            lines.append(f"  - {u['name']} ({u['vendor']})")
    else:
        lines.append("  - No external USB devices")

    low_battery = any(
        b["battery"] and int("".join(ch for ch in str(b["battery"]) if ch.isdigit()) or "100") < 20
        for b in bt_devices
    )

    return HandlerResult(
        intent="peripherals_and_displays",
        status="warning" if low_battery else "ok",
        summary="\n".join(lines),
        data={
            "displays": displays,
            "bluetooth": bt_devices,
            "usb": usb_devices,
        },
    )
