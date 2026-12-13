from typing import Callable
from mac_spider.handlers.base import HandlerResult
from mac_spider.handlers.thermal_and_load_triage import run_thermal_and_load_triage
from mac_spider.handlers.directory_and_disk_usage import run_directory_and_disk_usage
from mac_spider.handlers.duplicate_file_finder import run_duplicate_file_finder
from mac_spider.handlers.peripherals_and_displays import run_peripherals_and_displays
from mac_spider.handlers.wifi_and_lan_diagnostics import run_wifi_and_lan_diagnostics
from mac_spider.handlers.background_daemons_and_sleep import run_background_daemons_and_sleep

TIER1_HANDLERS: dict[str, Callable[[str], HandlerResult]] = {
    "thermal_and_load_triage": run_thermal_and_load_triage,
    "directory_and_disk_usage": run_directory_and_disk_usage,
    "duplicate_file_finder": run_duplicate_file_finder,
    "peripherals_and_displays": run_peripherals_and_displays,
    "wifi_and_lan_diagnostics": run_wifi_and_lan_diagnostics,
    "background_daemons_and_sleep": run_background_daemons_and_sleep,
}

INTENT_LABELS: list[str] = [
    *TIER1_HANDLERS.keys(),
    "open_ended_rag_and_chat",  # Class index 6 -> Tier 2 handoff
]


def dispatch_tier1(intent: str, query: str) -> HandlerResult:
    """Executes the deterministic handler matching `intent`."""
    handler = TIER1_HANDLERS.get(intent)
    if handler is None:
        return HandlerResult(
            intent=intent,
            status="error",
            summary=f"Unknown Tier-1 intent: {intent}",
        )
    return handler(query)
