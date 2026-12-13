from dataclasses import dataclass, field, asdict
from typing import Any
import json


@dataclass
class HandlerResult:
    intent: str
    status: str          # "ok" | "warning" | "error"
    summary: str         # Clean human-readable text output
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)