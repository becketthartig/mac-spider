from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from mac_spider.handlers.base import HandlerResult
from mac_spider.handlers.registry import INTENT_LABELS, TIER1_HANDLERS, dispatch_tier1

DEFAULT_MODEL_DIR = Path("models/modernbert-router")


@dataclass
class RouteResponse:
    query: str
    intent: str
    tier: int  # 1 = deterministic OS telemetry, 2 = MLX RAG / open-ended chat
    confidence: float
    latency_ms: float
    all_scores: dict[str, float] = field(default_factory=dict)
    handler_result: HandlerResult | None = None


class IntentRouter:
    """Thread-safe ModernBERT classifier with hot-reload support for active learning."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, auto_reload: bool = True) -> None:
        self.model_dir = Path(model_dir)
        self.auto_reload = auto_reload
        self._lock = threading.RLock()
        self._device = self._select_device()
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self._loaded_mtime: float = 0.0

        self.reload()

    @staticmethod
    def _select_device() -> torch.device:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _get_checkpoint_mtime(self) -> float:
        weights_file = self.model_dir / "model.safetensors"
        config_file = self.model_dir / "config.json"
        mtimes = [p.stat().st_mtime for p in (weights_file, config_file) if p.exists()]
        return max(mtimes) if mtimes else 0.0

    def reload(self) -> None:
        """Loads or hot-reloads fine-tuned weights from disk under a thread lock."""
        if not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Router checkpoint not found at '{self.model_dir}'. "
                "Run `python -m mac_spider.routers.train_router` first."
            )

        with self._lock:
            tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
            model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
            model.to(self._device)
            model.eval()

            raw_id2label = getattr(model.config, "id2label", None)
            if raw_id2label:
                self._id2label = {int(k): v for k, v in raw_id2label.items()}
            else:
                self._id2label = {idx: label for idx, label in enumerate(INTENT_LABELS)}

            self._tokenizer = tokenizer
            self._model = model
            self._loaded_mtime = self._get_checkpoint_mtime()

    def _maybe_reload(self) -> None:
        if self.auto_reload and self._get_checkpoint_mtime() > self._loaded_mtime:
            self.reload()

    @torch.inference_mode()
    def predict(self, query: str) -> tuple[str, float, dict[str, float]]:
        """Returns (predicted_intent, top_probability, full_class_probabilities)."""
        self._maybe_reload()

        with self._lock:
            inputs = self._tokenizer(
                query,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            logits = self._model(**inputs).logits.squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

            pred_idx = int(torch.argmax(logits).item())
            intent = self._id2label[pred_idx]
            confidence = round(float(probs[pred_idx]), 4)
            scores = {
                self._id2label[i]: round(float(p), 4)
                for i, p in enumerate(probs)
            }
            return intent, confidence, scores

    def route(self, query: str) -> RouteResponse:
        """Classifies `query` and executes Tier-1 telemetry if matched, else flags Tier 2."""
        t0 = time.perf_counter()
        intent, confidence, scores = self.predict(query)
        classify_ms = round((time.perf_counter() - t0) * 1000, 2)

        if intent in TIER1_HANDLERS:
            result = dispatch_tier1(intent, query)
            return RouteResponse(
                query=query,
                intent=intent,
                tier=1,
                confidence=confidence,
                latency_ms=classify_ms,
                all_scores=scores,
                handler_result=result,
            )

        return RouteResponse(
            query=query,
            intent=intent,
            tier=2,
            confidence=confidence,
            latency_ms=classify_ms,
            all_scores=scores,
            handler_result=None,
        )


# Singleton instance for FastAPI endpoints and CLI testing
_router_instance: IntentRouter | None = None
_singleton_lock = threading.Lock()


def get_router(model_dir: Path | str = DEFAULT_MODEL_DIR) -> IntentRouter:
    global _router_instance
    if _router_instance is None:
        with _singleton_lock:
            if _router_instance is None:
                _router_instance = IntentRouter(model_dir=model_dir)
    return _router_instance


if __name__ == "__main__":
    router = get_router()
    test_prompts = [
        "Why is my MacBook burning up right now?",
        "How much space is left on my SSD?",
        "Find duplicate files in Downloads",
        "Check my AirPods battery level",
        "Why is my Wi-Fi lagging?",
        "What is keeping my Mac from sleeping?",
        "Where did I save my 2025 W-2?",
    ]
    for prompt in test_prompts:
        res = router.route(prompt)
        print(f"[Tier {res.tier} | {res.intent} | p={res.confidence:.2f} | {res.latency_ms}ms] {prompt}")
