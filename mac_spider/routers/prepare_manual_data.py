import json
from collections import Counter
from pathlib import Path
from sklearn.model_selection import train_test_split
from mac_spider.handlers.registry import INTENT_LABELS


def prepare_splits(
    tsv_path: Path = Path("data/raw_queries.tsv"),
    output_dir: Path = Path("data"),
    seed: int = 42,
) -> None:
    label_to_id = {label: idx for idx, label in enumerate(INTENT_LABELS)}
    seen_lower: set[str] = set()
    rows: list[dict] = []

    with open(tsv_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                raise ValueError(f"Line {line_num} missing query text: {raw_line!r}")

            intent, query = parts[0].strip(), parts[1].strip()
            if intent not in label_to_id:
                raise ValueError(f"Line {line_num} has unknown intent '{intent}'. Valid: {INTENT_LABELS}")

            norm = query.lower()
            if norm in seen_lower or not query:
                continue
            seen_lower.add(norm)

            rows.append({
                "text": query,
                "label": label_to_id[intent],
                "intent": intent,
            })

    counts = Counter(r["intent"] for r in rows)
    print("Loaded unique examples per class:")
    for label in INTENT_LABELS:
        print(f"  {label:<30} {counts[label]}")

    labels = [r["label"] for r in rows]
    train_rows, temp_rows = train_test_split(rows, test_size=0.2, stratify=labels, random_state=seed)
    val_rows, test_rows = train_test_split(
        temp_rows,
        test_size=0.5,
        stratify=[r["label"] for r in temp_rows],
        random_state=seed,
    )

    for split_name, split_data in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        out_file = output_dir / f"{split_name}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for item in split_data:
                f.write(json.dumps(item) + "\n")

    print(f"\nSaved splits -> Train: {len(train_rows)} | Val: {len(val_rows)} | Test: {len(test_rows)}")


if __name__ == "__main__":
    prepare_splits()
