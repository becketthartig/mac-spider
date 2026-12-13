import hashlib
import os
from collections import defaultdict
from pathlib import Path
from mac_spider.handlers.base import HandlerResult
from mac_spider.handlers.path_resolver import resolve_target_directories

DEFAULT_DUP_DIRS = [
    Path("~/Downloads").expanduser(),
    Path("~/Desktop").expanduser(),
]
MIN_FILE_BYTES = 100 * 1024  # Ignore tiny files under 100 KB


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PB"


def _hash_file(path: Path, first_chunk_only: bool = False) -> str | None:
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            if first_chunk_only:
                hasher.update(f.read(8192))
            else:
                for chunk in iter(lambda: f.read(65536), b""):
                    hasher.update(chunk)
        return hasher.hexdigest()
    except (PermissionError, FileNotFoundError, OSError):
        return None


def run_duplicate_file_finder(query: str = "") -> HandlerResult:
    targets = resolve_target_directories(query, default_dirs=DEFAULT_DUP_DIRS)

    # Pass 1: Group candidate files by exact byte size
    by_size: dict[int, list[Path]] = defaultdict(list)
    seen_paths: set[Path] = set()

    for root_dir in targets:
        for dirpath, dirnames, filenames in os.walk(root_dir):
            # Prune hidden/system/code folders
            dirnames[:] = [
                d for d in dirnames
                if not d.startswith(".") and d not in {"node_modules", "__pycache__", ".venv", "venv"}
            ]
            for fname in filenames:
                if fname.startswith("."):
                    continue
                fpath = Path(dirpath) / fname
                if fpath in seen_paths or fpath.is_symlink():
                    continue
                seen_paths.add(fpath)
                try:
                    size = fpath.stat().st_size
                    if size >= MIN_FILE_BYTES:
                        by_size[size].append(fpath)
                except (PermissionError, FileNotFoundError, OSError):
                    continue

    # Pass 2: Quick 8 KB prefix hash for size collisions
    by_prefix: dict[tuple[int, str], list[Path]] = defaultdict(list)
    for size, paths in by_size.items():
        if len(paths) < 2:
            continue
        for p in paths:
            prefix_hash = _hash_file(p, first_chunk_only=True)
            if prefix_hash:
                by_prefix[(size, prefix_hash)].append(p)

    # Pass 3: Full SHA-256 verification
    duplicate_groups = []
    for (size, _), paths in by_prefix.items():
        if len(paths) < 2:
            continue
        by_full_hash: dict[str, list[Path]] = defaultdict(list)
        for p in paths:
            full_hash = _hash_file(p, first_chunk_only=False)
            if full_hash:
                by_full_hash[full_hash].append(p)

        for full_hash, dup_paths in by_full_hash.items():
            if len(dup_paths) < 2:
                continue
            # Sort oldest first so the original is kept and newer copies are suggested for removal
            dup_paths.sort(key=lambda p: p.stat().st_mtime)
            reclaimable = size * (len(dup_paths) - 1)
            duplicate_groups.append({
                "sha256": full_hash[:12],
                "file_size_bytes": size,
                "file_size": _format_bytes(size),
                "reclaimable_bytes": reclaimable,
                "reclaimable": _format_bytes(reclaimable),
                "keep": str(dup_paths[0]),
                "suggested_delete": [str(p) for p in dup_paths[1:]],
            })

    duplicate_groups.sort(key=lambda g: g["reclaimable_bytes"], reverse=True)
    total_reclaimable = sum(g["reclaimable_bytes"] for g in duplicate_groups)
    scanned_label = ", ".join(str(t) for t in targets)

    lines = [
        f"Scanned: {scanned_label}",
        f"Duplicate Sets Found: {len(duplicate_groups)} | Potential Space Saved: {_format_bytes(total_reclaimable)}",
    ]

    if duplicate_groups:
        lines.append("\nTop Cleanup Candidates (read-only suggestions):")
        for grp in duplicate_groups[:5]:
            lines.append(f"  - Keep:   {grp['keep']} ({grp['file_size']})")
            for dup in grp["suggested_delete"]:
                lines.append(f"    Delete: {dup}")
    else:
        lines.append("\nNo duplicate files (>= 100 KB) found.")

    return HandlerResult(
        intent="duplicate_file_finder",
        status="ok",
        summary="\n".join(lines),
        data={
            "scanned_paths": [str(t) for t in targets],
            "duplicate_group_count": len(duplicate_groups),
            "total_reclaimable_bytes": total_reclaimable,
            "groups": duplicate_groups[:15],
        },
    )
