import os
import shutil
from pathlib import Path
from mac_spider.handlers.base import HandlerResult
from mac_spider.handlers.path_resolver import resolve_target_directories


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PB"


def _scan_directory(target: Path, top_n: int = 5) -> tuple[int, list[dict], list[dict]]:
    """
    Walks `target` using os.scandir to compute total size,
    top immediate subdirectories, and largest individual files.
    """
    total_bytes = 0
    subdir_sizes: dict[Path, int] = {}
    largest_files: list[tuple[int, Path]] = []

    # Skip macOS protected/system noise when scanning from ~
    skip_names = {"Library", ".Trash"} if target == Path.home() else set()

    def _walk_size(path: Path) -> int:
        nonlocal total_bytes
        dir_total = 0
        try:
            with os.scandir(path) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if path == target and entry.name in skip_names:
                                continue
                            sub_size = _walk_size(Path(entry.path))
                            dir_total += sub_size
                            if path == target:
                                subdir_sizes[Path(entry.path)] = sub_size
                        elif entry.is_file(follow_symlinks=False):
                            fsize = entry.stat(follow_symlinks=False).st_size
                            dir_total += fsize
                            largest_files.append((fsize, Path(entry.path)))
                    except (PermissionError, FileNotFoundError, OSError):
                        continue
        except (PermissionError, FileNotFoundError, OSError):
            pass
        return dir_total

    total_bytes = _walk_size(target)

    top_dirs = [
        {"path": str(p), "name": p.name, "bytes": sz, "size": _format_bytes(sz)}
        for p, sz in sorted(subdir_sizes.items(), key=lambda x: x[1], reverse=True)[:top_n]
    ]

    largest_files.sort(key=lambda x: x[0], reverse=True)
    top_files = [
        {"path": str(p), "name": p.name, "bytes": sz, "size": _format_bytes(sz)}
        for sz, p in largest_files[:top_n]
    ]

    return total_bytes, top_dirs, top_files


def run_directory_and_disk_usage(query: str = "") -> HandlerResult:
    targets = resolve_target_directories(query, default_dirs=[Path.home()])
    target = targets[0]

    disk = shutil.disk_usage("/")
    free_pct = round((disk.free / disk.total) * 100, 1)
    total_bytes, top_dirs, top_files = _scan_directory(target, top_n=5)

    lines = [
        f"Macintosh HD: {_format_bytes(disk.free)} free of {_format_bytes(disk.total)} ({free_pct}% available)",
        f"Scanned Folder: {target} ({_format_bytes(total_bytes)})",
        "",
        "Largest Subdirectories:",
    ]
    if top_dirs:
        for d in top_dirs:
            lines.append(f"  - {d['name']}/: {d['size']}")
    else:
        lines.append("  - (No subdirectories)")

    lines.append("\nLargest Individual Files:")
    if top_files:
        for f in top_files:
            lines.append(f"  - {f['name']} ({f['size']}) -> {f['path']}")
    else:
        lines.append("  - (No files found)")

    return HandlerResult(
        intent="directory_and_disk_usage",
        status="warning" if free_pct < 15.0 else "ok",
        summary="\n".join(lines),
        data={
            "disk": {
                "total_bytes": disk.total,
                "used_bytes": disk.used,
                "free_bytes": disk.free,
                "free_pct": free_pct,
            },
            "scanned_path": str(target),
            "scanned_bytes": total_bytes,
            "top_directories": top_dirs,
            "top_files": top_files,
        },
    )
