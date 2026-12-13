import re
from pathlib import Path

KNOWN_DIRS: dict[str, Path] = {
    "desktop": Path("~/Desktop").expanduser(),
    "downloads": Path("~/Downloads").expanduser(),
    "documents": Path("~/Documents").expanduser(),
    "pictures": Path("~/Pictures").expanduser(),
    "movies": Path("~/Movies").expanduser(),
    "music": Path("~/Music").expanduser(),
    "applications": Path("/Applications"),
    "home": Path.home(),
}


def resolve_target_directories(
    query: str,
    default_dirs: list[Path] | None = None,
) -> list[Path]:
    """
    Extracts one or more target directories from a natural-language query.
    Falls back to `default_dirs` (or `[Path.home()]`) if no folder is mentioned.
    """
    if default_dirs is None:
        default_dirs = [Path.home()]

    if not query.strip():
        return [d for d in default_dirs if d.exists()]

    found: list[Path] = []

    # 1. Explicit POSIX or tilde paths (e.g., ~/Projects/app or /Users/me/Desktop)
    for match in re.findall(r"(~\/[\w\-.\/]+|\/[\w\-.\/]+)", query):
        candidate = Path(match).expanduser()
        if candidate.exists() and candidate.is_dir() and candidate not in found:
            found.append(candidate)

    # 2. Match standard macOS folder names as whole words (supports multi-folder queries)
    tokens = re.findall(r"\b[a-zA-Z0-9_-]+\b", query.lower())
    for token in tokens:
        if token in KNOWN_DIRS:
            candidate = KNOWN_DIRS[token]
            if candidate.exists() and candidate not in found:
                found.append(candidate)

    if found:
        return found

    # 3. Check immediate subdirectories in ~, ~/Desktop, ~/Downloads, ~/Documents
    search_roots = [
        Path.home(),
        Path("~/Desktop").expanduser(),
        Path("~/Downloads").expanduser(),
        Path("~/Documents").expanduser(),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        try:
            for child in root.iterdir():
                if (
                    child.is_dir()
                    and not child.name.startswith(".")
                    and child.name.lower() in tokens
                    and child not in found
                ):
                    found.append(child)
        except PermissionError:
            continue

    return found if found else [d for d in default_dirs if d.exists()]
