from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = [
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
    "src/pfa/__init__.py",
    "scripts/run_all.py",
    "tests/test_smoke.py",
]
FORBIDDEN_PARTS = {
    ".deps",
    ".venv",
    "__pycache__",
}
FORBIDDEN_NAMES = {
    "Cut.csv",
    ".DS_Store",
}
FORBIDDEN_PREFIXES = {
    "artifacts/processed/",
    "artifacts/models/",
}
TEXT_SUFFIXES = {".md", ".py", ".toml", ".txt", ".yml", ".yaml", ".json"}
SENSITIVE_PATTERNS = [
    re.compile(r"C:\\\\Users\\\\[^\\]+\\\\", re.IGNORECASE),
    re.compile(r"/Users/[^/]+/"),
    re.compile(r"(?i)(api[_-]?key|secret[_-]?key|password)\\s*[:=]\\s*[^\\s#]+"),
    re.compile(r"(?i)bearer\\s+[A-Za-z0-9._-]{20,}"),
]


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)


def main() -> int:
    errors: list[str] = []

    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            errors.append(f"Missing required file: {relative}")

    for path in ROOT.rglob("*"):
        if path.resolve() == Path(__file__).resolve():
            continue
        relative = path.relative_to(ROOT).as_posix()
        parts = set(path.parts)
        if parts.intersection(FORBIDDEN_PARTS):
            errors.append(f"Forbidden directory content: {relative}")
        if path.name in FORBIDDEN_NAMES:
            errors.append(f"Forbidden file: {relative}")
        if any(relative.startswith(prefix) for prefix in FORBIDDEN_PREFIXES):
            errors.append(f"Record-level or model output: {relative}")
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"Text file is not UTF-8: {relative}")
                continue
            for pattern in SENSITIVE_PATTERNS:
                if pattern.search(text):
                    errors.append(f"Potential private path or credential in {relative}")

    if errors:
        for error in sorted(set(errors)):
            fail(error)
        return 1

    print("Repository checks passed.")
    print(f"Root: {ROOT}")
    print(f"Tracked source/result files: {sum(1 for path in ROOT.rglob('*') if path.is_file())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())