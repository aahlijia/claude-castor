"""Which backend castor's model tools use: NVIDIA NIM or Claude Haiku.

The choice is one word in a file, read on every call, so a flip reaches
every running castor server at once. Standard library only, because the
/castor:backend command runs this file directly: `python3 switch.py haiku`.
"""

import os
import sys
from pathlib import Path


BACKENDS = ("nim", "haiku")


def switch_path() -> Path:
    """The switch file, in castor's cache folder (see common._cache_dir)."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"

    return root / "claude-castor" / "backend"


def haiku_on() -> bool:
    """True only when the file says haiku: anything else is free NIM."""
    try:
        return switch_path().read_text().strip() == "haiku"
    except (OSError, UnicodeDecodeError):
        return False


def main(args: list[str]) -> str:
    """Set the backend named in `args`, if any, and say which is active."""
    if args and args[0] not in BACKENDS:
        return f"Unknown backend {args[0]!r}: use haiku or nim."

    if args:
        path = switch_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args[0] + "\n")

    if haiku_on():
        return (
            "Castor backend: haiku. nim_* tools run on Claude Haiku 5.5 "
            "(billed to CASTOR_CLAUDE_API_KEY); gemini_* model calls are "
            "refused."
        )
    return "Castor backend: nim. nim_* and gemini_* tools run as normal."


if __name__ == "__main__":
    print(main(sys.argv[1:]))
