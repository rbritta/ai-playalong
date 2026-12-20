"""Print the CHANGELOG.md section of a version, for the release notes.

The tag must match the package's __version__, and the section must be dated, not "unreleased"."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(tag: str) -> int:
    version = tag.removeprefix("v")
    init = (ROOT / "src" / "ai_playalong" / "__init__.py").read_text(encoding="utf-8")
    declared = re.search(r'^__version__ = "([^"]+)"', init, re.M).group(1)
    if version != declared:
        print(f"the tag {tag} is not the package's version ({declared})", file=sys.stderr)
        return 1
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(version)}\b(.*?)$(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m or not m.group(2).strip():
        print(f"CHANGELOG.md has no section for {version}", file=sys.stderr)
        return 1
    if "unreleased" in m.group(1).lower():
        print(f"CHANGELOG.md still calls {version} unreleased: date it first", file=sys.stderr)
        return 1
    print(m.group(2).strip())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
