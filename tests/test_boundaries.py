"""Only ui/ may import PySide6, so the core can run without a display."""
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "photocull"


def test_only_ui_imports_pyside():
    offenders = [
        str(path.relative_to(SRC))
        for path in SRC.rglob("*.py")
        if "PySide6" in path.read_text(encoding="utf-8")
        and path.relative_to(SRC).parts[0] not in ("ui", "__main__.py")
    ]
    assert offenders == []
