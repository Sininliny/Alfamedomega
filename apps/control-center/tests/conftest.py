import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    from alfacc.context import Context
    c = Context(tmp_path / "home")
    c.settings.training_python = sys.executable
    return c
