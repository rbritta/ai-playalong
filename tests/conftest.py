from pathlib import Path

import pytest

from ai_playalong.synth import write_demo


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """The synthesized demo song: stems, the mix, the chart, and what the song really plays."""
    return write_demo(tmp_path_factory.mktemp("demo"))


@pytest.fixture(scope="session")
def aligned(demo):
    """The demo's stems aligned with its chart (once: each alignment takes seconds)."""
    from ai_playalong import align

    return align(demo["stems"], Path(demo["chart"]).read_text(encoding="utf-8"))
