from __future__ import annotations

import json
import os
from pathlib import Path

# Keep headless Qt tests deterministic on CI/Linux/macOS without a window server.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from pcbrebuild.models import Measurement
from pcbrebuild.pipeline import load_image_rgb
from pcbrebuild.synth import CASES, make_case


@pytest.fixture(scope="session")
def standard_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("pcbrebuild_synth") / "standard_100x65"
    make_case(CASES["standard_100x65"], out, write_annotated=False)
    return out


@pytest.fixture(scope="session")
def standard_truth(standard_dir: Path) -> dict:
    return json.loads((standard_dir / "truth.json").read_text())


@pytest.fixture(scope="session")
def standard_image(standard_dir: Path) -> np.ndarray:
    return load_image_rgb(standard_dir / "photo.jpg")


@pytest.fixture(scope="session")
def standard_measurements(standard_truth: dict) -> list[Measurement]:
    return [
        Measurement(m["label"], tuple(m["p1"]), tuple(m["p2"]), float(m["length_mm"]))
        for m in standard_truth["measurements"]
    ]


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    from pcbrebuild.qtapp.theme import apply_dark_theme

    app = QApplication.instance() or QApplication(["pytest"])
    apply_dark_theme(app)
    return app
