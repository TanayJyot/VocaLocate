"""Run the browser-free library selection regression in the pytest suite."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_ui_searches_selected_library_when_ready():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the frontend regression")
    subprocess.run([node, str(Path(__file__).with_suffix(".js"))], check=True, timeout=20)
