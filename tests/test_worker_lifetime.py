"""The standalone launcher owns only its own descendant processes."""

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from sim2hand.adapters.isaac import worker


def test_app_close_does_not_hide_the_original_error():
    from sim2hand.runtime import _host_exception

    log = (
        "[Error] [py stderr]: Traceback (most recent call last):\n"
        '[Error] [py stderr]:   File "experiment.py", line 42\n'
        "[Error] [py stderr]: ValueError: Unknown control frequency\n"
        "[23s] Simulation App Shutting Down"
    )
    assert _host_exception(log) == "ValueError: Unknown control frequency"
    assert _host_exception("[Warning] Try another camera") is None


@pytest.mark.skipif(os.name != "nt", reason="Windows file locking and Job Objects")
def test_kit_exit_releases_child_directory(tmp_path):
    folder = tmp_path / "render worker"
    folder.mkdir()
    code = """
from runpy import run_path
import os, subprocess, sys
run_path(sys.argv[1])["contain_helpers"]()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(12)"],
                         cwd=sys.argv[2], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
os._exit(0)
"""
    env = os.environ.copy()
    env.pop("S2H_KEEP_CHILDREN", None)
    result = subprocess.run(
        [sys.executable, "-c", code, str(Path(worker.__file__).resolve()), str(folder)],
        check=True,
        capture_output=True,
        timeout=15,
        env=env,
    )
    assert b"cleanup unavailable" not in result.stderr
    for _ in range(50):
        try:
            folder.rmdir()
            return
        except PermissionError:
            time.sleep(0.05)
    pytest.fail("A worker child still holds its output directory")
