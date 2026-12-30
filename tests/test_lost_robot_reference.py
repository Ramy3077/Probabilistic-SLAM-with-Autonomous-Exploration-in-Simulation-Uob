"""The game in demo/lost-robot ports the filter to JavaScript and is tested
against numbers recorded from this Python code. If the two drift apart, this
fails: re-run make_reference.py and bring the port up to date."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "demo" / "lost-robot" / "tools" / "make_reference.py"


def test_recorded_reference_matches_the_python_code():
    done = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
