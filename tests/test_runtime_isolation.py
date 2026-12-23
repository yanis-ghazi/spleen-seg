import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_serving_stack_does_not_import_torch():
    code = (
        "import sys; sys.path.insert(0, %r);"
        "import spleenseg.api, spleenseg.inference, spleenseg.metrics, spleenseg.cache;"
        "assert 'torch' not in sys.modules and 'monai' not in sys.modules"
    ) % SRC
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
