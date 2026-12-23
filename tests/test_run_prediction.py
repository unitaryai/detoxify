import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_load_input_text_reads_utf8_file_in_non_utf8_locale(tmp_path, encoding):
    lines = ["Bu bir örnek cümle", "Это пример предложения"]
    path = tmp_path / "input.txt"
    path.write_text("\n".join(lines), encoding=encoding)
    code = "import sys, run_prediction; print(ascii(run_prediction.load_input_text(sys.argv[1])))"

    out = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"},
        capture_output=True,
        text=True,
    )

    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ascii(lines)
