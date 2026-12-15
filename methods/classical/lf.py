"""Run a project module with LF text output, needed on Windows.

shared/ writes slices without newline="\\n", so Windows produces CRLF and every
fingerprint in configs/frozen.json fails. This launcher only changes the default
newline of text files opened for writing. It does not touch shared/.

    python -m methods.classical.lf shared prepare may
"""
import pathlib
import runpy
import sys

_open = pathlib.Path.open


def _open_lf(self, mode="r", buffering=-1, encoding=None, errors=None, newline=None):
    if newline is None and "b" not in mode and "r" not in mode:
        newline = "\n"
    return _open(self, mode, buffering, encoding, errors, newline)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m methods.classical.lf MODULE [ARGS...]")
    if sys.version_info < (3, 12):
        # Older float sum() breaks CBF ties differently from the frozen slices.
        raise SystemExit("Python 3.12+ is required to match configs/frozen.json")
    pathlib.Path.open = _open_lf
    sys.stdout.reconfigure(newline="\n")
    sys.argv = sys.argv[1:]
    runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)
