#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
case "${DEVICE:-cuda}" in
    cuda) wheel=cu121 ;;
    cpu) wheel=cpu ;;
    *) echo "Use DEVICE=cuda or DEVICE=cpu" >&2; exit 2 ;;
esac
py=.venv/bin/python
supported() {
    "$1" -c 'import sys; sys.exit(not ((3, 9) <= sys.version_info[:2] <= (3, 11)))'
}
if [[ -x "$py" ]]; then
    if ! supported "$py"; then
        "$py" -V >&2
        echo "The existing .venv is incompatible. Use a fresh project folder with Python 3.9-3.11." >&2
        exit 2
    fi
else
    candidates=(python3.11 python3.10 python3.9 python3 python)
    if [[ -n "${PYTHON:-}" ]]; then candidates=("$PYTHON"); fi
    for candidate in "${candidates[@]}"; do
        if command -v "$candidate" >/dev/null && supported "$candidate"; then
            "$candidate" -m venv .venv
            break
        fi
    done
    if [[ ! -x "$py" ]]; then
        echo "No usable Python 3.9-3.11. Try conda create -n triurc python=3.11 -y, then conda activate triurc and PYTHON=python bash setup.sh" >&2
        exit 2
    fi
fi
"$py" -c 'import sys; print(sys.executable, sys.version)'
"$py" -m pip install "torch==2.5.1+$wheel" --index-url "https://download.pytorch.org/whl/$wheel"
"$py" -m pip install -r requirements.txt
"$py" -m pip check
"$py" -B run.py test
