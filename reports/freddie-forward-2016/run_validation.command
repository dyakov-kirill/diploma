#!/bin/zsh
set -euo pipefail
HERE="${0:A:h}"
cd "$HERE/../.."
archive="${1:-}"
if [[ -z "$archive" ]]; then
  for candidate in "$PWD/sample_2016.zip" "$HOME/Downloads/sample_2016.zip"; do
    if [[ -s "$candidate" ]]; then archive="$candidate"; break; fi
  done
fi
if [[ -z "$archive" || ! -s "$archive" ]]; then
  print -u2 "Нужен официальный sample_2016.zip в папке диплома или в Загрузках."
  exit 2
fi
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv312/bin/python -Bu "$HERE/forward.py" evaluate --archive "$archive"
.venv312/bin/python -Bu "$HERE/presentation.py" render
print "Готово: $HERE/test_results/VALIDATION.md и validation.png"
