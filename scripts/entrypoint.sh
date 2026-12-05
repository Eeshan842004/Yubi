#!/bin/sh
set -e
case "${1:-all}" in
  all)   python -m pytest -q -p no:cacheprovider tests && python -m pramaan run --out /app/out ;;
  run)   shift; python -m pramaan run --out /app/out "$@" ;;
  test)  python -m pytest -q -p no:cacheprovider tests ;;
  bench) python -m pramaan bench --n 200000 ;;
  *)     python -m pramaan "$@" ;;
esac
