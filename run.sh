#!/usr/bin/env bash
# Build script. Usage:
#   ./run.sh similarity <root>   class-similarity analysis (README section 2); <root> is the
#                                replication's output folder, e.g. /content/drive/MyDrive/dsc180_narfm
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-}" in
  similarity)
    if [ -z "${2:-}" ]; then
      echo "usage: ./run.sh similarity <root>" >&2
      exit 1
    fi
    python narfm/similarity_analysis.py --root "$2" --inception --real-control
    ;;
  *)
    echo "usage: ./run.sh similarity <root>" >&2
    exit 1
    ;;
esac
