#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec bash run_ovrtx.sh --solver vbd --contact hydro --transmission bowden \
  --bowden-compensation on --contact-response backed --output outputs/hydro_bowden "$@"
