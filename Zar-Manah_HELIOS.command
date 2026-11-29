#!/bin/bash
# Zar-Manah HELIOS v4 — double-click launcher (macOS).
#
# Opens the self-contained cockpit. The v4 bundle (models, forest and the
# 3DCORE/hysteresis engines) is embedded in the HTML, so there is no bridge,
# no server and no Python dependency: the page fetches live NOAA SWPC
# telemetry directly from the browser.

set -u
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
HTML="$DIR/Zar-Manah_HELIOS.html"

if [ ! -f "$HTML" ]; then
  echo "Zar-Manah_HELIOS.html not found next to this launcher." >&2
  exit 1
fi

open "$HTML"
