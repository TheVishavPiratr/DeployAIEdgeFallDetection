#!/usr/bin/env bash
# Starts Home Monitor full screen on the Jetson. Used by the autostart entry (see JETSON.md).
cd "$(dirname "$0")/../.." || exit 1
# Max performance clocks need sudo; ignore if not allowed (see JETSON.md step 1)
sudo -n jetson_clocks 2>/dev/null || true
exec ./.venv/bin/python monitor_app.py --fullscreen "$@"
