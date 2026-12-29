#!/bin/bash
# The app "Argue with it", in your browser. Ctrl+C in this window stops it.
. "$(dirname "$0")/env.sh"
cd "$HERE" || exit 1
ready
exec "$PY" -m implied.method serve "$@"
