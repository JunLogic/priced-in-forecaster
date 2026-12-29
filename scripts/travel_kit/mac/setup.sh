#!/bin/bash
# Run once: makes a private Python folder (.venv) beside this file and puts four packages (numpy, scipy, scikit-learn, pydantic) into it. Nothing outside this folder changes.
. "$(dirname "$0")/env.sh"
cd "$HERE" || exit 1
unset PYTHONPATH
FOUND=""
for c in python3.13 python3.12 python3.14 python3.11 python3.10 python3 python; do
  if "$c" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 14)))' >/dev/null 2>&1; then FOUND="$c"; break; fi
done
if [ -z "$FOUND" ]; then
  echo "NOT READY: no Python 3.10 to 3.14 on this computer. Install it from https://www.python.org/downloads/ and run this again."; exit 1
fi
echo "Python: $("$FOUND" --version 2>&1)"
"$FOUND" -m venv .venv || { echo "NOT READY: the private Python folder could not be made."; exit 1; }
. ./env.sh
PACKAGES="numpy scipy scikit-learn pydantic"
echo "Installing $PACKAGES, first from this kit ..."
if ! "$PY" -m pip install --quiet --disable-pip-version-check --no-index --find-links wheels $PACKAGES 2>/dev/null; then
  echo "The kit's own copies do not fit this computer. Trying the internet ..."
  "$PY" -m pip install --quiet --disable-pip-version-check $PACKAGES || { echo "NOT READY: the packages could not be installed. Connect to the internet and run this again."; exit 1; }
fi
"$PY" -c "import implied.method.webapp, implied.method.harness.run4" || { echo "NOT READY: the program does not load. The lines above say why."; exit 1; }
echo "READY. Start the app with:  bash $HERE/app.sh"
