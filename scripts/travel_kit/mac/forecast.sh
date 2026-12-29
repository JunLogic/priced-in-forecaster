#!/bin/bash
# One forecast with the small AI model on this computer:  bash forecast.sh "Will ... by ...?"
. "$(dirname "$0")/env.sh"
cd "$HERE" || exit 1
ready
if [ -z "$1" ]; then echo 'Write your question in quotation marks, for example:  bash forecast.sh "Will the Reserve Bank of Australia cut its cash rate by 31 March 2027?"'; exit 1; fi
TAGS="$(curl -s -m 5 "$OLLAMA_AT/api/tags")" || { echo "ollama does not answer. Open the Ollama app, wait ten seconds and try again."; exit 1; }
case "$TAGS" in *"\"${MODEL#ollama:}\""*) ;; *) echo "ollama has no model ${MODEL#ollama:}. See the step 'Give ollama the model' in READ_ME_FIRST."; exit 1;; esac
OUT="data/webapp/$(date +%Y%m%dT%H%M%S)"
echo "Working. Prices are from the stored snapshot, and there is no news. This can take many minutes; the fan-less Air gets warm."
STAY=""; command -v caffeinate >/dev/null 2>&1 && STAY="caffeinate -i"
$STAY "$PY" -m implied.method forecast --model "$MODEL" --out "$OUT" -- "$1"
if [ -f "$OUT/report.html" ]; then
  echo "DONE. The report: $HERE/$OUT/report.html"
  command -v open >/dev/null 2>&1 && open "$OUT/report.html"
else
  echo "NO REPORT. The lines above say why. Trying once more often helps: a small model sometimes gives an answer that fails our checks."; exit 1
fi
exit 0
