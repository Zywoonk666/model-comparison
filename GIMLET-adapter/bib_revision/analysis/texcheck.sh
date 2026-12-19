#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../paper"
if command -v xelatex >/dev/null; then
    xelatex -halt-on-error -interaction=nonstopmode main.tex > build-first.log
    bibtex main > build-bib.log
    xelatex -halt-on-error -interaction=nonstopmode main.tex > build-second.log
    xelatex -halt-on-error -interaction=nonstopmode main.tex > build-final.log
    if grep -E 'Citation .* undefined|Reference .* undefined|There were undefined|LaTeX Error' main.log; then
        exit 1
    fi
else
    "${TECTONIC:-tectonic}" --keep-logs main.tex > build-final.log 2>&1
fi
pdfinfo main.pdf | grep -E 'Pages:|Page size:|File size:'
pdftotext -layout main.pdf rendered.txt
