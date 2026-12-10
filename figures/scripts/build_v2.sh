#!/usr/bin/env bash
# Build V2 DOCX -> render PDF (two passes with TOC page-number convergence) -> acceptance gate.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv-build/bin/python
RENDER=/home/k/.codex/plugins/cache/openai-primary-runtime/documents/26.1123.11515/skills/documents/render_docx.py

echo "=== 1/6 build docx ==="
$PY scripts/build_docx.py

echo "=== 2/6 render pass 1 ==="
$PY "$RENDER" PatchCore_Thesis_V2.docx --output_dir qa/render-pass1 --emit_pdf --dpi 150

echo "=== 3/6 update TOC caches ==="
$PY scripts/update_toc.py qa/render-pass1/PatchCore_Thesis_V2.pdf

echo "=== 4/6 render pass 2 ==="
$PY "$RENDER" PatchCore_Thesis_V2.docx --output_dir qa/render-pass2 --emit_pdf --dpi 150

echo "=== 5/6 verify TOC convergence (expect changed=0) ==="
$PY scripts/update_toc.py qa/render-pass2/PatchCore_Thesis_V2.pdf

cp qa/render-pass2/PatchCore_Thesis_V2.pdf PatchCore_Thesis_V2.pdf
echo "=== 6/6 acceptance gate ==="
$PY scripts/acceptance_gate.py PatchCore_Thesis_V2.pdf
