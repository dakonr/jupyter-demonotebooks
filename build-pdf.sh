#!/bin/bash
# Compile a Markdown file to a DIN A4 PDF using pandoc + xelatex.
# The PDF is written next to the input file, with the same base name.

set -e

usage() {
  echo "Usage: $0 <path/to/file.md>"
  echo
  echo "Compiles the given Markdown file to a DIN A4 PDF using pandoc + xelatex."
  echo "The output PDF is written in the same directory as the input file,"
  echo "with the same base name (e.g. notes.md -> notes.pdf)."
  echo
  echo "Example:"
  echo "  $0 project_2/Reflection.md"
}

if [ -z "$1" ] || [ "$1" == "-h" ] || [ "$1" == "--help" ]; then
  usage
  exit 1
fi

INPUT="$1"

if [ ! -f "$INPUT" ]; then
  echo "Error: file not found: $INPUT" >&2
  echo
  usage
  exit 1
fi

DIR=$(dirname "$INPUT")
BASENAME=$(basename "$INPUT")
OUTPUT="$DIR/${BASENAME%.*}.pdf"

pandoc "$INPUT" \
  -o "$OUTPUT" \
  --pdf-engine=xelatex \
  -V geometry:a4paper \
  -V geometry:margin=2.5cm \
  -V fontsize=12pt \
  -V lang=en-EN \
  --syntax-highlighting=tango \
  -V colorlinks=true \
  -V linkcolor=blue \
  -V urlcolor=blue

echo "✓ Generated $OUTPUT"
