#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_NAME="bodycam_violation_demo_portable_$(date +%Y%m%d)"
TARGET_DIR="$(dirname "$SCRIPT_DIR")"
ARCHIVE_PATH="$TARGET_DIR/${PACKAGE_NAME}.tar.gz"

TMP_PARENT="$(mktemp -d)"
TMP_DIR="$TMP_PARENT/$PACKAGE_NAME"

mkdir -p "$TMP_DIR"

rsync -a \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'outputs' \
  "$SCRIPT_DIR/" "$TMP_DIR/"

mkdir -p "$TMP_DIR/outputs"

tar -czf "$ARCHIVE_PATH" -C "$TMP_PARENT" "$PACKAGE_NAME"
rm -rf "$TMP_PARENT"

echo "$ARCHIVE_PATH"
