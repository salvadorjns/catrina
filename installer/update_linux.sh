#!/usr/bin/env bash
# Update CATRINA with the files of this folder (same as running the installer again).
#   bash installer/update_linux.sh [--prefix DIR]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/install_linux.sh" "$@"
