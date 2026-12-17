#!/usr/bin/env bash
# CATRINA installer for Linux and macOS, from this unpacked folder.
#
#   bash installer/install_linux.sh [--prefix DIR] [--no-desktop] [--no-optional] [--offline WHEELHOUSE] [--yes]
#
# This is the same installer as the single file CATRINA_v1.0_install.sh (installer/install_catrina.sh),
# used on the files of this folder: it does not use the Python of the system, conda or sudo; it gets 'uv'
# and with it a private Python 3.12 and every library. Run it again to update; remove with --uninstall.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --python) echo "Note: --python is no longer needed (CATRINA installs its own Python 3.12); ignored."; shift 2 ;;
        --no-system) shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
exec bash "$HERE/install_catrina.sh" --from-tree "$HERE/.." "${ARGS[@]}"
