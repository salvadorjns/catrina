#!/usr/bin/env bash
# Remove CATRINA (the environment, the commands and the menu entries); your results are kept.
#   bash installer/uninstall_linux.sh [--prefix DIR]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/install_catrina.sh" --uninstall "$@"
