#!/bin/bash
# CATRINA-cluster @VERSION@ (build @BUILD@)
#
# Builds the folder catrina-cluster/: CATRINA with its own Python, libraries and binaries for Linux clusters
# (x86-64, glibc >= 2.17). Everything is downloaded now, as native binaries; nothing else is ever installed on
# the cluster and no root, 'module load' or system Python is needed.
#
#   bash CATRINA_v@VERSION@_cluster.sh                     # builds $HOME/catrina-cluster (about 3 GB, 2-15 min)
#   (or, inside the unpacked CATRINA_v@VERSION@.zip:   bash installer/install_cluster.sh)
#   bash CATRINA_v@VERSION@_cluster.sh --dir /tmpu/<group>/<user>/catrina-cluster    # where (Miztli: /tmpu; compute nodes do not see /baul1)
#   Run inside an existing catrina-cluster folder (or with --dir pointing at it) it UPDATES it: only CATRINA is
#   replaced, its Python and libraries stay (seconds, no extra disk). --force rebuilds everything.
#   Default folder: the catrina-cluster it is run in, else $CATRINA_HOME, else $HOME/catrina-cluster.
#   bash CATRINA_v@VERSION@_cluster.sh --pack              # self-contained + catrina-cluster.tar.gz to upload
#   bash CATRINA_v@VERSION@_cluster.sh --standalone        # never use the cluster's modules
#
# On a cluster with 'module' (Nibi, Miztli, ...) it first uses what the cluster already has: a Python >= 3.10
# module (and scipy-stack / rdkit where they exist) and installs only the missing libraries on top of it (about
# 1-2.5 GB). Without a suitable module it builds the self-contained folder (own Python, about 3 GB).
#
# Run it on the cluster's login node if it has internet (Nibi does), or on any x86-64 Linux computer and copy
# the folder:   scp catrina-cluster.tar.gz user@cluster:   then on the cluster:   tar xzf catrina-cluster.tar.gz
set -u
die() { echo; echo "CATRINA-cluster: $*" >&2; exit 1; }
DEST=""; PACK=""; WHEELS=""; FORCE=""; MODE="auto"; UPDATE=""
UV_VERSION="@UV_VERSION@"; PYVER="3.12"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
VERSION="@VERSION@"; BUILD="@BUILD@"
case "$UV_VERSION" in @*) UV_VERSION="0.13.13" ;; esac
while [ $# -gt 0 ]; do
    case "$1" in
        --dir) DEST="$2"; shift 2 ;;
        --dir=*) DEST="${1#--dir=}"; shift ;;
        --pack) PACK="--pack"; shift ;;
        --wheels) WHEELS="$2"; shift 2 ;;
        --force) FORCE="--force"; shift ;;
        --mode) MODE="$2"; shift 2 ;;
        --standalone) MODE="standalone"; shift ;;
        -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)"; exit 2 ;;
    esac
done

case "$(uname -s)-$(uname -m)" in
    Linux-x86_64|Linux-amd64) ;;
    *) die "build the cluster folder on x86-64 Linux (the cluster's login node, or a Linux PC); this is $(uname -s) $(uname -m)" ;;
esac
if [ -z "$DEST" ]; then
    # where: the CATRINA-cluster folder this is run in (or that holds this file), the one of CATRINA_HOME, an
    # existing one in $HOME, else a new one in $HOME
    for c in "$PWD" "$(dirname "$SELF")" "${CATRINA_HOME:-}" "$HOME/catrina-cluster"; do
        if [ -n "$c" ] && [ -f "$c/catrina-env.sh" ]; then DEST="$(cd "$c" && pwd)"; break; fi
    done
    DEST="${DEST:-$HOME/catrina-cluster}"
fi
case "$DEST" in /*) ;; *) DEST="$PWD/$DEST" ;; esac
if [ -e "$DEST" ] && [ -z "$FORCE" ]; then
    if [ -f "$DEST/catrina-env.sh" ] && [ -z "$PACK" ]; then
        UPDATE="--update"        # an existing CATRINA-cluster: new CATRINA, same Python and libraries
    else
        die "$DEST exists and is not a CATRINA-cluster folder; use --dir for another folder (or --force to replace it)"
    fi
fi
# run from an unpacked source folder (CATRINA_v1.0.zip -> installer/install_cluster.sh): use that folder
TREE=""
LINE=$(awk '/^__CATRINA_PAYLOAD_BELOW__$/{print NR + 1; exit 0}' "$SELF")
if [ -z "$LINE" ] || [ -z "$(tail -n +"$LINE" "$SELF" | head -c 2)" ]; then
    TREE="$(cd "$(dirname "$SELF")/.." && pwd)"
    [ -f "$TREE/pyproject.toml" ] && [ -f "$TREE/tools/build_cluster.py" ] \
        || die "this file has no CATRINA inside: use CATRINA_v1.0_cluster.sh, or run it from the unpacked CATRINA_v1.0.zip"
    case "$VERSION" in @*) VERSION=$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$TREE/pyproject.toml" | head -1) ;; esac
    case "$BUILD" in @*) BUILD=$(sed -n 's/^_COMMIT *= *"\([^"$]*\)".*/\1/p' "$TREE/src/catrina/_build.py" | head -1)
                         BUILD=${BUILD:-source} ;; esac
fi
echo "CATRINA-cluster $VERSION (build $BUILD) -> $DEST${UPDATE:+  (update: only CATRINA is replaced)}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/catrina_cluster.XXXXXX")" || die "no temporary folder"
trap 'rm -rf "$WORK"' EXIT

download() {   # url dest
    if command -v curl >/dev/null 2>&1; then curl -fsSL --retry 3 -o "$2" "$1" && return 0; fi
    if command -v wget >/dev/null 2>&1; then wget -q -O "$2" "$1" && return 0; fi
    for py in python3 python; do
        if command -v $py >/dev/null 2>&1; then
            $py -c "import sys,urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" "$1" "$2" && return 0
        fi
    done
    return 1
}

echo "[1/4] CATRINA source"
mkdir -p "$WORK/src"
if [ -n "$TREE" ]; then
    (cd "$TREE" && tar --exclude=.git --exclude='*.pyc' --exclude=__pycache__ --exclude=./docs --exclude=./tests \
        --exclude=./validation/bundles --exclude=./examples -cf - .) | tar -xmf - -C "$WORK/src" \
        || die "could not copy $TREE"
    echo "from $TREE"
else
    tail -n +"$LINE" "$SELF" | tar -xzm -C "$WORK/src" || die "this installer file is damaged or incomplete; download it again"
fi

echo "[2/4] uv $UV_VERSION (downloads Python)"
download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz" "$WORK/uv.tgz" \
    || die "could not reach github.com (internet? behind a proxy set https_proxy=http://host:port)"
mkdir -p "$WORK/uv" && tar -xzf "$WORK/uv.tgz" -C "$WORK/uv" --strip-components=1 || die "could not unpack uv"
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-1}" UV_CACHE_DIR="$WORK/cache"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX PIP_CONFIG_FILE PIP_FIND_LINKS PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_NO_INDEX 2>/dev/null || true
export PIP_CONFIG_FILE=/dev/null

echo "[3/4] Python $PYVER (python-build-standalone: relocatable, glibc >= 2.17)"
"$WORK/uv/uv" python install "$PYVER" --install-dir "$WORK/py" --no-bin >/dev/null || die "could not download Python $PYVER"
PYHOME="$(ls -d "$WORK"/py/cpython-"$PYVER"*-linux-x86_64-gnu 2>/dev/null | head -1)"
[ -x "$PYHOME/bin/python3" ] || die "the downloaded Python is not where it should be"

echo "[4/4] libraries: those of the cluster's modules first, the missing ones installed (mode: $MODE)"
"$PYHOME/bin/python3" -E -s "$WORK/src/tools/build_cluster.py" --source "$WORK/src" --dest "$DEST" \
    --python-home "$PYHOME" --build "$BUILD" --mode "$MODE" $PACK $FORCE $UPDATE ${WHEELS:+--wheels "$WHEELS"} \
    || die "the build failed (see the messages above)"
case "$DEST" in
    /baul*)
        cat <<EOF

WARNING: $DEST is under /baul*. On Miztli the compute nodes do NOT see /baul1: jobs and the self-test cannot
         use this copy. Install or update the copy under /tmpu instead, e.g.
             cp $0 /tmpu/<group>/$USER/catrina-cluster/ && cd /tmpu/<group>/$USER/catrina-cluster && bash ${0##*/}
EOF
        for d in /tmpu/*/"$USER"/catrina-cluster; do
            [ -f "$d/catrina-env.sh" ] && echo "         (there is one in $d: update that one)"
        done ;;
esac
cat <<EOF

Done. Keep the folder where the compute nodes can read it (Miztli: /tmpu; Nibi: \$HOME, \$PROJECT or \$SCRATCH):

    source $DEST/catrina-env.sh      # once per session (or add it to ~/.bashrc)
    cp $DEST/examples/h2* .           # a test input and job scripts for Miztli / Nibi
    bsub < h2_miztli.sh                               # Miztli (LSF)
    sbatch h2_nibi.sh                                 # Nibi (Slurm; edit --account first)

The job script runs:   catrina h2.cin > h2.log
EOF
exit 0
__CATRINA_PAYLOAD_BELOW__
