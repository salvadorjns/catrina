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
#   bash CATRINA_v@VERSION@_cluster.sh --no-blender        # without the Blender renderer (catrina-cluster/blender,
#                                                          # about 1 GB: Python 3.13 + the bpy module, engine of ALEBRIJE)
#
# On a cluster with 'module' (Nibi, Miztli, ...) it first uses what the cluster already has: a Python >= 3.10
# module (and scipy-stack / rdkit where they exist) and installs only the missing libraries on top of it (about
# 1-2.5 GB). Without a suitable module it builds the self-contained folder (own Python, about 3 GB).
#
# Run it on the cluster's login node if it has internet (Nibi does), or on any x86-64 Linux computer and copy
# the folder:   scp catrina-cluster.tar.gz user@cluster:   then on the cluster:   tar xzf catrina-cluster.tar.gz
set -u
die() { echo; echo "CATRINA-cluster: $*" >&2; exit 1; }
DEST=""; PACK=""; WHEELS=""; FORCE=""; MODE="auto"; UPDATE=""; BLENDER=1; BPY_VERSION="5.3.1"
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
        --no-blender) BLENDER=0; shift ;;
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

echo "[1/5] CATRINA source"
mkdir -p "$WORK/src"
if [ -n "$TREE" ]; then
    (cd "$TREE" && tar --exclude=.git --exclude='*.pyc' --exclude=__pycache__ --exclude=./docs --exclude=./tests \
        --exclude=./validation/bundles --exclude=./examples -cf - .) | tar -xmf - -C "$WORK/src" \
        || die "could not copy $TREE"
    echo "from $TREE"
else
    tail -n +"$LINE" "$SELF" | tar -xzm -C "$WORK/src" || die "this installer file is damaged or incomplete; download it again"
fi

echo "[2/5] uv $UV_VERSION (downloads Python)"
download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-musl.tar.gz" "$WORK/uv.tgz" \
    || die "could not reach github.com (internet? behind a proxy set https_proxy=http://host:port)"
mkdir -p "$WORK/uv" && tar -xzf "$WORK/uv.tgz" -C "$WORK/uv" --strip-components=1 || die "could not unpack uv"
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-1}" UV_CACHE_DIR="$WORK/cache"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX PIP_CONFIG_FILE PIP_FIND_LINKS PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_NO_INDEX 2>/dev/null || true
export PIP_CONFIG_FILE=/dev/null

echo "[3/5] Python $PYVER (python-build-standalone: relocatable, glibc >= 2.17)"
"$WORK/uv/uv" python install "$PYVER" --install-dir "$WORK/py" --no-bin >/dev/null || die "could not download Python $PYVER"
PYHOME="$(ls -d "$WORK"/py/cpython-"$PYVER"*-linux-x86_64-gnu 2>/dev/null | head -1)"
[ -x "$PYHOME/bin/python3" ] || die "the downloaded Python is not where it should be"

echo "[4/5] libraries: those of the cluster's modules first, the missing ones installed (mode: $MODE)"
"$PYHOME/bin/python3" -E -s "$WORK/src/tools/build_cluster.py" --source "$WORK/src" --dest "$DEST" \
    --python-home "$PYHOME" --build "$BUILD" --mode "$MODE" $PACK $FORCE $UPDATE ${WHEELS:+--wheels "$WHEELS"} \
    || die "the build failed (see the messages above)"
if [ "$BLENDER" = 1 ]; then
    echo "[5/5] Blender for the 3D images (the renderer of ALEBRIJE; bpy $BPY_VERSION on glibc >= 2.28, Blender 3.3 LTS below)"
    BL="$DEST/blender"
    GL=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
    GLMAJ=${GL%%.*}; GLMIN=${GL#*.}; GLMIN=${GLMIN%%.*}
    if [ -n "$GL" ] && { [ "$GLMAJ" -lt 2 ] || { [ "$GLMAJ" -eq 2 ] && [ "$GLMIN" -lt 28 ]; }; }; then
        # glibc 2.17 (CentOS 7, Miztli): bpy and Blender >= 3.5 need glibc 2.28; Blender 3.3 LTS is the last one
        # built on CentOS 7, so its official executable is used (background mode, Cycles on the CPU)
        B33="blender-3.3.21-linux-x64"
        BLV=""
        [ -x "$BL/bin/blender" ] && BLV=$(env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH OMP_NUM_THREADS=1 \
            "$BL/bin/blender" -t 1 --background --factory-startup --version 2>"$WORK/blv.err" | grep -m1 '^Blender 3.3')
        if [ -n "$BLV" ]; then
            echo "  already installed: $BLV"
        elif [ -x "$BL/bin/blender" ] && [ -x "$BL/$B33/blender" ] && grep -q "Resource temporarily unavailable" "$WORK/blv.err" 2>/dev/null; then
            # login nodes limit the threads of a user: Blender is there, it just cannot start here
            echo "  installed ($BL/$B33), but this login node does not let it start its threads (ulimit -u); the"
            echo "  compute nodes are checked by the campaigns with a short job (catrina-render check --test there)"
        else
            echo "  glibc $GL: the bpy module needs 2.28, so the Blender 3.3 LTS executable (built for glibc 2.17) is used"
            mkdir -p "$BL/bin"
            if download "https://download.blender.org/release/Blender3.3/$B33.tar.xz" "$WORK/$B33.tar.xz" \
               || download "https://mirror.clarkson.edu/blender/release/Blender3.3/$B33.tar.xz" "$WORK/$B33.tar.xz"; then
                rm -rf "${BL:?}/$B33"
                tar -xJf "$WORK/$B33.tar.xz" -C "$BL" && rm -f "$WORK/$B33.tar.xz"
                cat > "$BL/bin/blender" <<BLW
#!/bin/sh
# Blender 3.3 LTS for CATRINA's renderer (glibc 2.17); libraries that the system lacks go in ../libs/lib
HERE=\$(cd "\$(dirname "\$0")/.." && pwd)
[ -d "\$HERE/libs/lib" ] && export LD_LIBRARY_PATH="\$HERE/libs/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "\$HERE/$B33/blender" "\$@"
BLW
                chmod +x "$BL/bin/blender"
                if ! "$BL/bin/blender" --background --factory-startup --version >/dev/null 2>"$WORK/bl.err"; then
                    cp "$WORK/bl.err" "$BL/blender-start.err"
                    echo "  Blender needs system libraries that this node lacks ($(grep -o 'lib[A-Za-z0-9_+-]*\.so[.0-9]*' "$WORK/bl.err" | head -3 | tr '\n' ' ')):"
                    echo "  getting them from conda-forge (micromamba) into $BL/libs"
                    if download "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64" "$WORK/micromamba"; then
                        chmod +x "$WORK/micromamba"
                        MAMBA_ROOT_PREFIX="$WORK/mamba" "$WORK/micromamba" create -y -q -p "$BL/libs" -c conda-forge \
                            libgl libglx xorg-libx11 xorg-libxi xorg-libxrender xorg-libxfixes xorg-libxext \
                            xorg-libxxf86vm xorg-libsm xorg-libice libxkbcommon >/dev/null 2>&1 \
                            || echo "  conda-forge was not reachable"
                    fi
                fi
                if "$BL/bin/blender" --background --factory-startup --version 2>/dev/null | grep -q "^Blender 3.3"; then
                    echo "  Blender 3.3.21 LTS ready (catrina-render check --test)"
                else
                    echo "  WARNING: Blender does not start on this node (see $BL/blender-start.err); the 3D images fall back"
                    echo "  to matplotlib"
                fi
            else
                echo "  could not download Blender 3.3 LTS (download.blender.org): the 3D images fall back to matplotlib"
            fi
        fi
    elif [ -x "$BL/bin/python" ] && "$BL/bin/python" -I -c "import bpy, sys; sys.exit(0 if bpy.app.version_string.startswith('${BPY_VERSION%.*}') else 1)" >/dev/null 2>&1; then
        echo "  already installed: $("$BL/bin/python" -I -c 'import bpy; print(bpy.app.version_string)')"
    else
        rm -rf "${BL:?}/python" "${BL:?}/bin"
        mkdir -p "$BL/bin"
        if "$WORK/uv/uv" python install 3.13 --install-dir "$BL/python" --no-bin >/dev/null; then
            BPY=$(ls -d "$BL"/python/cpython-3.13.*-linux-x86_64-gnu 2>/dev/null | head -1)/bin/python3
            "$WORK/uv/uv" pip install --python "$BPY" --break-system-packages --quiet "bpy==$BPY_VERSION" numpy \
                || echo "  could not install bpy (about 430 MB from PyPI)"
            cat > "$BL/bin/python" <<'PYW'
#!/bin/sh
# the Python of CATRINA's Blender renderer (bpy); libraries that the system lacks go in ../libs/lib
HERE=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$HERE/libs/lib" ] && export LD_LIBRARY_PATH="$HERE/libs/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$(ls -d "$HERE"/python/cpython-3.13.*-linux-x86_64-gnu | head -1)/bin/python3" "$@"
PYW
            chmod +x "$BL/bin/python"
            if ! "$BL/bin/python" -I -c "import bpy" >/dev/null 2>"$WORK/bpy.err"; then
                MISSING=$(grep -o "lib[A-Za-z0-9_+-]*\.so[.0-9]*" "$WORK/bpy.err" | head -3 | tr '\n' ' ')
                echo "  bpy needs system libraries that this node lacks (${MISSING:-see $BL/bpy-import.err}): getting"
                echo "  them from conda-forge (micromamba) into $BL/libs"
                cp "$WORK/bpy.err" "$BL/bpy-import.err"
                if download "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64" "$WORK/micromamba"; then
                    chmod +x "$WORK/micromamba"
                    MAMBA_ROOT_PREFIX="$WORK/mamba" "$WORK/micromamba" create -y -q -p "$BL/libs" -c conda-forge \
                        libgl libglx libegl xorg-libx11 xorg-libxi xorg-libxrender xorg-libxfixes xorg-libxext \
                        xorg-libxxf86vm xorg-libsm xorg-libice libxkbcommon >/dev/null 2>&1 \
                        || echo "  conda-forge was not reachable"
                fi
            fi
            if "$BL/bin/python" -I -c "import bpy" >/dev/null 2>&1; then
                echo "  Blender $("$BL/bin/python" -I -c 'import bpy; print(bpy.app.version_string)') ready (catrina-render check --test)"
            else
                echo "  WARNING: bpy does not import on this node (see $BL/bpy-import.err); the 3D images fall back to"
                echo "  matplotlib. Point CATRINA_BLENDER to a working blender executable, or ask the admins for libGL/libX11."
            fi
        else
            echo "  could not download Python 3.13: no Blender installed (the 3D images fall back to matplotlib)"
        fi
    fi
fi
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

Any other cluster (Slurm, LSF, PBS Pro, Torque, Grid Engine, OAR, HTCondor, Flux): CATRINA finds the scheduler
itself and writes the job script for it:
    catrina-submit --detect                                         # which scheduler this machine has
    catrina-submit --cluster auto --cores 16 --memory 64GB --time 24:00:00 -- catrina h2.cin
    catrina-submit --new-cluster mysite --scheduler slurm           # a site profile: account, scratch, modules
Blender renderer (3D images, engine of ALEBRIJE: please cite it):   catrina-render check --test
EOF
exit 0
__CATRINA_PAYLOAD_BELOW__
