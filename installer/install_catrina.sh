#!/usr/bin/env bash
# CATRINA — single-file installer for Linux and macOS (install, update and uninstall).
#
#   bash CATRINA_v1.0_install.sh                 install or update (no administrator rights needed)
#   bash CATRINA_v1.0_install.sh --uninstall     remove CATRINA
#   bash CATRINA_v1.0_install.sh --help
#
# Everything CATRINA needs is inside this file (the program, its manual and the precompiled
# four-component eigensolver zquatev for Linux x86_64/aarch64 and macOS). The installer does not use
# the Python of the system, conda, apt or sudo: it downloads 'uv' (a single program, from GitHub) and
# with it a private Python 3.12 and the Python libraries (PySCF, PySide6, ...) into
#   ~/.local/share/catrina   (change with --prefix DIR or CATRINA_HOME)
# then links the commands into ~/.local/bin and adds CATRINA to the applications menu.
# Running it again updates CATRINA in place; the file never mixes versions (the installed files are
# checked against the ones in this installer).
set -u
BUILD="@BUILD@"
VERSION="@VERSION@"
PYVER="${CATRINA_PYTHON:-3.12}"
PREFIX="${CATRINA_HOME:-$HOME/.local/share/catrina}"
BINDIR="${CATRINA_BINDIR:-$HOME/.local/bin}"
DESKTOP=1
UNINSTALL=0
OFFLINE=""
OPTIONAL=1
BLENDER=1
ASSUME_YES=0
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
FROM_TREE=""
UV_VERSION="@UV_VERSION@"
case "$UV_VERSION" in @*) UV_VERSION="0.13.13" ;; esac

usage() { sed -n '2,16p' "$SELF" | sed 's/^# \{0,1\}//'; cat <<EOF

Options:
  --prefix DIR       install into DIR (default $PREFIX)
  --bindir DIR       where to link the commands (default $BINDIR)
  --no-desktop       do not add CATRINA to the applications menu / desktop
  --no-optional      skip the optional libraries (VTK viewer, DMRG)
  --no-blender       do not install Blender for the 3D images when none is found (about 1 GB; the renderer of
                     ALEBRIJE uses your own Blender when there is one)
  --offline DIR      install the Python libraries from a wheelhouse folder (no internet)
  --yes              answer yes to questions (installing missing system libraries for the window)
  --uninstall        remove CATRINA (the environment, the commands and the menu entries)
  --from-tree DIR    install from an unpacked CATRINA folder instead of the files inside this installer
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix) PREFIX="$2"; shift 2 ;;
        --bindir) BINDIR="$2"; shift 2 ;;
        --no-desktop) DESKTOP=0; shift ;;
        --no-optional) OPTIONAL=0; shift ;;
        --no-blender) BLENDER=0; shift ;;
        --offline) OFFLINE="$2"; shift 2 ;;
        --yes|-y) ASSUME_YES=1; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        --from-tree) FROM_TREE="$(cd "$2" && pwd)"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option: $1 (see --help)"; exit 2 ;;
    esac
done

# run from an unpacked source folder (CATRINA_v1.0.zip -> installer/install_catrina.sh): use that folder
if [ -z "$FROM_TREE" ]; then
    _L=$(awk '/^__CATRINA_PAYLOAD_BELOW__$/ {print NR + 1; exit 0}' "$SELF")
    if [ -z "$_L" ] || [ -z "$(tail -n +"$_L" "$SELF" | head -c 2)" ]; then
        _T="$(cd "$(dirname "$SELF")/.." && pwd)"
        [ -f "$_T/pyproject.toml" ] && [ -d "$_T/src/catrina" ] && FROM_TREE="$_T"
    fi
fi
if [ -n "$FROM_TREE" ]; then   # the build and version of the folder, not of this template
    BUILD="$( ([ -d "$FROM_TREE/.git" ] && cd "$FROM_TREE" && git log -1 --format=%h 2>/dev/null) || sed -n 's/^_COMMIT = "\(.*\)"/\1/p' "$FROM_TREE/src/catrina/_build.py" 2>/dev/null)"
    case "$BUILD" in ""|*'$'*) BUILD="from folder" ;; esac
    VERSION="$(sed -n 's/^version *= *"\([0-9]*\.[0-9]*\).*/\1/p' "$FROM_TREE/pyproject.toml" | head -1)"
fi
mkdir -p "$PREFIX" || { echo "Cannot create $PREFIX"; exit 1; }
LOG="$PREFIX/install.log"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1
step() { printf '\n==> %s\n' "$*"; }
die()  { printf '\nERROR: %s\nThe full log is in %s\n' "$*" "$LOG"; exit 1; }
ask()  { [ "$ASSUME_YES" = 1 ] && return 0; [ -t 0 ] || return 1; printf '%s [Y/n] ' "$1"; read -r a; case "$a" in n*|N*) return 1;; *) return 0;; esac; }

COMMANDS="catrina catrina-studio catrina-qb catrina-sum catrina-ext catrina-int catrina-util catrina-engine catrina-scf catrina-view catrina-plot catrina-campaign catrina-gbw catrina-convert catrina-geom catrina-examples catrina-job catrina-submit catrina-run catrina-pack catrina-atlas catrina-validate catrina-et catrina-tunnel catrina-vtst catrina-benchsets catrina-mpi catrina-f12 catrina-platform-check"

if [ "$UNINSTALL" = 1 ]; then
    step "Removing CATRINA from $PREFIX"
    for c in $COMMANDS; do
        if [ -L "$BINDIR/$c" ] && readlink "$BINDIR/$c" | grep -q "$PREFIX"; then rm -f "$BINDIR/$c"; fi
    done
    rm -f "$HOME/.local/share/applications/catrina.desktop" "$HOME/Desktop/catrina.desktop" \
          "$HOME/Escritorio/catrina.desktop" "$HOME/.local/share/icons/hicolor/256x256/apps/catrina.png"
    rm -rf "$HOME/Applications/CATRINA.app"
    rm -rf "$PREFIX"
    echo "CATRINA removed. (Your calculations and settings in ~/.config/catrina are kept.)"
    exit 0
fi

echo "CATRINA $VERSION (build $BUILD) — Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis"
echo "Installing into: $PREFIX"

# ------------------------------------------------------------------ platform
OS="$(uname -s)"; ARCH="$(uname -m)"
case "$OS-$ARCH" in
    Linux-x86_64)   UVT="x86_64-unknown-linux-musl";  ZQTAG="manylinux2014_x86_64" ;;
    Linux-aarch64|Linux-arm64) UVT="aarch64-unknown-linux-musl"; ZQTAG="manylinux2014_aarch64" ;;
    Darwin-arm64)   UVT="aarch64-apple-darwin";      ZQTAG="macosx_11_0_arm64" ;;
    Darwin-x86_64)  UVT="x86_64-apple-darwin";       ZQTAG="macosx_11_0_x86_64" ;;
    *) die "this computer ($OS $ARCH) is not supported by this installer (Linux x86_64/aarch64, macOS). On Windows use CATRINA_${VERSION}_install_windows.bat" ;;
esac
echo "Computer: $OS $ARCH"
for t in tar gzip; do command -v $t >/dev/null 2>&1 || die "the program '$t' is needed (it is part of every Linux/macOS)"; done

# ------------------------------------------------------------------ unpack
step "Unpacking CATRINA"
SRC="$PREFIX/source"
rm -rf "$SRC.new" && mkdir -p "$SRC.new"
if [ -n "$FROM_TREE" ]; then
    [ -f "$FROM_TREE/pyproject.toml" ] || die "$FROM_TREE is not a CATRINA folder (no pyproject.toml)"
    (cd "$FROM_TREE" && tar --exclude=.git --exclude='*.pyc' --exclude=__pycache__ -cf - .) | tar -xf - -C "$SRC.new" \
        || die "could not copy $FROM_TREE"
else
    LINE=$(awk '/^__CATRINA_PAYLOAD_BELOW__$/ {print NR + 1; exit 0}' "$SELF")
    [ -n "$LINE" ] || die "the installer file is damaged (no payload); download it again"
    tail -n +"$LINE" "$SELF" | tar -xz -C "$SRC.new" || die "the installer file is damaged or incomplete; download it again"
fi
rm -rf "$SRC" && mv "$SRC.new" "$SRC"
echo "Unpacked into $SRC"

# ------------------------------------------------------------------ uv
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
step "Getting uv (installer of Python and of the Python libraries)"
UV="$PREFIX/bin/uv"
mkdir -p "$PREFIX/bin"
if [ -x "$UV" ] && "$UV" --version >/dev/null 2>&1; then
    echo "uv already present: $("$UV" --version)"
elif [ -f "$SRC/installer/uv/uv-$UVT.tar.gz" ]; then
    tar -xzf "$SRC/installer/uv/uv-$UVT.tar.gz" -C "$PREFIX/bin" --strip-components=1 || die "could not unpack uv"
else
    TMP="$(mktemp -d)"
    download "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$UVT.tar.gz" "$TMP/uv.tgz" \
        || die "could not download uv from github.com (is there internet access? a proxy can be set with https_proxy=...)"
    tar -xzf "$TMP/uv.tgz" -C "$PREFIX/bin" --strip-components=1 || die "could not unpack uv"
    rm -rf "$TMP"
fi
"$UV" --version || die "uv does not run on this computer"
export UV_PYTHON_INSTALL_DIR="$PREFIX/python" UV_CACHE_DIR="$PREFIX/cache" UV_PYTHON_PREFERENCE=only-managed
# use the certificates of the system (works behind university / company proxies that inspect HTTPS)
export UV_SYSTEM_CERTS="${UV_SYSTEM_CERTS:-1}" UV_PYTHON_BIN_DIR="$PREFIX/bin"
unset VIRTUAL_ENV CONDA_PREFIX PYTHONPATH PYTHONHOME 2>/dev/null || true

# ------------------------------------------------------------------ Python
step "Installing a private Python $PYVER (independent of the system, conda or other Pythons)"
"$UV" python install "$PYVER" || die "could not install Python $PYVER"
VENV="$PREFIX/venv"
VPY="$VENV/bin/python"
if [ -x "$VPY" ] && "$VPY" -c "import sys; sys.exit(0 if sys.version_info[:2]==tuple(map(int,'$PYVER'.split('.'))) and '$PREFIX' in sys.base_prefix else 1)" 2>/dev/null; then
    echo "Reusing the environment $VENV"
else
    [ -e "$VENV" ] && echo "Replacing the previous environment $VENV (it was made with another Python)"
    rm -rf "$VENV"
    "$UV" venv --python "$PYVER" "$VENV" || die "could not create the Python environment"
fi
"$VPY" -c "import sys; print('Python', sys.version.split()[0], 'in', sys.prefix)"

# ------------------------------------------------------------------ libraries
step "Installing CATRINA and its libraries (PySCF, zquatev, PySide6, matplotlib, RDKit, ...)"
WH="$SRC/installer/wheels"
PIPARGS=(--python "$VPY" --find-links "$WH")
if [ -n "$OFFLINE" ]; then PIPARGS+=(--offline --find-links "$OFFLINE" --no-index); fi
ZQ="$(ls "$WH"/zquatev-*-py3-none-"$ZQTAG".whl 2>/dev/null | head -1)"
if [ -n "$ZQ" ]; then
    echo "zquatev: precompiled for $ZQTAG (no compiler needed)"
    "$UV" pip install --python "$VPY" --reinstall-package zquatev ${OFFLINE:+--offline --no-index --find-links "$OFFLINE"} "$ZQ" \
        || die "could not install zquatev"
fi
"$UV" pip install "${PIPARGS[@]}" "$SRC" || die "the Python libraries could not be installed (see the messages above)"
"$UV" pip install "${PIPARGS[@]}" --reinstall-package catrina --no-deps "$SRC" >/dev/null || die "could not install the CATRINA files"
PP="$(ls "$WH"/pyscf_properties-*.whl 2>/dev/null | head -1)"   # built from github pyscf/properties 4eee5a4: the
[ -n "$PP" ] && "$UV" pip install --python "$VPY" --no-deps --reinstall-package pyscf-properties "$PP" >/dev/null \
    || echo "pyscf-properties wheel not installed: NMR, magnetizability and hyperfine may fail"   # PyPI 0.1.0 is older
"$UV" pip install "${PIPARGS[@]}" "pytest>=7" >/dev/null || echo "pytest not installed: catrina-validate will say how to add it"
"$UV" pip install "${PIPARGS[@]}" "trexio>=2.4" "qcelemental>=0.25" "ipie>=0.7" "mcfun>=0.3" >/dev/null \
    || echo "trexio/qcelemental not installed: catrina-convert --trexio/--qcschema will say how to add them"
"$UV" pip install "${PIPARGS[@]}" "pyscf-forge>=1.1" >/dev/null 2>&1 \
    || echo "pyscf-forge not installed (it builds from source and needs BLAS and CMake): --correlation lno-ccsd(t) will say so"
if [ -z "$OFFLINE" ] && command -v cmake >/dev/null && command -v git >/dev/null; then
    "$VPY" -m catrina.f12 build >/dev/null 2>&1 || echo "libcint with F12 integrals not built: run catrina-f12 build for --correlation mp2-f12"
else
    echo "cmake or git missing: --correlation mp2-f12 needs  catrina-f12 build  (libcint with its F12 integrals, ~30 s)"
fi
if [ "$OPTIONAL" = 1 ] && [ -z "$OFFLINE" ]; then
    step "Optional libraries (the installation works without them)"
    "$UV" pip install --python "$VPY" "vtk>=9.2" Pillow || echo "VTK not installed: CATRINA's own 3D viewer is used"
    "$UV" pip install --python "$VPY" "block2>=0.5.3" || echo "block2 not installed: DMRG unavailable"
    "$UV" pip install --python "$VPY" "ase>=3.22,<4" "openbabel-wheel>=3.1,<4" \
        || echo "ASE/Open Babel not installed: CATRINA's own readers cover the common structure formats"
    if command -v nvidia-smi >/dev/null 2>&1; then
        "$UV" pip install --python "$VPY" cupy-cuda12x || echo "CuPy not installed: processor only"
    fi
fi

if [ "$BLENDER" = 1 ] && [ -z "$OFFLINE" ]; then
    step "Blender for the 3D images (the renderer of ALEBRIJE)"
    if "$VPY" -m catrina.programs catrina-render check 2>/dev/null | grep -q "^Blender "; then
        "$VPY" -m catrina.programs catrina-render check | head -1
    else
        PATH="$PREFIX/bin:$PATH" "$VPY" -m catrina.programs catrina-render install --dest "$PREFIX/blender" \
            || echo "Blender not installed: the 3D images use matplotlib (install Blender from blender.org, or run: catrina-render install)"
    fi
fi

# ------------------------------------------------------------------ checks
step "Checking the installation"
"$VPY" - "$SRC" <<'PY' || die "the installation check failed (see above)"
import hashlib, importlib, sys
from pathlib import Path
bad = []
for m in ("numpy", "scipy", "pyscf", "zquatev", "h5py", "psutil", "matplotlib", "skimage", "rdkit", "cclib",
          "catrina", "catrina.engine.core", "catrina.wavefunction_io"):
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {e}")
if bad:
    print("Missing:", *bad, sep="\n  ")
    sys.exit(1)
import numpy as np, zquatev
n = 24
r = np.random.default_rng(0)
A = r.normal(size=(n, n)) + 1j * r.normal(size=(n, n)); A = A + A.conj().T
B = r.normal(size=(n, n)) + 1j * r.normal(size=(n, n)); B = B - B.T
H = np.block([[A, B], [-B.conj(), A.conj()]])
e, v = zquatev.eigh(H)
err = float(np.abs(np.sort(e) - np.linalg.eigvalsh(H)).max())
print(f"zquatev (four-component eigensolver): OK, error {err:.1e}")
if err > 1e-9:
    sys.exit(1)
import catrina
src = Path(sys.argv[1]) / "src" / "catrina"
inst = Path(catrina.__file__).parent
diff = [r for r in ("engine/core.py", "orca_gbw.py", "wavefunction_io.py", "gui/main_window.py")
        if (src / r).exists() and hashlib.sha256((src / r).read_bytes()).digest()
        != hashlib.sha256((inst / r).read_bytes()).digest()]
if diff:
    print("Installed files differ from this installer:", diff)
    sys.exit(1)
from catrina._build import build
print(f"CATRINA {catrina.__version__} build {build()}: files identical to this installer")
PY

# ------------------------------------------------------------------ graphical libraries (Linux)
GUI_OK=1
if [ "$OS" = Linux ]; then
    step "Checking the libraries of the window (Qt)"
    QTPLUG="$("$VPY" -c 'import PySide6, os; print(os.path.join(os.path.dirname(PySide6.__file__), "Qt", "plugins", "platforms", "libqxcb.so"))' 2>/dev/null)"
    MISSING=""
    if [ -n "$QTPLUG" ] && [ -f "$QTPLUG" ] && command -v ldd >/dev/null 2>&1; then
        MISSING="$(ldd "$QTPLUG" 2>/dev/null | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')"
    fi
    if [ -n "$MISSING" ]; then
        GUI_OK=0
        echo "The window of CATRINA needs these system libraries, missing here: $MISSING"
        PKGS=""; PM=""
        if command -v apt-get >/dev/null 2>&1; then
            PM="apt-get install -y"; PKGS="libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0 libegl1 libgl1 libfontconfig1 libdbus-1-3"
        elif command -v dnf >/dev/null 2>&1; then
            PM="dnf install -y"; PKGS="xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil libxkbcommon-x11 mesa-libEGL mesa-libGL fontconfig dbus-libs"
        elif command -v zypper >/dev/null 2>&1; then
            PM="zypper install -y"; PKGS="libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxkbcommon-x11-0 libEGL1 libGL1 fontconfig"
        elif command -v pacman >/dev/null 2>&1; then
            PM="pacman -S --needed --noconfirm"; PKGS="xcb-util-cursor xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil libxkbcommon-x11 libglvnd fontconfig"
        fi
        if [ -n "$PM" ] && command -v sudo >/dev/null 2>&1 && ask "Install them now with: sudo $PM ...?"; then
            [ "$PM" = "apt-get install -y" ] && sudo apt-get update -y
            sudo $PM $PKGS && GUI_OK=1
            MISSING="$(ldd "$QTPLUG" 2>/dev/null | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')"
            [ -n "$MISSING" ] && GUI_OK=0
        fi
        if [ "$GUI_OK" = 0 ]; then
            echo "The commands work without them; for the window ask the administrator to run:"
            echo "    sudo $PM $PKGS"
        fi
    else
        echo "OK"
    fi
fi

# ------------------------------------------------------------------ commands and launcher
step "Linking the commands into $BINDIR"
mkdir -p "$BINDIR"
for c in $COMMANDS; do
    [ -x "$VENV/bin/$c" ] && ln -sf "$VENV/bin/$c" "$BINDIR/$c"
done
case ":$PATH:" in
    *":$BINDIR:"*) ;;
    *) for rc in "$HOME/.bashrc" "$HOME/.zshrc" "$HOME/.profile"; do
           [ -f "$rc" ] || continue
           grep -q "CATRINA commands" "$rc" || printf '\n# CATRINA commands\nexport PATH="%s:$PATH"\n' "$BINDIR" >> "$rc"
       done
       echo "$BINDIR was added to PATH in your shell start files (open a new terminal)" ;;
esac

ICON="$SRC/src/catrina/resources/catrina_256.png"
if [ "$DESKTOP" = 1 ] && [ "$OS" = Linux ]; then
    step "Adding CATRINA to the applications menu and to the desktop"
    mkdir -p "$HOME/.local/share/applications" "$HOME/.local/share/icons/hicolor/256x256/apps"
    cp "$ICON" "$HOME/.local/share/icons/hicolor/256x256/apps/catrina.png" 2>/dev/null || true
    DF="$HOME/.local/share/applications/catrina.desktop"
    cat > "$DF" <<EOF
[Desktop Entry]
Type=Application
Name=CATRINA
GenericName=Relativistic QTAIM
Comment=Chemical Atoms via Topology: Relativistic Integration and Numerical Analysis
Exec=$VENV/bin/catrina %F
Icon=$HOME/.local/share/icons/hicolor/256x256/apps/catrina.png
Terminal=false
Categories=Science;Chemistry;Education;
EOF
    chmod +x "$DF"
    for d in "$(command -v xdg-user-dir >/dev/null 2>&1 && xdg-user-dir DESKTOP)" "$HOME/Desktop" "$HOME/Escritorio"; do
        if [ -n "$d" ] && [ -d "$d" ]; then
            cp "$DF" "$d/catrina.desktop" && chmod +x "$d/catrina.desktop"
            command -v gio >/dev/null 2>&1 && gio set "$d/catrina.desktop" metadata::trusted true 2>/dev/null
            break
        fi
    done
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$HOME/.local/share/applications" 2>/dev/null
elif [ "$DESKTOP" = 1 ] && [ "$OS" = Darwin ]; then
    step "Adding CATRINA to ~/Applications"
    APP="$HOME/Applications/CATRINA.app/Contents"
    mkdir -p "$APP/MacOS" "$APP/Resources"
    printf '#!/bin/bash\nexec "%s/bin/catrina" "$@"\n' "$VENV" > "$APP/MacOS/CATRINA"
    chmod +x "$APP/MacOS/CATRINA"
    printf '<?xml version="1.0" encoding="UTF-8"?>\n<plist version="1.0"><dict><key>CFBundleExecutable</key><string>CATRINA</string><key>CFBundleName</key><string>CATRINA</string><key>CFBundleIdentifier</key><string>org.catrina.app</string></dict></plist>\n' > "$APP/Info.plist"
fi

"$UV" cache clean >/dev/null 2>&1 || true            # downloads are not kept (saves ~1 GB)
step "Done"
echo "CATRINA $VERSION (build $BUILD) is installed."
echo "  window:   catrina            (or from the applications menu)"
echo "  commands: catrina-engine, catrina-scf, catrina-convert, catrina-geom, ... (--help on each)"
echo "  update:   run this installer again; remove: bash $(basename "$SELF") --uninstall"
[ "$GUI_OK" = 1 ] || echo "  note: the window needs the system libraries listed above"
echo "  log of this installation: $LOG"
exit 0
__CATRINA_PAYLOAD_BELOW__
