#!/bin/bash
# AuH, Dirac-Coulomb (4c), dyall-v2z, native set-up (no ORCA): full QTAIM run of catrina-engine.
# The engine runs in $CATRINA_BUNDLE_WORKDIR (default: this run/ folder). With a persistent work folder an
# interrupted run resumes from the engine's own validated caches (4c DCB SCF cache keyed by the hashed SCF
# functions, PySCF checkpoint, QTAIM stage caches); a cache that does not match is a miss, never reused.
# Copies the small result files to run/artifacts and prints @@BUNDLE.
set -e
RUN="$PWD"
WORK="${CATRINA_BUNDLE_WORKDIR:-$RUN}"
mkdir -p "$WORK"
cp ../input/auh.xyz "$WORK/"
( cd "$WORK" && python -m catrina.engine.core auh.xyz --basis dyall-v2z --dhf-interaction coulomb --dhf-checkpoint-restart )
mkdir -p artifacts
cp "$WORK/auh_qtaim_properties.csv" artifacts/
for f in "$WORK"/auh_catrina_v1.0.0_artifacts/*.json; do
    [ "$(stat -c %s "$f")" -lt 2000000 ] && cp "$f" artifacts/
done
if [ "$WORK" = "$RUN" ]; then
    rm -rf auh_calc auh_wavefunction auh_catrina_v1.0.0_artifacts   # large caches; small results kept in artifacts/
fi
python ../input/summarize.py
