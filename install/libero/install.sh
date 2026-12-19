#!/usr/bin/env bash
# Install LIBERO for Simple-RUA. Simple-RUA (like the reported runs) loads the four LIBERO suites
# (libero_spatial, libero_object, libero_goal, libero_10) through the LIBERO-PRO package, whose
# copies of their BDDL and init files are byte-identical to LIBERO's. So this is the same install as
# install/libero_pro/install.sh: LIBERO (import libero) + LIBERO-PRO (import liberopro) + assets;
# only the check differs (the four LIBERO suites). All options are passed through.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    -h|--help)
        sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
        echo
        exec "$HERE/../libero_pro/install.sh" --help
        ;;
esac
exec "$HERE/../libero_pro/install.sh" --check-target libero "$@"
