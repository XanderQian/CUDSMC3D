#!/usr/bin/env bash
# Regenerate the conduction tet mesh for the example sphere.
# Usage: tools/make_cond_sphere.sh [stl] [out.msh]
set -euo pipefail
STL=${1:-examples/sphere.stl}
OUT=${2:-examples/sphere_cond.msh}
HERE=$(cd "$(dirname "$0")/.." && pwd)
cat > /tmp/dsmc_cond.geo <<EOF
Merge "${HERE}/${STL}";
Surface Loop(1) = {1};
Volume(1) = {1};
EOF
gmsh -3 /tmp/dsmc_cond.geo -o "${HERE}/${OUT}" -format msh
echo "wrote ${OUT} (v4.1 ASCII: nodes + tets + boundary tris)"
