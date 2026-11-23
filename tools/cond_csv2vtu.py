#!/usr/bin/env python3
"""Convert conduction-field CSV dumps to ParaView-ready .vtu files.

Usage: cond_csv2vtu.py <mesh.msh> <out_dir> <csv> [csv ...]

Each CSV (`<prefix>_cond_b<n>_<step>.csv`, columns x,y,z,T in body-local
coords) becomes `<out_dir>/<csv_stem>.vtu` — an UnstructuredGrid of the
tet mesh with a point-data field "T".  Named sequentially, ParaView
opens the series as a time group (File > Open, pick any, toggle the
group icon).
"""
import os
import sys
import numpy as np
import pyvista as pv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cond_field3d import parse_msh


def main():
    msh, outdir = sys.argv[1], sys.argv[2]
    pts, tets = parse_msh(msh)
    cells = np.hstack([np.full((len(tets), 1), 4), tets]).ravel()
    types = np.full(len(tets), pv.CellType.TETRA)

    for csv in sys.argv[3:]:
        data = np.loadtxt(csv, delimiter=",", skiprows=1)
        if not np.allclose(pts, data[:, :3], atol=1e-9):
            raise SystemExit(f"{csv}: node coords mismatch vs {msh}")
        grid = pv.UnstructuredGrid(cells, types, pts)
        grid["T"] = data[:, 3]
        out = os.path.join(outdir,
                           os.path.splitext(os.path.basename(csv))[0]
                           + ".vtu")
        grid.save(out)
        print(f"{csv} -> {out}  T=[{data[:,3].min():.4f},"
              f"{data[:,3].max():.4f}] K")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main()
