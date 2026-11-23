#!/usr/bin/env python3
"""Render the conduction-mesh temperature field as a 3-D cloud plot.

Reads a `<prefix>_cond_b<n>_<step>.csv` dump (x,y,z,T per node,
body-local frame) plus the source .msh tet mesh, builds a
pyvista UnstructuredGrid, and renders:
  - the boundary surface colored by nodal T
  - a clipped half of the volume showing the interior field
Usage: cond_field3d.py mesh.msh field.csv out.png [clip_axis]
"""
import sys
import numpy as np
import pyvista as pv


def parse_msh(path):
    """Minimal .msh v4.x/v2.2 reader -> (points, tets)."""
    lines = open(path).read().splitlines()
    i = lines.index("$MeshFormat") + 1
    ver = lines[i].split()[0]
    v4 = ver.startswith("4")

    i = lines.index("$Nodes") + 1
    tag2idx, pts = {}, []
    if v4:
        nblocks, nnodes = int(lines[i].split()[0]), int(lines[i].split()[1])
        i += 1
        for _ in range(nblocks):
            edim, etag, par, nblk = map(int, lines[i].split()[:4]); i += 1
            tags = [int(lines[i + k]) for k in range(nblk)]; i += nblk
            for k in range(nblk):
                xyz = lines[i].split()[:3]; i += 1
                tag2idx[tags[k]] = len(pts)
                pts.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])
    else:
        nnodes = int(lines[i]); i += 1
        for _ in range(nnodes):
            p = lines[i].split(); i += 1
            tag2idx[int(p[0])] = len(pts)
            pts.append([float(p[1]), float(p[2]), float(p[3])])

    i = lines.index("$Elements") + 1
    tets = []
    if v4:
        nblocks = int(lines[i].split()[0]); i += 1
        for _ in range(nblocks):
            edim, etag, etype, nblk = map(int, lines[i].split()[:4]); i += 1
            for _ in range(nblk):
                p = lines[i].split(); i += 1
                if etype == 4:
                    tets.append([tag2idx[int(t)] for t in p[1:5]])
    else:
        nelem = int(lines[i]); i += 1
        for _ in range(nelem):
            p = lines[i].split(); i += 1
            etype, ntags = int(p[1]), int(p[2])
            if etype == 4:
                tets.append([tag2idx[int(t)]
                             for t in p[3 + ntags:3 + ntags + 4]])
    return np.array(pts), np.array(tets, dtype=np.int64)


def main():
    msh, csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
    axis = sys.argv[4] if len(sys.argv) > 4 else "x"

    pts, tets = parse_msh(msh)
    data = np.loadtxt(csv, delimiter=",", skiprows=1)
    T = data[:, 3]
    # CSV node order == .msh node order (loader preserves read order);
    # verify positions match to rule out tag-remap surprises
    assert np.allclose(pts, data[:, :3], atol=1e-9), \
        "csv/msh node coords mismatch"

    cells = np.hstack([np.full((len(tets), 1), 4), tets]).ravel()
    types = np.full(len(tets), pv.CellType.TETRA)
    grid = pv.UnstructuredGrid(cells, types, pts)
    grid["T"] = T

    lo, hi = float(T.min()), float(T.max())
    print(f"nodes={len(pts)} tets={len(tets)} T=[{lo:.4f},{hi:.4f}] K")

    center = pts.mean(axis=0)
    normal = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    clipped = grid.clip(normal=normal, origin=center, invert=False)

    pl = pv.Plotter(off_screen=True, window_size=(1600, 1200))
    pl.add_mesh(clipped, scalars="T", cmap="turbo",
                clim=[lo, hi],
                scalar_bar_args={"title": "T [K]", "fmt": "%.4f",
                                 "title_font_size": 28,
                                 "label_font_size": 22,
                                 "n_labels": 7})
    # thin outline of the retained boundary
    pl.add_mesh(grid.extract_surface(), scalars="T", cmap="turbo",
                clim=[lo, hi], opacity=0.35, show_scalar_bar=False,
                style="wireframe")
    pl.camera_position = "iso"
    pl.camera.zoom(1.4)
    pl.set_background("white")
    pl.show(screenshot=out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
