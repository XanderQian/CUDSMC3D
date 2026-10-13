#!/usr/bin/env python3
"""Generate an Apollo command-module-style capsule STL (surface of
revolution, axis = +x, heat shield facing -x).

Profile (meridian, base radius Rb = 1):
  1. spherical-cap heat shield: sphere radius Rs = 2.4 Rb centred
     x_s = Rs downstream of the nose  ->  shallow cap depth ~0.22 Rb
  2. shoulder fillet: arc radius r_f tangent to the cap circle and the
     33 deg cone
  3. conical backshell, 33 deg half-angle, down to aft radius r_aft
  4. flat aft closure disk

Everything is parametrized on Rb; --radius scales the output to metres.
"""
import numpy as np
import sys

# ------------------------------------------------------------ profile --

def apollo_profile(Rs=2.4, Rb=1.0, cone_deg=33.0, rf=0.10, r_aft=0.35,
                   n_cap=28, n_fil=8, n_cone=14):
    """Return meridian samples [(x, rho), ...] nose -> aft rim."""
    beta = np.radians(cone_deg)
    xs = Rs                                   # sphere centre on axis
    th_rim = np.arcsin(Rb / Rs)               # cap half-angle

    # --- spherical cap: x = xs - Rs cos t, rho = Rs sin t ---------------
    th = np.linspace(0.0, th_rim, n_cap + 1)
    cap = np.stack([xs - Rs * np.cos(th), Rs * np.sin(th)], axis=1)
    x_rim, r_rim = cap[-1]

    # --- shoulder fillet ----------------------------------------------
    # Cone line in the (x,rho) plane: rho(x) = Rb - tan(beta) (x - x_rim).
    # The fillet circle (radius rf) is tangent to the sphere (centre
    # (xs,0), radius Rs) internally and tangent to the cone line.  Its
    # centre lies on the inward-offset parallels of both.
    nx_, nr_ = np.sin(beta), np.cos(beta)     # cone-line normal (inward)
    # distance from a point (x,r) to the cone line through (x_rim,Rb):
    #   d = (x - x_rim) sin b + (Rb - r) cos b   (sign: inside < 0)
    # centre c satisfies |c - (xs,0)| = Rs - rf and d(c, line) = -rf.
    # Solve on the line through (xs,0) + t * n_cone ... use the 2-D
    # tangent construction: centre = cone-line offset by rf along the
    # inward normal intersected with |c - s| = Rs - rf.
    # Parametrize c = (x_rim,Rb) + u*(1,-tan b) + rf*(nx_,nr_):
    ux = np.array([np.cos(beta), -np.sin(beta)])   # unit along cone
    s  = np.array([xs, 0.0])
    # |P + u*ux + rf*n - s|^2 = (Rs - rf)^2,  P = (x_rim, Rb)
    A = np.array([x_rim, Rb]) + rf * np.array([nx_, nr_]) - s
    aa = 1.0                                     # |ux| = 1
    bb = 2.0 * np.dot(ux, A)
    cc = np.dot(A, A) - (Rs - rf) ** 2
    u = (-bb - np.sqrt(max(bb * bb - 4 * aa * cc, 0.0))) / (2 * aa)
    c_fil = np.array([x_rim, Rb]) + u * ux + rf * np.array([nx_, nr_])

    # fillet tangent points: to sphere (on line s->c_fil) and to cone
    t_sph = s + (c_fil - s) * (Rs / np.linalg.norm(c_fil - s))
    t_con = np.array([x_rim, Rb]) + u * ux
    a0 = np.arctan2(t_sph[1] - c_fil[1], t_sph[0] - c_fil[0])
    a1 = np.arctan2(t_con[1] - c_fil[1], t_con[0] - c_fil[0])
    ang = np.linspace(a0, a1, n_fil + 2)[1:-1]
    fil = np.stack([c_fil[0] + rf * np.cos(ang),
                    c_fil[1] + rf * np.sin(ang)], axis=1)

    # --- cone down to r_aft ---------------------------------------------
    x_aft = t_con[0] + (t_con[1] - r_aft) / np.tan(beta)
    cone = np.stack([np.linspace(t_con[0], x_aft, n_cone + 1)[1:],
                     np.linspace(t_con[1], r_aft, n_cone + 1)[1:]], axis=1)

    prof = np.vstack([cap, fil, cone])
    return prof, x_aft, r_aft


# -------------------------------------------------------- tessellation --

def revolve(prof, r_aft, n_az=72):
    """Surface of revolution about +x.  Returns list of 3x3 triangles."""
    tris = []
    ring = lambda p, ph: np.array([p[0],
                                   p[1] * np.cos(ph),
                                   p[1] * np.sin(ph)])
    np_pts = len(prof)
    phis = np.linspace(0, 2 * np.pi, n_az, endpoint=False)
    for j in range(n_az):
        p0, p1 = phis[j], phis[(j + 1) % n_az]
        # nose fan (prof[0].rho == 0)
        a, b = ring(prof[1], p0), ring(prof[1], p1)
        apex = np.array([prof[0][0], 0.0, 0.0])
        tris.append((apex, a, b))
        # profile quads between rings 1..np-1
        for i in range(1, np_pts - 1):
            q00, q01 = ring(prof[i], p0), ring(prof[i], p1)
            q10, q11 = ring(prof[i + 1], p0), ring(prof[i + 1], p1)
            tris.append((q00, q10, q11))
            tris.append((q00, q11, q01))
        # aft disk fan at the last ring
        c00 = ring(prof[-1], p0)
        c01 = ring(prof[-1], p1)
        ctr = np.array([prof[-1][0], 0.0, 0.0])
        tris.append((c01, c00, ctr))          # normal +x (downstream)
    return tris


def write_stl(tris, path):
    with open(path, "w") as f:
        f.write("solid apollo\n")
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            m = np.linalg.norm(n)
            if m > 0: n /= m
            f.write(f"facet normal {n[0]:.4e} {n[1]:.4e} {n[2]:.4e}\n"
                    " outer loop\n")
            for v in t:
                f.write(f"  vertex {v[0]:.7e} {v[1]:.7e} {v[2]:.7e}\n")
            f.write(" endloop\nendfacet\n")
        f.write("endsolid apollo\n")


def main():
    radius = float(sys.argv[1]) if len(sys.argv) > 1 else 2.5e-3  # [m]
    out = sys.argv[2] if len(sys.argv) > 2 else "examples/apollo_cm.stl"
    prof, x_aft, r_aft = apollo_profile()
    # flip winding so facet normals point outward (positive volume)
    tris = [np.array([t[0], t[2], t[1]]) * radius
            for t in revolve(prof, r_aft)]
    write_stl(tris, out)
    h = (prof[-1][0] - prof[0][0]) * radius
    print(f"{out}: {len(tris)} tris, base D = {2*radius*1e3:.2f} mm, "
          f"height = {h*1e3:.2f} mm, aft R = {r_aft*radius*1e3:.2f} mm")


if __name__ == "__main__":
    main()
