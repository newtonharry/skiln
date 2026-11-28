# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath>=1.3"]
# ///
"""Derive the float64 atan kernel coefficients used by ``skiln.backend.polyfills``.

``atan(u) = u + u * z * P(z)`` with ``z = u * u`` on ``|u| <= tan(pi/8)``. ``P`` is the
polynomial of ``N`` coefficients that minimises the maximum *relative* error of ``atan``
over that interval, found with the Remez exchange algorithm in 80-digit arithmetic.

Run: ``uv run spikes/remez_atan.py``; paste the printed tuple into ``ATAN_COEFFS``.
"""

from __future__ import annotations

import os

import mpmath as mp

mp.mp.dps = 80
N = int(os.environ.get("REMEZ_N", "10"))  # coefficients of P
ZMAX = mp.tan(mp.pi / 8) ** 2
GRID = 6000


def target(z: mp.mpf) -> mp.mpf:
    """The P(z) we want: (atan(sqrt z) / sqrt z - 1) / z (limit -1/3 at z = 0)."""
    if z == 0:
        return mp.mpf(-1) / 3
    s = mp.sqrt(z)
    return (mp.atan(s) / s - 1) / z


def weight(z: mp.mpf) -> mp.mpf:
    """dP -> relative error of atan(u): u * z * dP / atan(u)."""
    s = mp.sqrt(z)
    return z * s / mp.atan(s)


def remez() -> tuple[list[mp.mpf], mp.mpf]:
    # z = 0 has weight 0 (atan(u) ~ u there), so the reference starts just above it.
    pts = [ZMAX * (1 - mp.cos(mp.pi * (i + 1) / (N + 1))) / 2 for i in range(N + 1)]
    grid = [ZMAX * mp.mpf(j) / GRID for j in range(1, GRID + 1)]
    coeffs: list[mp.mpf] = []
    top = mp.mpf(0)
    for _ in range(60):
        rows = [[p**k for k in range(N)] + [(-1) ** i / weight(p)] for i, p in enumerate(pts)]
        sol = mp.lu_solve(mp.matrix(rows), mp.matrix([target(p) for p in pts]))
        coeffs, level = [sol[k] for k in range(N)], abs(sol[N])
        vals = [(mp.polyval(coeffs[::-1], z) - target(z)) * weight(z) for z in grid]
        extrema, run = [], [0]
        for j in range(1, len(grid)):  # the largest error of each run of one sign
            if mp.sign(vals[j]) == mp.sign(vals[run[0]]):
                run.append(j)
            else:
                extrema.append(max(run, key=lambda k: abs(vals[k])))
                run = [j]
        extrema.append(max(run, key=lambda k: abs(vals[k])))
        while len(extrema) > N + 1:  # drop the smaller end until N + 1 alternate
            extrema.pop(0 if abs(vals[extrema[0]]) < abs(vals[extrema[-1]]) else -1)
        top = max(abs(v) for v in vals)
        if len(extrema) < N + 1 or top - level < level * mp.mpf("1e-9"):
            break
        pts = [grid[k] for k in extrema]
    return coeffs, top


if __name__ == "__main__":
    coeffs, top = remez()
    print(f"max relative error of atan on |u| <= tan(pi/8): {mp.nstr(top, 5)}")
    print("ATAN_COEFFS = (")
    for c in coeffs:
        print(f"    {mp.nstr(c, 20, min_fixed=0, max_fixed=0)},")
    print(")")
