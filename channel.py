"""
Laminar flow and heat transfer between two heat-sink fins.

The gap between two neighbouring fins of a plate-fin heat sink is modelled as
a 2D channel of width S and length L, with the fin surfaces held at T_wall and
air entering at T_in with a uniform velocity. Velocity and temperature develop
*simultaneously* from the inlet — the regime real, short heat sinks work in.

Method: parabolized (boundary-layer) Navier–Stokes and energy equations,
marched in x with an implicit finite-volume scheme across the half-channel:

    rho (u du/dx + v du/dy) = -dp/dx + mu d2u/dy2
    du/dx + dv/dy = 0
    rho cp (u dT/dx + v dT/dy) = k d2T/dy2

At every station the pressure gradient dp/dx is solved together with u so
that the mass flow is conserved exactly; v then follows from continuity.
Streamwise diffusion is neglected, which is accurate when Re * L / S >> 1
(slender channels at moderate Re — exactly the heat-sink case).

Validation targets (see tests/):
    fully developed friction      f_D * Re_Dh = 96
    fully developed heat transfer Nu_Dh       = 7.54   (isothermal walls)
    hydrodynamic entrance length  L_h / (Dh Re) ≈ 0.011 (Shah & London)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# dry air at 300 K, 1 atm
AIR = dict(rho=1.177, mu=1.846e-5, k=0.02624, cp=1007.0)


@dataclass
class ChannelResult:
    x: np.ndarray            # stations [m]
    p: np.ndarray            # pressure relative to inlet [Pa]
    t_bulk: np.ndarray       # bulk (mixing-cup) temperature [K]
    nu_local: np.ndarray     # local Nusselt number based on Dh = 2 S
    u_centre: np.ndarray     # centreline velocity [m/s]
    q: float                 # heat removed per unit fin depth, whole gap [W/m]
    dp: float                # pressure drop over the channel [Pa]
    u_in: float              # inlet velocity [m/s]
    s: float                 # gap width [m]
    length: float


def _grid(n: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell-face clustered grid on [0, h] (y=0 centreline, y=h wall)."""
    eta = np.linspace(0.0, 1.0, n + 1)
    y = h * np.sin(0.5 * np.pi * eta)          # finer near the wall
    w = np.zeros(n + 1)                          # trapezoid weights
    dy = np.diff(y)
    w[:-1] += 0.5 * dy
    w[1:] += 0.5 * dy
    return y, w


def solve_channel(s: float, length: float, u_in: float, t_in: float = 300.0,
                  t_wall: float = 340.0, n: int = 60, steps: int = 1500,
                  props: dict | None = None) -> ChannelResult:
    """March the developing flow through one gap of width s and length `length`."""
    pr = props or AIR
    rho, mu, k, cp = pr["rho"], pr["mu"], pr["k"], pr["cp"]
    h = 0.5 * s
    y, w = _grid(n, h)
    m = n + 1

    # geometric x-stepping: tiny steps at the singular inlet
    r = 1.004
    dx0 = length * (r - 1) / (r**steps - 1)
    dxs = dx0 * r ** np.arange(steps)

    u = np.full(m, u_in); u[-1] = 0.0
    T = np.full(m, t_in); T[-1] = t_wall
    flow = np.dot(w, u)                          # half-channel flow per depth / rho
    v = np.zeros(m)

    xs, ps, tbs, nus, ucs = [0.0], [0.0], [t_in], [np.nan], [u_in]
    x = p = 0.0

    # second-derivative stencil on the non-uniform grid
    def d2_coeffs(j):
        hm, hp = y[j] - y[j - 1], y[j + 1] - y[j]
        return 2 / (hm * (hm + hp)), -2 / (hm * hp), 2 / (hp * (hm + hp))

    for dx in dxs:
        # ---------- momentum + mass constraint: unknowns u_0..u_n, P = dp/dx ----------
        A = np.zeros((m + 1, m + 1))
        b = np.zeros(m + 1)
        for j in range(m):
            if j == m - 1:                        # no-slip wall
                A[j, j] = 1.0
                continue
            conv = rho * u[j] / dx
            A[j, j] += conv
            b[j] += conv * u[j]
            if j == 0:                            # symmetry: ghost u_{-1} = u_1
                hp = y[1] - y[0]
                A[j, 0] += 2 * mu / hp**2
                A[j, 1] += -2 * mu / hp**2
            else:
                cm, c0, cp_ = d2_coeffs(j)
                A[j, j - 1] -= mu * cm
                A[j, j] -= mu * c0
                A[j, j + 1] -= mu * cp_
                # transverse convection, central difference (v lagged)
                dyc = y[j + 1] - y[j - 1]
                A[j, j + 1] += rho * v[j] / dyc
                A[j, j - 1] -= rho * v[j] / dyc
            A[j, m] = 1.0                         # + dp/dx
        A[m, :m] = w                              # integral of u = flow
        b[m] = flow
        sol = np.linalg.solve(A, b)
        u_new, dpdx = sol[:m], sol[m]

        # ---------- continuity -> v ----------
        dudx = (u_new - u) / dx
        v_new = np.zeros(m)
        for j in range(1, m):
            v_new[j] = v_new[j - 1] - 0.5 * (dudx[j] + dudx[j - 1]) * (y[j] - y[j - 1])

        # ---------- energy ----------
        alpha = k / (rho * cp)
        A = np.zeros((m, m))
        b = np.zeros(m)
        for j in range(m):
            if j == m - 1:
                A[j, j] = 1.0
                b[j] = t_wall
                continue
            conv = u_new[j] / dx
            A[j, j] += conv
            b[j] += conv * T[j]
            if j == 0:
                hp = y[1] - y[0]
                A[j, 0] += 2 * alpha / hp**2
                A[j, 1] += -2 * alpha / hp**2
            else:
                cm, c0, cp_ = d2_coeffs(j)
                A[j, j - 1] -= alpha * cm
                A[j, j] -= alpha * c0
                A[j, j + 1] -= alpha * cp_
                dyc = y[j + 1] - y[j - 1]
                A[j, j + 1] += v_new[j] / dyc
                A[j, j - 1] -= v_new[j] / dyc
        T = np.linalg.solve(A, b)

        u, v = u_new, v_new
        x += dx
        p += dpdx * dx

        t_bulk = np.dot(w, u * T) / np.dot(w, u)
        # wall heat flux from a one-sided 2nd-order derivative on the last 3 nodes
        y0, y1, y2 = y[-1], y[-2], y[-3]
        d1, d2 = y0 - y1, y0 - y2
        dTdy = (T[-1] * (d1 + d2) / (d1 * d2) - T[-2] * d2 / (d1 * (d2 - d1))
                + T[-3] * d1 / (d2 * (d2 - d1)))
        q_wall = k * dTdy                         # into the fluid (T rises to the wall)
        nu = q_wall / (t_wall - t_bulk) * (2 * s) / k if t_wall > t_bulk + 1e-12 else np.nan

        xs.append(x); ps.append(p); tbs.append(t_bulk); nus.append(nu); ucs.append(u[0])

    t_bulk_out = tbs[-1]
    q = rho * cp * u_in * s * (t_bulk_out - t_in)   # whole gap, per unit depth
    return ChannelResult(np.array(xs), np.array(ps), np.array(tbs), np.array(nus),
                         np.array(ucs), float(q), float(-p), u_in, s, length)


def solve_for_dp(s: float, length: float, dp: float, **kw) -> ChannelResult:
    """Find the inlet velocity that gives pressure drop `dp` (secant on log u)."""
    props = kw.get("props") or AIR
    # initial guess from fully developed flow: dp = 12 mu U L / s^2
    u0 = dp * s**2 / (12 * props["mu"] * length)
    a, ra = np.log(u0), solve_channel(s, length, u0, **kw)
    b_ = np.log(u0 * 0.7)
    rb = solve_channel(s, length, np.exp(b_), **kw)
    fa, fb = np.log(ra.dp / dp), np.log(rb.dp / dp)
    for _ in range(30):
        if abs(fb) < 1e-4:
            return rb
        c = b_ - fb * (b_ - a) / (fb - fa)
        a, fa = b_, fb
        b_ = c
        rb = solve_channel(s, length, np.exp(b_), **kw)
        fb = np.log(rb.dp / dp)
    raise RuntimeError(f"no inlet velocity found for dp = {dp:g} Pa in a {s * 1e3:g} mm gap")


def heat_sink(spacings: np.ndarray, length: float, dp: float, width: float,
              t_in: float = 300.0, t_wall: float = 340.0, fin_t: float = 0.0,
              **kw) -> np.ndarray:
    """Heat removed per unit fin height [W/m] by a heat sink of base `width`.

    The number of gaps is width / (s + fin_t) (fins at wall temperature,
    i.e. fin efficiency 1 — the classic Bejan optimisation setting).
    """
    q = []
    for s in spacings:
        r = solve_for_dp(s, length, dp, t_in=t_in, t_wall=t_wall, **kw)
        q.append(r.q * width / (s + fin_t))
    return np.array(q)


def bejan_optimum(length: float, dp: float, props: dict | None = None) -> float:
    """Bejan & Sciubba (1992): S_opt = 2.726 L Be^(-1/4), Be = dp L^2 / (mu alpha)."""
    pr = props or AIR
    alpha = pr["k"] / (pr["rho"] * pr["cp"])
    be = dp * length**2 / (pr["mu"] * alpha)
    return 2.726 * length * be ** -0.25
