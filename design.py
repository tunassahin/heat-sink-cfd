"""
Heat-sink fin spacing: find the gap that removes the most heat.

For a plate-fin heat sink of flow length L and base width W, cooled by a fan
that supplies a pressure difference dp, sweep the fin gap S, solve the
developing flow and heat transfer in one gap with the CFD marcher in
channel.py, and multiply by the number of gaps that fit in W.

Too narrow: the air can barely get through, so little heat leaves.
Too wide: the air is fast, but most of it never touches a fin.
In between there is an optimum, which we compare with Bejan & Sciubba (1992).

    python design.py                          # L = 50 mm, W = 50 mm, dp = 5, 10, 20 Pa
    python design.py --length 80 --width 60 --dp 15 --t-wall 350
"""

from __future__ import annotations

import argparse

import numpy as np

import channel as ch


def optimise(length: float, width: float, dp: float, s_min: float = 0.6e-3,
             s_max: float = 6e-3, points: int = 27, **kw):
    """Sweep the gap and return (spacings, heat [W per m of fin height], s_opt, q_opt).

    If the best gap sits at an end of the sweep, the optimum is outside it: the sweep
    is then repeated around the Bejan & Sciubba estimate, from half to three times
    that gap. A fit through the end points would extrapolate to nonsense.
    """
    s = np.linspace(s_min, s_max, points)
    q = ch.heat_sink(s, length, dp, width, **kw)
    if q.argmax() in (0, len(q) - 1):
        sb = ch.bejan_optimum(length, dp)
        s = np.linspace(0.5 * sb, 3.0 * sb, points)
        q = ch.heat_sink(s, length, dp, width, **kw)
        if q.argmax() in (0, len(q) - 1):
            raise ValueError(f"no optimum between {s[0] * 1e3:.3g} and {s[-1] * 1e3:.3g} mm")
    # Sweep once more between the neighbours of the best point. One parabola through the
    # coarse points misses the peak by up to 2 %, because the curve falls faster on the
    # narrow side than on the wide one.
    i = int(q.argmax())
    fine = np.linspace(s[i - 1], s[i + 1], 9)
    qf = ch.heat_sink(fine, length, dp, width, **kw)
    j = min(max(int(qf.argmax()), 1), len(fine) - 2)
    a, b, c = qf[j - 1], qf[j], qf[j + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c)       # parabolic peak refinement
    s_opt = fine[j] + shift * (fine[1] - fine[0])
    q_opt = b - 0.25 * (a - c) * shift
    return s, q, float(s_opt), float(q_opt)


def validation_run():
    """Long channel at Re_Dh ~ 200: local f Re and Nu must approach 96 and 7.54."""
    a = ch.AIR
    s, u = 0.004, 0.4
    dh = 2 * s
    re = a["rho"] * u * dh / a["mu"]
    r = ch.solve_channel(s, 0.15 * re * dh, u, n=60, steps=1500)
    dpdx = -np.diff(r.p) / np.diff(r.x)
    fre = dpdx * dh / (0.5 * a["rho"] * u**2) * re
    xplus = r.x[1:] / (dh * re)
    return xplus, fre, r.nu_local[1:], re


def plot(curves, length, width, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for dp, (s, q, s_opt, q_opt) in curves.items():
        line, = ax1.plot(s * 1e3, q / 1e3, lw=2, label=f"Δp = {dp:g} Pa")
        ax1.plot(s_opt * 1e3, q_opt / 1e3, "o", color=line.get_color())
        sb = ch.bejan_optimum(length, dp)
        ax1.axvline(sb * 1e3, color=line.get_color(), ls=":", lw=1)
    ax1.set_xlabel("fin gap S [mm]")
    ax1.set_ylabel("heat removed [kW per m of fin height]")
    ax1.set_title(f"Heat sink {length*1e3:g} × {width*1e3:g} mm, fins at 340 K, air in at 300 K\n"
                  "● CFD optimum   ⋯ Bejan & Sciubba (1992) estimate", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend()

    xp, fre, nu, re = validation_run()
    ax2.semilogx(xp, fre, lw=2, label="f·Re (CFD)")
    ax2.semilogx(xp, nu * 10, lw=2, label="Nu × 10 (CFD)")
    ax2.axhline(96, color="C0", ls="--", lw=1)
    ax2.axhline(75.41, color="C1", ls="--", lw=1)
    ax2.text(xp[-1], 97, "96 (exact)", ha="right", va="bottom", fontsize=9, color="C0")
    ax2.text(xp[-1], 73.5, "7.541 (exact)", ha="right", va="top", fontsize=9, color="C1")
    ax2.set_ylim(0, 300)
    ax2.set_xlabel("x / (D_h Re)")
    ax2.set_title(f"Validation: developing flow between plates, Re_Dh = {re:.0f}", fontsize=10)
    ax2.grid(alpha=0.3, which="both")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--length", type=float, default=50, help="flow length L [mm]")
    ap.add_argument("--width", type=float, default=50, help="base width W [mm]")
    ap.add_argument("--dp", type=float, nargs="+", default=[5, 10, 20], help="fan pressure [Pa]")
    ap.add_argument("--t-in", type=float, default=300.0, help="air inlet temperature [K]")
    ap.add_argument("--t-wall", type=float, default=340.0, help="fin temperature [K]")
    ap.add_argument("--out", default="docs/heat_sink.png")
    a = ap.parse_args()

    L, W = a.length / 1e3, a.width / 1e3
    curves = {}
    print(f"heat sink L = {a.length:g} mm, W = {a.width:g} mm, "
          f"T_in = {a.t_in:g} K, T_fin = {a.t_wall:g} K")
    print(f"{'dp [Pa]':>8} {'S_opt CFD':>10} {'S Bejan':>9} {'fins':>5} {'Q [W/m]':>9} {'loss @ Bejan S':>15}")
    for dp in a.dp:
        s, q, s_opt, q_opt = optimise(L, W, dp, t_in=a.t_in, t_wall=a.t_wall, n=50, steps=900)
        sb = ch.bejan_optimum(L, dp)
        qb = ch.heat_sink(np.array([sb]), L, dp, W, t_in=a.t_in, t_wall=a.t_wall, n=50, steps=900)[0]
        curves[dp] = (s, q, s_opt, q_opt)
        print(f"{dp:8.1f} {s_opt*1e3:8.2f} mm {sb*1e3:7.2f} mm {W/s_opt:5.0f} "
              f"{q_opt:9.0f} {100*(1-qb/q_opt):13.1f} %")
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    plot(curves, L, W, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
