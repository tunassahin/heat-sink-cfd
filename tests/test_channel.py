import numpy as np
import pytest

import channel as ch

A = ch.AIR


@pytest.fixture(scope="module")
def long_channel():
    s, u = 0.004, 0.4
    dh = 2 * s
    re = A["rho"] * u * dh / A["mu"]
    r = ch.solve_channel(s, 0.15 * re * dh, u, n=60, steps=1500)
    return r, dh, re, u


def test_fully_developed_friction(long_channel):
    r, dh, re, u = long_channel
    dpdx = -(r.p[-1] - r.p[-2]) / (r.x[-1] - r.x[-2])
    f = dpdx * dh / (0.5 * A["rho"] * u**2)
    assert f * re == pytest.approx(96.0, rel=0.002)


def test_fully_developed_nusselt(long_channel):
    r, *_ = long_channel
    assert r.nu_local[-1] == pytest.approx(7.541, rel=0.003)


def test_centreline_velocity_and_entrance_length(long_channel):
    r, dh, re, u = long_channel
    assert r.u_centre[-1] == pytest.approx(1.5 * u, rel=1e-3)        # parabolic profile
    i = np.argmax(r.u_centre >= 0.99 * 1.5 * u)
    assert r.x[i] / (dh * re) == pytest.approx(0.011, rel=0.08)      # Shah & London


def test_energy_balance_and_bounds():
    r = ch.solve_channel(0.002, 0.05, 2.0, n=40, steps=600)
    assert 300.0 < r.t_bulk[-1] < 340.0
    assert np.all(np.diff(r.t_bulk) >= -1e-9)                        # air only heats up
    assert r.q > 0 and r.dp > 0


def test_pressure_drop_solver_hits_target():
    r = ch.solve_for_dp(0.0015, 0.05, 10.0, n=30, steps=400)
    assert r.dp == pytest.approx(10.0, rel=1e-3)


def test_optimum_exists_and_is_near_bejan():
    L, W, dp = 0.05, 0.05, 10.0
    s = np.array([0.8e-3, 1.7e-3, 4.0e-3])
    q = ch.heat_sink(s, L, dp, W, n=30, steps=400)
    assert q[1] > q[0] and q[1] > q[2]                               # interior maximum
    assert ch.bejan_optimum(L, dp) == pytest.approx(1.7e-3, rel=0.15)


@pytest.mark.parametrize("length,dp", [(0.05, 1000.0), (0.01, 50.0), (0.5, 1.0)])
def test_optimum_outside_the_default_sweep_is_still_found(length, dp):
    """These cases have their optimum below 0.6 mm or above 6 mm. The parabola used to be
    fitted at the end of the sweep and returned, e.g., a gap of -5.7 mm."""
    import design
    s, q, s_opt, q_opt = design.optimise(length, 0.05, dp, points=15, n=30, steps=300)
    assert s[0] < s_opt < s[-1]
    assert 1.0 < s_opt / ch.bejan_optimum(length, dp) < 1.5
    assert q_opt >= q.max()


def test_optimum_does_not_depend_on_the_sweep():
    """Until 26 December 2026 the parabola went through the coarse sweep only, and 27 points
    from 0.6 to 6 mm gave 1.47 mm where the peak is at 1.44 mm."""
    import design
    s = np.linspace(1.3e-3, 1.6e-3, 13)
    q = ch.heat_sink(s, 0.05, 20.0, 0.05, n=30, steps=300)
    peak = np.polynomial.Polynomial.fit(s, q, 4)
    x = np.linspace(s[0], s[-1], 3001)
    best = x[peak(x).argmax()]
    assert design.optimise(0.05, 0.05, 20.0, n=30, steps=300)[2] == pytest.approx(best, rel=0.004)
