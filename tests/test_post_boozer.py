"""The surface post-processing (xcoil.post): the half-period grid and its projections, the straight-field-line fit,
and the Boozer transform on fields of a circular torus whose answers are known in closed form. The harmonics kept
(``nb = 4``) stay below the grid's resolution in ``phi`` (6 intervals of half a period resolve ``|n| < 12``): a
harmonic at ``n = 12`` would alias ``n = 0``."""
import jax.numpy as jnp
import numpy as np

from xcoil.post import boozer as bz
from xcoil.post import surface as sf

R0, A, G0 = 1.0, 0.2, 1.3
NFP = 2


def _torus(grid, iota0):
    """The circular torus at the grid's points with the field ``B = (G0 / R^2) (iota0 x_theta + x_phi)``: tangent
    to the torus, ``B . x_phi = G0``, ``B^theta / B^phi = iota0`` everywhere, so the angles are straight-field-line
    angles and the transform is ``iota0``."""
    th, ph = np.asarray(grid.theta), np.asarray(grid.phi)
    R = R0 + A * np.cos(th)
    xt = np.stack([-A * np.sin(th) * np.cos(ph), -A * np.sin(th) * np.sin(ph), A * np.cos(th)], -1)
    xp = np.stack([-R * np.sin(ph), R * np.cos(ph), np.zeros_like(R)], -1)
    B = (G0 / R ** 2)[:, None] * (iota0 * xt + xp)
    return jnp.asarray(B), jnp.asarray(xt), jnp.asarray(xp)


def test_half_grid_integrates_and_projects():
    grid = sf.half_grid(NFP, 32, 6)
    w, th, ph = np.asarray(grid.w), np.asarray(grid.theta), np.asarray(grid.phi)
    assert grid.half and grid.per_period == 12
    np.testing.assert_allclose(w.sum(), 4.0 * np.pi ** 2, rtol=1e-13)
    np.testing.assert_allclose((w * np.cos(th - NFP * ph) ** 2).sum(), 2.0 * np.pi ** 2, rtol=1e-12)
    xm, xn = sf.modes(3, 2)
    assert len(xm) == len(xn) == 3 + 3 * 5 and xm[0] == 0 and xn[0] == 0
    bs = sf.basis(grid, xm, xn)
    y = 0.3 + 0.2 * np.cos(th) - 0.1 * np.cos(2 * th - NFP * ph)
    c = np.asarray(sf.project(bs, grid, jnp.asarray(y), False))
    want = np.zeros(len(xm))
    for (m, n), v in (((0, 0), 0.3), ((1, 0), 0.2), ((2, 1), -0.1)):
        want[np.flatnonzero((xm == m) & (xn == n))[0]] = v
    np.testing.assert_allclose(c, want, atol=1e-13)
    s = np.asarray(sf.project(bs, grid, jnp.asarray(0.4 * np.sin(th - NFP * ph)), True))
    k = np.flatnonzero((xm == 1) & (xn == 1))[0]
    np.testing.assert_allclose(s[k], 0.4, atol=1e-13)
    assert s[0] == 0.0 and np.abs(np.delete(s, k)).max() < 1e-13


def test_contravariant_components():
    grid = sf.half_grid(NFP, 16, 4)
    B, xt, xp = _torus(grid, 0.37)
    Bt, Bp = sf.contravariant(B, xt, xp)
    R = R0 + A * np.cos(np.asarray(grid.theta))
    np.testing.assert_allclose(np.asarray(Bp), G0 / R ** 2, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(Bt), 0.37 * G0 / R ** 2, rtol=1e-12)


def test_transform_of_a_sheared_torus_field():
    """``iota``, ``G`` and ``I`` in closed form, the covariant components constant in Boozer angles, the Jacobian of
    the angle map with mean one, and no symmetry breaking for an axisymmetric field."""
    iota0 = 0.37
    grid = sf.half_grid(NFP, 64, 6)
    bs = sf.basis(grid, *sf.modes(14, 2))
    out = bz.transform(bs, grid, *_torus(grid, iota0), NFP, 0, mb=12, nb=4)
    I_exact = iota0 * G0 * A ** 2 * R0 / (R0 ** 2 - A ** 2) ** 1.5
    np.testing.assert_allclose(float(out["iota"]), iota0, rtol=1e-9)
    np.testing.assert_allclose(float(out["G"]), G0, rtol=1e-12)
    np.testing.assert_allclose(float(out["I"]), I_exact, rtol=1e-10)
    assert float(out["lam_res"]) < 1e-8 and bool(out["valid"])
    np.testing.assert_allclose(float(out["jac_int"]), 1.0, rtol=1e-10)
    assert float(out["cov_theta"]) < 1e-8 and float(out["cov_phi"]) < 1e-8
    assert abs(float(out["qs_res"])) < 1e-9 and float(out["qs_N_sign"]) == 0.0
    assert float(jnp.sum(out["qs_vec"] ** 2)) < 1e-9
    nb = (out["Bmn"].shape[1] - 1) // 2
    off = np.delete(np.asarray(out["Bmn"]), nb, axis=1)
    assert np.abs(off).max() < 1e-10                       # only n = 0 harmonics


def test_spectrum_of_a_toroidal_field():
    """A purely toroidal field ``G0 / R`` on the circular torus: the angles are Boozer angles already and the
    harmonics of ``1 / (R0 + a cos theta)`` are ``2 (-rho)^m / sqrt(R0^2 - a^2)``, ``rho = (R0 - sqrt(R0^2 - a^2)) /
    a``, with half of it for ``m = 0``."""
    grid = sf.half_grid(NFP, 64, 6)
    bs = sf.basis(grid, *sf.modes(14, 2))
    out = bz.transform(bs, grid, *_torus(grid, 0.0), NFP, 0, mb=12, nb=4)
    root = np.sqrt(R0 ** 2 - A ** 2)
    rho = (R0 - root) / A
    m = np.arange(9)
    want = G0 * 2.0 * (-rho) ** m / root
    want[0] *= 0.5
    nb = (out["Bmn"].shape[1] - 1) // 2
    np.testing.assert_allclose(np.asarray(out["Bmn"])[:9, nb], want, atol=1e-11)
    assert abs(float(out["iota"])) < 1e-9 and abs(float(out["I"])) < 1e-12
    np.testing.assert_allclose(np.asarray(out["thB"]), np.asarray(grid.theta), atol=1e-9)
    np.testing.assert_allclose(float(out["B00"]), G0 / root, rtol=1e-11)


def test_qs_split_and_vector():
    """The residual is the share of the mean of ``B^2`` outside ``n = s m``; the helical sign is the one that leaves
    less; the vector's squared norm is the residual."""
    mb = nb = 3
    for sign in (1, -1):
        Bmn = np.zeros((mb + 1, 2 * nb + 1))
        Bmn[0, nb], Bmn[1, nb + sign], Bmn[2, nb] = 1.0, 0.1, 0.01
        tot = 1.0 + 0.5 * 0.1 ** 2 + 0.5 * 0.01 ** 2
        r, s = bz.qs_split(jnp.asarray(Bmn), tot, 1)
        np.testing.assert_allclose(float(r), 0.5 * 0.01 ** 2 / tot, rtol=1e-10)
        assert float(s) == float(sign)
        v = bz.qs_vector(jnp.asarray(Bmn), tot, 1, float(sign))
        np.testing.assert_allclose(float(jnp.sum(v * v)), float(r), rtol=1e-10)
        r0, s0 = bz.qs_split(jnp.asarray(Bmn), tot, 0)
        np.testing.assert_allclose(float(r0), 0.5 * 0.1 ** 2 / tot, rtol=1e-10)
        assert float(s0) == 0.0
