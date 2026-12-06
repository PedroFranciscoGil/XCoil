"""The half-period surface grid, its Fourier basis and the straight-field-line angle of one magnetic surface.

A surface is given at the points of a :class:`Grid` in two angles ``(theta, phi)``: ``theta`` any poloidal angle and
``phi`` any toroidal angle of period ``2 pi / nfp``, with the surface's stellarator symmetry ``(theta, phi) ->
(-theta, -phi)``. The grid covers half a field period, ``phi_j = j pi / (nfp nphi)`` for ``j = 0 .. nphi``, at
``ntheta`` uniform ``theta``. An integrand invariant under stellarator symmetry integrates over the whole torus
exactly as the periodic trapezoid rule of the full period does, with the two end planes weighted 1 and the interior
planes 2.

On a flux surface the straight-field-line angle ``theta* = theta + lambda`` makes the field lines straight:
``B^theta (1 + lambda_theta) + B^phi lambda_phi = iota B^phi``, a linear magnetic differential equation for the
periodic ``lambda`` (a sine series) and the constant ``iota``, solved by least squares on the grid
(:func:`iota_lambda`). :mod:`xcoil.post.boozer` builds the Boozer transform on it.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Grid:
    """theta, phi (S,) flattened plane-major; w (S,) weights, sum w f = the integral of f over the full torus
    theta, phi in [0, 2 pi)^2; nphi, ntheta, nfp static (part of the compiled programs' structure). ``half``:
    the grid covers half a field period in ``nphi`` intervals (:func:`half_grid`); otherwise ``nphi`` points cover a
    whole period."""

    def __init__(self, theta, phi, w, nphi, ntheta, nfp, half=False):
        self.theta, self.phi, self.w = theta, phi, w
        self.nphi, self.ntheta, self.nfp, self.half = int(nphi), int(ntheta), int(nfp), bool(half)

    @property
    def per_period(self):
        """Points along ``phi`` per field period."""
        return 2 * self.nphi if self.half else self.nphi


jax.tree_util.register_pytree_node(
    Grid, lambda g: ((g.theta, g.phi, g.w), (g.nphi, g.ntheta, g.nfp, g.half)),
    lambda a, c: Grid(*c, *a))


def half_grid(nfp, ntheta, nphi):
    """The :class:`Grid` of ``ntheta`` uniform ``theta`` on the planes ``phi_j = j pi / (nfp nphi)``, ``j = 0 .. nphi``,
    with the trapezoid weights of the half period (end planes 1, interior planes 2) scaled to the full torus."""
    th = 2 * np.pi * np.arange(ntheta) / ntheta
    ph = np.pi / nfp * np.arange(nphi + 1) / nphi
    c = np.full(nphi + 1, 2.0)
    c[0] = c[-1] = 1.0
    dth, dph = 2 * np.pi / ntheta, np.pi / (nfp * nphi)
    P, T = np.meshgrid(ph, th, indexing="ij")
    W = (nfp * dph * dth) * np.broadcast_to(c[:, None], P.shape)
    return Grid(jnp.asarray(T.ravel()), jnp.asarray(P.ravel()), jnp.asarray(W.ravel()), int(nphi), int(ntheta), int(nfp),
                half=True)


def grid_for(nfp, mpol, ntor):
    """The :func:`half_grid` that resolves a surface with ``mpol`` x ``ntor`` modes: ``4 mpol + 8`` points in
    ``theta`` and ``ntor + 6`` intervals over the half period, both rounded up to powers of two (at least 64 and
    16)."""
    ntheta = max(64, 1 << math.ceil(math.log2(4 * mpol + 8)))
    nphi = max(16, 1 << math.ceil(math.log2(ntor + 6)))
    return half_grid(nfp, ntheta, nphi)


class Basis(NamedTuple):
    """cos and sin of a = m theta - n nfp phi at the grid points (S, K) and the mode numbers (K,)."""
    cos: jnp.ndarray
    sin: jnp.ndarray
    m: jnp.ndarray
    nn: jnp.ndarray      # n * nfp
    phi: jnp.ndarray     # (S,)


def basis(grid, xm, xn):
    """The :class:`Basis` of the modes ``(xm, xn)`` (``xn`` in units of nfp) at the grid's points."""
    m = jnp.asarray(np.asarray(xm, float))
    nn = jnp.asarray(np.asarray(xn, float) * grid.nfp)
    a = grid.theta[:, None] * m[None, :] - grid.phi[:, None] * nn[None, :]
    return Basis(jnp.cos(a), jnp.sin(a), m, nn, grid.phi)


def modes(mpol, ntor):
    """The stellarator-symmetric mode list ``(xm, xn)``: ``m = 0`` with ``n = 0 .. ntor``, ``m = 1 .. mpol`` with
    ``n = -ntor .. ntor`` (``n`` in units of nfp)."""
    xm = [0] * (ntor + 1) + [m for m in range(1, mpol + 1) for _ in range(-ntor, ntor + 1)]
    xn = list(range(ntor + 1)) + [n for _ in range(1, mpol + 1) for n in range(-ntor, ntor + 1)]
    return np.asarray(xm), np.asarray(xn)


def add_diag(H, v):
    """H + diag(v) without a dense identity (XLA constant-folds a large jnp.eye for minutes at 48 modes)."""
    i = jnp.arange(H.shape[0])
    return H.at[i, i].add(v)


def contravariant(B, xt, xp):
    """B^theta, B^phi of the tangential part of B on the surface (solve with the 2 x 2 metric)."""
    gtt, gtp, gpp = jnp.sum(xt * xt, -1), jnp.sum(xt * xp, -1), jnp.sum(xp * xp, -1)
    bt, bp = jnp.sum(B * xt, -1), jnp.sum(B * xp, -1)
    det = gtt * gpp - gtp * gtp
    return (gpp * bt - gtp * bp) / det, (gtt * bp - gtp * bt) / det


def iota_lambda(bs_, grid, Bt, Bp, nN, reg=1e-13):
    """(iota, lambda_theta (S,), the relative residual of the magnetic differential equation, lambda). lambda has the
    sine modes of the surface basis except (0, 0)."""
    keep = jnp.where((bs_.m == 0) & (bs_.nn == 0), 0.0, 1.0)   # the (0, 0) sine is zero: its column is masked
    C = bs_.cos
    m, nn = bs_.m, bs_.nn
    sw = jnp.sqrt(grid.w * nN) / jnp.sqrt(jnp.mean(Bt * Bt + Bp * Bp))
    A = jnp.concatenate([(Bt[:, None] * m[None] - Bp[:, None] * nn[None]) * C * keep[None], -Bp[:, None]], 1)
    A = A * sw[:, None]
    b = -Bt * sw
    H = A.T @ A
    H = add_diag(H, reg * jnp.max(jnp.diagonal(H)) + jnp.concatenate([1.0 - keep, jnp.zeros(1)]))
    sol = jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(H), True), A.T @ b)
    lam, iota = sol[:-1] * keep, sol[-1]
    res = jnp.linalg.norm(A @ sol - b) / jnp.linalg.norm(b)
    lam_t = C @ (lam * m)
    return iota, lam_t, res, lam


def project(bs_, grid, y, sine):
    """The coefficients of y (S,) on the basis's cos (or sin) modes by weighted projection. The half-period grid
    with its trapezoid weights resolves every product of two basis functions, so the basis is orthogonal and the
    projection equals the least-squares fit. The sine of the (0, 0) mode is zero and gets 0."""
    M = bs_.sin if sine else bs_.cos
    num = (grid.w * y) @ M
    den = grid.w @ (M * M)
    return jnp.where(den > 1e-300, num / jnp.where(den > 1e-300, den, 1.0), 0.0)
