r"""The Boozer transform of one magnetic surface from ``B`` and the tangents at its grid points.

On a flux surface of an equilibrium ``J . grad psi = 0``, so the tangential covariant form of the field is closed:
``B . x_theta = I + d_theta w~`` and ``B . x_phi = G + d_phi w~``, with ``G``, ``I`` its means (:func:`potential`).
With the straight-field-line angle ``theta* = theta + lambda`` (:func:`xcoil.post.surface.iota_lambda`) the Boozer
angles are ``theta_B = theta* + iota nu``, ``phi_B = phi + nu`` with

    nu = (w~ - I lambda) / (G + iota I),

booz_xform's formula. On a flux surface of a vacuum field ``I = 0`` and ``nu = w~ / G``. The covariant checks are
``B_thetaB = I`` and ``B_phiB = G``.

``|B|`` in Boozer angles is the quadrature of ``|B| exp(i (m theta_B - n nfp phi_B))`` times the Jacobian of the map
``(theta, phi) -> (theta_B, phi_B)`` on the uniform half-period grid (booz_xform's method), one matmul of two
exponential tables. Every step has a fixed cost, so the transform vmaps over surfaces.
"""
from __future__ import annotations

import jax.numpy as jnp

from . import surface as pr

#: |B|_mn kept for m <= MB, |n| <= NB (n in units of nfp).
MB, NB = 16, 16


def potential(bs_, grid, bt, bp):
    """``(c, G, I)``: the sine coefficients ``c`` of ``w~`` on the basis, and ``G``, ``I``, from the covariant
    components ``bt = B . x_theta``, ``bp = B . x_phi``: ``bt = I + sum m c cos(a)``, ``bp = G - sum nn c cos(a)``
    with ``a = m theta - nn phi``, ``c`` from both by least squares mode by mode, ``c = (m beta - nn gamma) / (m^2 +
    nn^2)``, ``beta`` and ``gamma`` the cosine projections of ``bt`` and ``bp``."""
    W = jnp.sum(grid.w)
    G = jnp.sum(grid.w * bp) / W
    I = jnp.sum(grid.w * bt) / W  # noqa: E741
    beta = pr.project(bs_, grid, bt, False)
    gam = pr.project(bs_, grid, bp, False)
    m, nn = bs_.m, bs_.nn
    den = m * m + nn * nn
    c = jnp.where(den > 0, (m * beta - nn * gam) / jnp.where(den > 0, den, 1.0), 0.0)
    return c, G, I


def tables(thB, phB, nfp, mb=None, nb=None):
    """exp(i m theta_B) (S, mb + 1) and exp(-i n nfp phi_B) (S, 2 nb + 1), n = -nb .. nb."""
    mb, nb = MB if mb is None else mb, NB if nb is None else nb
    m = jnp.arange(mb + 1, dtype=thB.dtype)
    n = jnp.arange(-nb, nb + 1, dtype=thB.dtype)
    return jnp.exp(1j * thB[:, None] * m[None]), jnp.exp(-1j * float(nfp) * phB[:, None] * n[None])


def spectrum(E, F, f, W, sine=False):
    """Coefficients (mb + 1, 2 nb + 1) of sum over the grid of f exp(i (m theta_B - n nfp phi_B)) (f carries the
    weights and the Jacobian): cosine coefficients (sine=False) of an even function, or sine coefficients of an odd
    one, in the convention sum c cos(m theta_B - n nfp phi_B) over m = 0, n >= 0 and m >= 1, all n. The entries of
    m = 0, n < 0 duplicate n > 0 and are set to zero; (0, 0) is the mean."""
    Z = jnp.einsum("sm,sn->mn", E * f[:, None], F)
    nb = (F.shape[1] - 1) // 2
    n = jnp.arange(-nb, nb + 1)
    c = (2.0 / W) * (jnp.imag(Z) if sine else jnp.real(Z))
    row0 = jnp.where(n < 0, 0.0, jnp.where(n == 0, 0.0 if sine else 0.5, 1.0)) * c[0]
    return c.at[0].set(row0)


def qs_split(Bmn, tot, helicity):
    """(residual, N sign) of |B|_mn (mb + 1, 2 nb + 1): the fraction of the Boozer-measure mean of B^2 outside the
    quasi-symmetric harmonics n = s m (s = 0 for QA; s = +1 or -1 for QH, whichever leaves less), with tot the mean
    of B^2 itself, so the residual counts every breaking harmonic, also those beyond the kept modes."""
    mb, nb = Bmn.shape[0] - 1, (Bmn.shape[1] - 1) // 2
    m = jnp.arange(mb + 1)[:, None]
    n = jnp.arange(-nb, nb + 1)[None, :]
    c = jnp.where((m == 0) & (n == 0), 1.0, 0.5)

    def resid(s):
        return 1.0 - jnp.sum(jnp.where(n == s * m, c * Bmn * Bmn, 0.0)) / tot

    r0, rp, rm = resid(0), resid(1), resid(-1)
    qh = jnp.asarray(helicity) != 0
    return jnp.where(qh, jnp.minimum(rp, rm), r0), jnp.where(qh, jnp.where(rp <= rm, 1.0, -1.0), 0.0)


def qs_vector(Bmn, tot, helicity, sign=1.0):
    """The symmetry-breaking harmonics of ``|B|_mn`` as a residual vector whose squared norm is
    :func:`qs_split`'s residual less the part beyond the kept modes: ``sqrt(c_mn / tot) B_mn`` outside ``n = s m``
    (``s = 0`` QA, ``s = sign`` QH), zero on the symmetric harmonics: the least-squares form of the Boozer
    quasi-symmetry objective."""
    mb, nb = Bmn.shape[0] - 1, (Bmn.shape[1] - 1) // 2
    m = jnp.arange(mb + 1)[:, None]
    n = jnp.arange(-nb, nb + 1)[None, :]
    c = jnp.where((m == 0) & (n == 0), 1.0, 0.5)
    s = jnp.where(jnp.asarray(helicity) != 0, sign, 0.0)
    return jnp.ravel(jnp.where(n == s * m, 0.0, jnp.sqrt(c / tot) * Bmn))


def two_term_parts(B, grad_modB, direction, gpsi, sigma):
    """The two derivatives of ``|B|`` that the two-term quasi-symmetry residual combines, at the points of a
    surface: ``T1 = (B x grad psi) . grad|B|`` and ``T2 = B . grad|B|``. ``grad psi = sigma gpsi direction``, with
    ``direction`` (S, 3) the unit vector across the surface, ``gpsi`` (S,) the size of the gradient of the toroidal
    flux over ``2 pi`` and ``sigma`` its sign; ``grad_modB`` (S, 3) is the gradient of ``|B|``."""
    T1 = sigma * gpsi * jnp.sum(jnp.cross(B, direction) * grad_modB, -1)
    T2 = jnp.sum(B * grad_modB, -1)
    return T1, T2


def two_term(T1, T2, iota, G, I, M, N):  # noqa: E741
    """The two-term quasi-symmetry residual at the points of a surface,

        f = (M iota - N) (B x grad psi) . grad|B| - (M G + N I) B . grad|B|,

    from :func:`two_term_parts`'s ``T1`` and ``T2``, the rotational transform and the covariant constants ``G`` and
    ``I`` (the means of ``B . x_phi`` and ``B . x_theta``). It vanishes where ``|B|`` depends on the Boozer angles
    through ``M theta_B - N phi_B`` alone: ``(M, N) = (1, 0)`` is quasi-axisymmetry, ``(1, +-nfp)`` quasi-helical
    symmetry. The term with ``I`` is that of a surface with a net toroidal current inside."""
    return (M * iota - N) * T1 - (M * G + N * I) * T2


def two_term_measures(f, weight, modB, B0):
    """Three measures of the two-term residual ``f`` (S,) with the flux-surface average's ``weight`` (S,)
    (``dA / |grad psi|`` per point): its rms over the surface in units of ``B0^3``; the vector of its point values
    whose squared norm is that rms squared; and the vector ``sqrt(weight / sum weight) f / |B|^3``, whose squared
    norm is the flux-surface average of ``f^2 / |B|^6`` (the surface's share of a quasi-symmetry ratio residual)."""
    total = jnp.sum(weight)
    scale = jnp.sqrt(weight / total)
    return jnp.sqrt(jnp.sum(weight * (f * f)) / total) / B0 ** 3, scale * f / B0 ** 3, scale * f / modB ** 3


def transform(bs_, grid, B, xt, xp, nfp, helicity, mb=None, nb=None, reg=None, fit=None):
    """The Boozer transform of one surface from ``B`` and the tangents at the grid points of the surface basis
    ``bs_``, which also carries ``lambda`` and ``w~``. Returns a dict: ``Bmn`` (mb + 1, 2 nb + 1), ``valid`` (the angle
    map is monotonic), the Boozer angles ``thB``, ``phB`` and the Jacobian ``J`` (S,), ``iota``, ``G``, ``I``, the
    residual of the magnetic differential equation ``lam_res``, the QS split and the covariant checks. ``reg``: the
    ridge of the straight-field-line fit, a fraction of its matrix's largest diagonal entry, for a surface the field
    crosses; default :func:`xcoil.post.surface.iota_lambda`'s own. ``fit``: a function ``(bs_, grid, Bt, Bp, nN) ->
    (iota, lambda_theta, residual, lambda)`` in place of :func:`xcoil.post.surface.iota_lambda` (a caller's own
    solver of the same fit); the dict then has ``lam_t`` too."""
    bt, bp = jnp.sum(B * xt, -1), jnp.sum(B * xp, -1)
    c, G, I = potential(bs_, grid, bt, bp)  # noqa: E741
    Bt, Bp = pr.contravariant(B, xt, xp)
    nN = jnp.linalg.norm(jnp.cross(xp, xt), axis=-1)
    if fit is None:
        iota, _, res, lam = pr.iota_lambda(bs_, grid, Bt, Bp, nN, **({} if reg is None else dict(reg=reg)))
    else:
        iota, _, res, lam = fit(bs_, grid, Bt, Bp, nN)
    m, nn = bs_.m, bs_.nn
    lv, lt, lp = bs_.sin @ lam, bs_.cos @ (lam * m), -(bs_.cos @ (lam * nn))
    wv, wt, wp = bs_.sin @ c, bs_.cos @ (c * m), -(bs_.cos @ (c * nn))
    den = G + iota * I
    nv, nt, npp = (wv - I * lv) / den, (wt - I * lt) / den, (wp - I * lp) / den
    a11, a12 = 1.0 + lt + iota * nt, lp + iota * npp       # d theta_B / d theta, d theta_B / d phi
    a21, a22 = nt, 1.0 + npp                                # d phi_B / d theta, d phi_B / d phi
    J = a11 * a22 - a12 * a21
    thB, phB = grid.theta + lv + iota * nv, grid.phi + nv
    Bm = jnp.linalg.norm(B, axis=-1)
    E, F = tables(thB, phB, nfp, mb, nb)
    W = jnp.sum(grid.w)
    wJ = grid.w * J
    Bmn = spectrum(E, F, wJ * Bm, W)
    tot = jnp.sum(wJ * Bm * Bm) / jnp.sum(wJ)
    qs, s = qs_split(Bmn, tot, helicity)
    qs_vec = qs_vector(Bmn, tot, helicity, jnp.where(s == 0, 1.0, s))
    BthB = (bt * a22 - bp * a21) / J                        # covariant components in Boozer angles
    BphB = (bp * a11 - bt * a12) / J

    def rms(f):
        return jnp.sqrt(jnp.sum(wJ * f * f) / jnp.sum(wJ))
    out = dict(Bmn=Bmn, valid=jnp.min(J) > 0, thB=thB, phB=phB, J=J, E=E, F=F, iota=iota, G=G, I=I, lam_res=res,
               qs_res=qs, qs_vec=qs_vec, qs_N_sign=s, B2_mean=tot, B00=Bmn[0, Bmn.shape[1] // 2],
               cov_theta=rms(BthB - I) / jnp.abs(G), cov_phi=rms(BphB - G) / jnp.abs(G),
               jac_int=jnp.sum(wJ) / W, jac_min=jnp.min(J), nu_max=jnp.max(jnp.abs(nv)), lam_max=jnp.max(jnp.abs(lv)))
    if fit is not None:
        out["lam_t"] = lt
    return out
