# -*- coding: utf-8 -*-
"""
vector_rt.py
------------
Plane-parallel vector (Stokes I,Q,U) radiative transfer solver for a pure
Rayleigh (molecular) scattering atmosphere, using successive orders of
scattering (SOS) with azimuthal Fourier decomposition (m = 0, 1, 2).

The solver is a clean-room implementation of the publicly documented
vector Rayleigh RT formulation (Chandrasekhar 1960; Hansen & Travis 1974;
de Haan et al. 1987; Ahmad & Fraser 1982).  It is used to rebuild a
spectrally-resolved Rayleigh LUT from physics (Route B) after the original
He(2006) MATLAB model source was confirmed unavailable.

Conventions (verified against Rayleigh.dat):
  * optical depth tau measured downward from TOA (tau=0) to bottom;
  * mu = cos(theta), positive for upward (outgoing) directions;
  * solar beam direction is (-mu_s, phi=0), mu_s = cos(solar zenith);
  * Stokes vector in the local meridian plane, Q = I_par - I_perp with
    "par" along e_theta; V = 0 for Rayleigh scattering;
  * Fourier decomposition:  I(phi) = c0 + c1*cos(phi) + c2*cos(2*phi),
    Q(phi) = c0 + c1*cos(phi) + c2*cos(2*phi),
    U(phi) = c1*sin(phi) + c2*sin(2*phi)   (sun at phi=0);
  * scattering angle: cos(Theta) = -mu_s*mu_v + sin(theta_s)*sin(theta_v)*cos(phi)
  * normalized radiance coefficient returned: coef = I / F0, where F0 is the
    solar irradiance normal to the beam (so Lr = F0 * coef).

The bottom boundary is a black surface (zero upward diffuse radiance), which
is the definition used by the Rayleigh-only LUT.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "rayleigh_phase_matrix",
    "solve_rayleigh_fourier",
    "reconstruct_stokes",
]


def rayleigh_phase_matrix(cos_theta: np.ndarray, depol: float = 0.028255) -> np.ndarray:
    """Return the 3x3 Rayleigh phase matrix for Stokes (I,Q,U).

    Parameters
    ----------
    cos_theta : array_like
        Cosine of the scattering angle.
    depol : float
        Depolarization factor delta (0 for ideal Rayleigh).  The standard
        Chandrasekhar parameterisation with gamma = delta/(2-delta) is used.

    Returns
    -------
    P : ndarray, shape (..., 3, 3)
        Phase matrix elements in the plane-of-scattering basis.  It is
        normalised such that (1/4pi) * integral P11 dOmega = 1.
    """
    c = np.asarray(cos_theta, dtype=np.float64)
    gam = depol / (2.0 - depol)
    den = 1.0 + 2.0 * gam
    p11 = 0.75 * ((1.0 + 3.0 * gam) + (1.0 - gam) * c * c) / den
    p12 = 0.75 * (1.0 - gam) * (c * c - 1.0) / den
    p33 = 1.5 * (1.0 - gam) * c / den
    out = np.zeros(c.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = p11
    out[..., 0, 1] = p12
    out[..., 1, 0] = p12
    out[..., 1, 1] = p11
    out[..., 2, 2] = p33
    return out


def _rot_stokes(beta: np.ndarray) -> np.ndarray:
    """Stokes rotation matrix R(beta) for a reference-frame rotation."""
    b2 = 2.0 * beta
    cb, sb = np.cos(b2), np.sin(b2)
    z = np.zeros_like(cb)
    o = np.ones_like(cb)
    r = np.empty(cb.shape + (3, 3), dtype=np.float64)
    r[..., 0, 0] = o
    r[..., 0, 1] = z
    r[..., 0, 2] = z
    r[..., 1, 0] = z
    r[..., 1, 1] = cb
    r[..., 1, 2] = sb
    r[..., 2, 0] = z
    r[..., 2, 1] = -sb
    r[..., 2, 2] = cb
    return r


def _phase_matrix_azimuth(mu_out, mu_in, dphi, depol):
    """Phase matrix in meridian frames for outgoing/incoming zenith cosines
    and relative azimuth difference dphi (arrays broadcast together).

    Returns array (..., 3, 3).
    """
    mu = np.asarray(mu_out, dtype=np.float64)
    mup = np.asarray(mu_in, dtype=np.float64)
    dp = np.asarray(dphi, dtype=np.float64)
    shape = np.broadcast_shapes(mu.shape, mup.shape, dp.shape)
    mu = np.broadcast_to(mu, shape)
    mup = np.broadcast_to(mup, shape)
    dp = np.broadcast_to(dp, shape)

    s = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    sp = np.sqrt(np.maximum(1.0 - mup * mup, 0.0))
    cos_t = mu * mup + s * sp * np.cos(dp)
    cos_t = np.clip(cos_t, -1.0, 1.0)
    sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))

    # outgoing direction n at phi=0, incoming direction n' at phi'=-dphi
    nx, ny, nz = s, np.zeros_like(s), mu
    phip = -dp
    cpp, spp = np.cos(phip), np.sin(phip)
    npx, npy, npz = sp * cpp, sp * spp, mup

    # meridian bases
    et_x, et_y, et_z = mu, np.zeros_like(mu), -s            # e_theta(n)
    ef_x, ef_y, ef_z = np.zeros_like(mu), np.ones_like(mu), np.zeros_like(mu)  # e_phi(n)
    etp_x, etp_y, etp_z = mup * cpp, mup * spp, -sp          # e_theta(n')
    efp_x, efp_y, efp_z = -spp, cpp, np.zeros_like(mup)      # e_phi(n')

    # scattering-plane basis at n' : e1' = normalize(n - cosT n')
    w1x, w1y, w1z = nx - cos_t * npx, ny - cos_t * npy, nz - cos_t * npz
    w1n = np.sqrt(w1x * w1x + w1y * w1y + w1z * w1z)
    bad1 = w1n < 1e-12
    w1n = np.where(bad1, 1.0, w1n)
    e1px, e1py, e1pz = w1x / w1n, w1y / w1n, w1z / w1n
    # degenerate: keep meridian basis
    e1px = np.where(bad1, etp_x, e1px)
    e1py = np.where(bad1, etp_y, e1py)
    e1pz = np.where(bad1, etp_z, e1pz)
    # e2' = n' x e1'
    e2px = npy * e1pz - npz * e1py
    e2py = npz * e1px - npx * e1pz
    e2pz = npx * e1py - npy * e1px

    # rotation angle beta' from meridian frame at n' to scattering frame
    # beta = atan2( (e_theta x e1) . n' , e_theta . e1 )
    cx = etp_y * e1pz - etp_z * e1py
    cy = etp_z * e1px - etp_x * e1pz
    cz = etp_x * e1py - etp_y * e1px
    sin_bp = cx * npx + cy * npy + cz * npz
    cos_bp = etp_x * e1px + etp_y * e1py + etp_z * e1pz
    beta_p = np.arctan2(sin_bp, cos_bp)

    # scattering-plane basis at n : e1 = normalize(n' - cosT n)
    w2x, w2y, w2z = npx - cos_t * nx, npy - cos_t * ny, npz - cos_t * nz
    w2n = np.sqrt(w2x * w2x + w2y * w2y + w2z * w2z)
    bad2 = w2n < 1e-12
    w2n = np.where(bad2, 1.0, w2n)
    e1x, e1y, e1z = w2x / w2n, w2y / w2n, w2z / w2n
    e1x = np.where(bad2, et_x, e1x)
    e1y = np.where(bad2, et_y, e1y)
    e1z = np.where(bad2, et_z, e1z)
    e2x = ny * e1z - nz * e1y
    e2y = nz * e1x - nx * e1z
    e2z = nx * e1y - ny * e1x

    # rotation angle beta from scattering frame to meridian frame at n
    cx = e1y * et_z - e1z * et_y
    cy = e1z * et_x - e1x * et_z
    cz = e1x * et_y - e1y * et_x
    sin_b = cx * nx + cy * ny + cz * nz
    cos_b = e1x * et_x + e1y * et_y + e1z * et_z
    beta = np.arctan2(sin_b, cos_b)

    P = rayleigh_phase_matrix(cos_t, depol)
    R_out = _rot_stokes(beta)
    R_in = _rot_stokes(beta_p)
    # M = R_out @ P @ R_in
    M = np.einsum("...ij,...jk,...kl->...il", R_out, P, R_in)
    return M


def _fourier_phase_matrices(mu, mup, nphi=16, depol=0.028255):
    """Fourier components Z_m(mu, mup) = (1/2pi) int M(dphi) e^{-i m dphi} dphi
    for m = 0,1,2.  Returns complex array (3, Nmu, Nmu, 3, 3)."""
    dphi = 2.0 * np.pi * np.arange(nphi) / nphi
    mu = np.asarray(mu, dtype=np.float64)
    mup = np.asarray(mup, dtype=np.float64)
    M = _phase_matrix_azimuth(mu[:, None, None], mup[None, :, None], dphi[None, None, :], depol)
    # M shape (Nmu, Nmu, nphi, 3, 3)
    Z = np.empty((3, mu.size, mup.size, 3, 3), dtype=np.complex128)
    for m in range(3):
        w = np.exp(-1j * m * dphi)
        Z[m] = np.tensordot(M, w, axes=([2], [0])) / nphi
    return Z


def _gauss_legendre(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def solve_rayleigh_fourier(
    tau_total,
    mu_s,
    depol=0.028255,
    n_mu=24,
    n_tau=40,
    n_order=10,
    return_all_mu=False,
    tol=1e-7,
):
    """Solve vector Rayleigh RT for a homogeneous layer of optical depth
    `tau_total` with black surface.

    Parameters
    ----------
    tau_total : float
        Total vertical optical depth.
    mu_s : float
        Cosine of the solar zenith angle (0 < mu_s <= 1).
    depol : float
        Depolarization factor.
    n_mu : int
        Number of Gauss-Legendre nodes over [-1, 1] (even).
    n_tau : int
        Number of vertical layers.
    n_order : int
        Maximum number of scattering orders.
    return_all_mu : bool
        If True return coefficients on all Gauss nodes; else only mu>0.

    Returns
    -------
    dict with keys:
        'mu' : (N,) view zenith cosines (mu>0)
        'solz_cos' : mu_s
        'I' : (3, N) Fourier coefficients c0,c1,c2 of I/F0
        'Q' : (3, N) Fourier coefficients c0,c1,c2 of Q/F0
        'U' : (3, N) Fourier coefficients c1,c2 (c0=0) of U/F0 (sin series)
        'tau' : tau_total
    """
    tau_total = float(tau_total)
    mu_s = float(mu_s)
    if mu_s <= 0:
        raise ValueError("mu_s must be > 0")

    mu, w = _gauss_legendre(n_mu)
    # ensure symmetric nodes
    Z = _fourier_phase_matrices(mu, mu, nphi=16, depol=depol)  # (3, N, N, 3, 3)
    # direct-beam phase matrices: outgoing mu (nodes), incoming -mu_s
    Zd = _fourier_phase_matrices(mu, np.array([-mu_s]), nphi=16, depol=depol)[:, :, 0]  # (3,N,3,3)

    # vertical grid (layer boundaries and midpoints)
    edges = np.linspace(0.0, tau_total, n_tau + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    dz = np.diff(edges)  # thickness per layer

    up = mu > 0
    absmu = np.abs(mu)

    # precompute transfer factors per layer
    # for upward: factor exp(-dz/absmu) on mu>0; downward on mu<0
    E = np.exp(-dz[:, None] / absmu[None, :])            # (Ntau, Nmu)
    one_minus_E = 1.0 - E
    # geometric factor (1-E)*mu/... handled via source term S*(1-E)
    # For source constant in layer: I_top = I_bot*E + S*(1-E)

    # accumulate Stokes Fourier components at TOA for upward nodes
    I_acc = np.zeros((3, n_mu, 3), dtype=np.complex128)  # (mode, mu, stokes)
    field_prev = np.zeros((3, n_tau, n_mu, 3), dtype=np.complex128)  # at midpoints

    beam = np.exp(-mids / mu_s)  # direct beam attenuation at layer midpoints (Ntau,)

    for order in range(1, n_order + 1):
        # ---- source at layer midpoints ----
        S = np.zeros((3, n_tau, n_mu, 3), dtype=np.complex128)  # (mode, layer, mu, stokes)
        if order == 1:
            for m in range(3):
                # S_m = (1/4pi) * F0 * exp(-tau/mu_s) * Zd[m] . [1,0,0]
                # with F0 = 1
                S[m] = (1.0 / (4.0 * np.pi)) * beam[:, None, None] * Zd[m][None, :, 0, :]
        else:
            # S_m(μ_i) = (1/2) Σ_j w_j Z_m(i,j) V_m(μ_j)
            for m in range(3):
                Zmm = Z[m]  # (Nmu, Nmu, 3, 3)
                src = np.einsum("ijab,ljb->lia", Zmm, field_prev[m])
                S[m] = 0.5 * src * w[None, :, None]
        # ---- sweep vertical for each mode ----
        # fields at boundaries: F_b (n_tau+1, n_mu, 3)
        for m in range(3):
            # downward sweep (mu<0): boundary TOA = 0
            Fb = np.zeros((n_tau + 1, n_mu, 3), dtype=np.complex128)
            # downward directions: I_bottom = I_top*E + S*(1-E)
            down_idx = ~up
            for l in range(n_tau):
                Fb[l + 1, down_idx, :] = Fb[l, down_idx, :] * E[l, down_idx, None] \
                    + S[m, l, down_idx, :] * one_minus_E[l, down_idx, None]
            # upward sweep: boundary bottom = 0 (black surface)
            for l in range(n_tau - 1, -1, -1):
                Fb[l, up, :] = Fb[l + 1, up, :] * E[l, up, None] \
                    + S[m, l, up, :] * one_minus_E[l, up, None]
            if order == 1:
                I_acc[m] = Fb[0, :, :]
            else:
                I_acc[m] += Fb[0, :, :]
            # field at midpoints for next order
            field_prev[m] = 0.5 * (Fb[:-1] + Fb[1:])
        # convergence check on TOA increment
        inc = np.abs(Fb[0, up, 0]).max() if up.any() else 0.0
        if order >= 3 and inc < tol:
            break

    mu_out = mu[up]
    I = I_acc[:, up, 0]
    Q = I_acc[:, up, 1]
    U = I_acc[:, up, 2]

    # convert complex Fourier modes to real LUT coefficients
    # I(phi) = I_0 + 2 Re(I_1 e^{i phi}) + 2 Re(I_2 e^{i2phi})
    cI = np.zeros((3, mu_out.size), dtype=np.float64)
    cQ = np.zeros((3, mu_out.size), dtype=np.float64)
    cU = np.zeros((3, mu_out.size), dtype=np.float64)
    cI[0] = np.real(I[0])
    cI[1] = 2.0 * np.real(I[1])
    cI[2] = 2.0 * np.real(I[2])
    cQ[0] = np.real(Q[0])
    cQ[1] = 2.0 * np.real(Q[1])
    cQ[2] = 2.0 * np.real(Q[2])
    # U is antisymmetric: U(phi) = -2 Im(U_1) sin(phi) - 2 Im(U_2) sin(2phi)
    cU[0] = 0.0
    cU[1] = -2.0 * np.imag(U[1])
    cU[2] = -2.0 * np.imag(U[2])
    return {
        "mu": mu_out,
        "solz_cos": mu_s,
        "I": cI,
        "Q": cQ,
        "U": cU,
        "tau": tau_total,
    }


def reconstruct_stokes(res, phi_rad, view_zenith_deg=None):
    """Reconstruct I, Q, U at relative azimuth phi (radians) from a solve.

    If view_zenith_deg is None uses the quadrature nodes directly; otherwise
    linearly interpolates in mu to the requested view zenith angles.
    Returns (I, Q, U) arrays broadcast over phi.
    """
    phi = np.atleast_1d(np.asarray(phi_rad, dtype=np.float64))
    mu_nodes = res["mu"]
    cI, cQ, cU = res["I"], res["Q"], res["U"]
    if view_zenith_deg is not None:
        mu_t = np.cos(np.deg2rad(np.atleast_1d(view_zenith_deg)))
        # nodes sorted ascending in mu; np.interp requires ascending
        order = np.argsort(mu_nodes)
        def interp(c):
            return np.stack([np.interp(mu_t, mu_nodes[order], c[k][order]) for k in range(3)])
        cI, cQ, cU = interp(cI), interp(cQ), interp(cU)
    I = cI[0][:, None] + cI[1][:, None] * np.cos(phi)[None, :] + cI[2][:, None] * np.cos(2 * phi)[None, :]
    Q = cQ[0][:, None] + cQ[1][:, None] * np.cos(phi)[None, :] + cQ[2][:, None] * np.cos(2 * phi)[None, :]
    U = cU[1][:, None] * np.sin(phi)[None, :] + cU[2][:, None] * np.sin(2 * phi)[None, :]
    return I, Q, U


if __name__ == "__main__":
    # quick self-test against analytic single scattering (order 1)
    tau = 1e-4
    ths = 30.0
    thv = 46.86
    res = solve_rayleigh_fourier(tau, np.cos(np.deg2rad(ths)), n_order=1, n_mu=32, n_tau=1)
    phi = np.deg2rad(np.arange(0, 360, 30))
    I, Q, U = reconstruct_stokes(res, phi, [thv])
    ms, mv = np.cos(np.deg2rad(ths)), np.cos(np.deg2rad(thv))
    ss = np.sin(np.deg2rad(ths)) * np.sin(np.deg2rad(thv))
    ct = -ms * mv + ss * np.cos(phi)
    P = rayleigh_phase_matrix(ct, 0.028255)
    I_ana = tau / (4 * np.pi * mv) * P[:, 0, 0]
    print("single-scatter I rel err:", np.max(np.abs(I[0] - I_ana) / np.abs(I_ana)))
