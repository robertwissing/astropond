#!/usr/bin/env python3
"""
Analysis for the shearing-box (sliding patch) tests (IC_setup_mhdsheartest).

The slab x in [-0.5,0.5], y in [-2,2] obeys Hill's equations with shear rate
q and orbital frequency Omega (kappa^2 = 2(2-q) Omega^2), shear-periodic in x.
Each case is compared with its exact solution:

  0  field loop: the flow is the shear plus a uniform epicycle
     U = U0 cos(kappa t), W = -(kappa U0/2 Omega) sin(kappa t) (U0 = 0.6), so
     the field is the initial loop carried by that linear map,
     B = (B0_x, B0_y - q Omega t B0_x) at the Lagrangian origin, and
     E_mag(t)/E_mag(0) = 1 + (q Omega t)^2/2.  Shown: E_mag, the L1 error of B
     against the exact field (also only near the x boundary), |div B| h/|B|,
     and |B| maps of the run and the exact field.
  1  steady shear flow: dv = (v_x, v_y + q Omega x, v_z) and the density stay
     zero; their rms against time and against x (the x boundary must show no
     feature); |B - B0 z| stays 0 (B0 = 0: the zero-field control).
  2  epicycle: <v_x> = U0 cos(kappa t), <v_y + q Omega x> =
     -(kappa U0/2 Omega) sin(kappa t) (mass means), <B_x> = B0, <B_z> = 0,
     <B_y> = -q Omega B0 t (volume means).
  3  hydro shearing wave, 4 MHD shearing wave (uniform B_y = B0): the Fourier
     amplitudes of dv, d rho/rho (and dB) on exp(i (k_x(t) x + k_y y)),
     k_x(t) = k_x0 + q Omega k_y t, against the linearised equations
     integrated in time (scipy).

Usage:
    python IC_analysis_mhdsheartest.py <run-dir> [-a case] [-b q] [-c Omega]
           [-d amp] [-e rhodiff] [-f B0] [--save out]
"""

import os
import sys

import numpy as np
import readtipsy as tip

from IC_analysis_framework import Param, standalone_cli, aux_divB_error
from IC_analysis_general import (read_vector_aux, find_files, setup_rcparams,
                                 finish_figure)

GAMMA = 5.0 / 3.0          # IC_setup_mhdsheartest.gamma
P0 = 1.0                   # pressure and density of the setup
RHO0 = 1.0
LX, LY = 1.0, 4.0          # the slab
U0_LOOP = 0.6              # the loop's x velocity
RLOOP, Y0_LOOP = 0.3, 1.0
NKX, NKY = -2, 2           # wave numbers of the shearing waves (2 pi/L)

PARAM_SPEC = [
    Param("a", "case", 0, int, "test case (0 loop, 1 steady, 2 epicycle, "
          "3 hydro shearing wave, 4 MHD shearing wave)", "case"),
    Param("b", "q", 1.5, float, "shear rate q", "q"),
    Param("c", "omega", 1.0, float, "orbital frequency Omega", "o"),
    Param("d", "amp", 0.0, float, "amplitude (0 = case default)", "a"),
    Param("e", "rhodiff", 1.0, float, "loop density contrast", "rhodiff"),
    Param("f", "B0", 0.0, float, "uniform field (case 1 B_z, 2 B_x, 4 B_y)", "B"),
]


def case_amp(case, amp):
    if amp != 0:
        return amp
    return {0: 1.0e-3, 1: 0.0, 2: 0.1, 3: 0.01, 4: 0.01}[case]


def snapshots(inp):
    """(time, gas array, B (n,3) or None, snapshot path) for every snapshot."""
    out = []
    for fn in find_files(inp):
        g, _d, _s, hdr, time = tip.readtipsy(fn)
        ngas = int(hdr[2])
        out.append((float(np.asarray(time).ravel()[0]), g[:ngas],
                    read_vector_aux(fn, "BField", ngas), fn))
    return out


def vol(g):
    return g[:, 0] / g[:, 7]


# --------------------------------------------------------------------------- #
#  Case 0: the loop
# --------------------------------------------------------------------------- #

def loop_exact(x, y, t, q, om):
    """Exact field (B_x, B_y)/B_0 at box positions (x, y) at time t."""
    kappa = np.sqrt(2.0 * (2.0 - q)) * om
    X = U0_LOOP * np.sin(kappa * t) / kappa                  # int U dt
    intX = U0_LOOP * (1.0 - np.cos(kappa * t)) / kappa**2     # int X dt
    intW = U0_LOOP * (np.cos(kappa * t) - 1.0) / (2.0 * om)   # int W dt
    x0 = x - X
    y0 = y + q * om * x0 * t + q * om * intX - intW
    # the initial field is periodic on the unsheared lattice
    x0 = (x0 + 0.5 * LX) % LX - 0.5 * LX
    y0 = (y0 - Y0_LOOP + 0.5 * LY) % LY - 0.5 * LY
    r = np.sqrt(x0**2 + y0**2)
    inside = (r <= RLOOP) & (r > 0)
    rs = np.where(inside, r, 1.0)
    b0x = np.where(inside, -y0 / rs, 0.0)
    b0y = np.where(inside, x0 / rs, 0.0)
    return b0x, b0y - q * om * t * b0x


def loop_series(inp, params):
    q, om = params["q"], params["omega"]
    A0 = case_amp(0, params["amp"])
    snaps = snapshots(inp)
    T, E, L1, L1b, DB = [], [], [], [], []
    for t, g, B, fn in snaps:
        if B is None:
            continue
        V = vol(g)
        bx, by = loop_exact(g[:, 1], g[:, 2], t, q, om)
        bex = A0 * np.c_[bx, by]
        err = np.sqrt(np.sum((B[:, :2] - bex)**2, axis=1) + B[:, 2]**2)
        ref = np.sqrt(np.sum(bex**2, axis=1))
        edge = np.abs(g[:, 1]) > 0.4
        T.append(t)
        E.append(np.sum(0.5 * np.sum(B**2, axis=1) * V))
        L1.append(np.sum(err * V) / np.sum(ref * V))
        # near the boundary only once the loop holds a tenth of its flux there
        refb = np.sum((ref * V)[edge])
        L1b.append(np.sum((err * V)[edge]) / refb if refb > 0.1 * np.sum(ref * V) else np.nan)
        dbe = aux_divB_error()(fn, g, len(g))
        bmag = np.sqrt(np.sum(B**2, axis=1))
        sel = bmag > 0.1 * A0
        DB.append(np.median(dbe[sel]) if np.any(sel) else np.nan)
    return snaps, A0, tuple(map(np.asarray, (T, E, L1, L1b, DB)))


def plot_loop(inputs, labels, params, save):
    import matplotlib.pyplot as plt
    q, om = params["q"], params["omega"]
    n = len(inputs)
    setup_rcparams()
    fig, ax = plt.subplots(1 + n, 3, figsize=(15, 4.2 * (1 + n)), squeeze=False)
    out = None
    for k, (inp, lab) in enumerate(zip(inputs, labels)):
        snaps, A0, (T, E, L1, L1b, DB) = loop_series(inp, params)
        ex = 1.0 + 0.5 * (q * om * T)**2
        print(f"[mhdsheartest loop] {lab}: E_mag(t_end)/E_mag(0) = {E[-1]/E[0]:.4f}, "
              f"exact {ex[-1]:.4f} (ratio {E[-1]/E[0]/ex[-1]:.4f}); L1(B) at t_end "
              f"{L1[-1]:.3f} (|x|>0.4: max over time {np.nanmax(L1b) if np.any(np.isfinite(L1b)) else np.nan:.3f}); "
              f"median |divB|h/|B| max over time {np.nanmax(DB):.2e}")
        c = f"C{k}"
        ax[0, 0].plot(T, E / E[0], "o-", ms=3, c=c, label=lab)
        ax[0, 1].plot(T, L1, "o-", ms=3, c=c, label=f"{lab}: all")
        ax[0, 1].plot(T, L1b, "s--", ms=3, c=c, label=f"{lab}: $|x|>0.4$")
        ax[0, 2].semilogy(T, DB, "o-", ms=3, c=c, label=lab)
        t, g, B, fn = snaps[-1]
        bx, by = loop_exact(g[:, 1], g[:, 2], t, q, om)
        bmag = np.sqrt(np.sum(B**2, axis=1)) / A0
        bex = np.sqrt(bx**2 + by**2)
        vmax = max(bex.max(), 1e-12)
        for a, f, title, cm, lim in ((ax[1 + k, 0], bmag, f"{lab}: $|B|/B_0$ at t={t:.2f}", "inferno", (0, vmax)),
                                     (ax[1 + k, 1], bex, "exact", "inferno", (0, vmax)),
                                     (ax[1 + k, 2], bmag - bex, "run - exact", "RdBu_r", (-0.3 * vmax, 0.3 * vmax))):
            sc = a.scatter(g[:, 1], g[:, 2], c=f, s=1.5, cmap=cm, vmin=lim[0], vmax=lim[1], rasterized=True)
            a.set_xlim(-0.5, 0.5); a.set_ylim(-2, 2); a.set_aspect("equal")
            a.set_title(title, fontsize=9); plt.colorbar(sc, ax=a)
        if out is None:
            out = {"x": T, "Emag": E / E[0] / ex, "L1": L1}
    ax[0, 0].plot(T, 1.0 + 0.5 * (q * om * T)**2, "k--", label=r"exact $1+(q\Omega t)^2/2$")
    ax[0, 0].set_xlabel(r"$t$"); ax[0, 0].set_ylabel(r"$E_{mag}/E_{mag}(0)$"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].set_xlabel(r"$t$"); ax[0, 1].set_ylabel(r"L1 error of $B$ / L1 $|B_{exact}|$"); ax[0, 1].legend(fontsize=7)
    ax[0, 2].set_xlabel(r"$t$"); ax[0, 2].set_ylabel(r"median $|\nabla\cdot B|\,h/|B|$"); ax[0, 2].legend(fontsize=8)
    fig.suptitle(f"mhdsheartest field loop through the shearing boundary: q={q:g}, Omega={om:g}", fontsize=10)
    fig.tight_layout()
    finish_figure(fig, save=(f"{save}_loop.png" if save else None))
    return out


# --------------------------------------------------------------------------- #
#  Case 1: steady shear flow
# --------------------------------------------------------------------------- #

def plot_steady(inputs, labels, params, save):
    import matplotlib.pyplot as plt
    q, om, B0 = params["q"], params["omega"], params["B0"]
    cs = np.sqrt(GAMMA * P0 / RHO0)
    nb = 20
    edges = np.linspace(-0.5 * LX, 0.5 * LX, nb + 1)
    xc = 0.5 * (edges[1:] + edges[:-1])
    setup_rcparams()
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    out = None
    for kk, (inp, lab) in enumerate(zip(inputs, labels)):
        snaps = snapshots(inp)
        T, RX, RY, RZ, RR, BM = [], [], [], [], [], []
        prof = np.zeros((nb, 3)); cnt = 0
        mean_dvy = np.zeros(nb)
        for t, g, B, fn in snaps:
            dv = np.c_[g[:, 4], g[:, 5] + q * om * g[:, 1], g[:, 6]]
            T.append(t)
            RX.append(np.sqrt(np.mean(dv[:, 0]**2))); RY.append(np.sqrt(np.mean(dv[:, 1]**2)))
            RZ.append(np.sqrt(np.mean(dv[:, 2]**2))); RR.append(np.std(g[:, 7]) / np.mean(g[:, 7]))
            if B is not None:
                BM.append(np.max(np.abs(B - np.array([0.0, 0.0, B0]))))
            ib = np.clip(np.digitize(g[:, 1], edges) - 1, 0, nb - 1)
            if t > 0:
                for k in range(3):
                    prof[:, k] += np.sqrt(np.bincount(ib, dv[:, k]**2, nb) / np.maximum(np.bincount(ib, None, nb), 1))
                cnt += 1
            mean_dvy = np.bincount(ib, dv[:, 1], nb) / np.maximum(np.bincount(ib, None, nb), 1)
        T = np.asarray(T)
        prof /= max(cnt, 1)
        print(f"[mhdsheartest steady] {lab}: rms dv_x/c_s max {max(RX)/cs:.2e}, dv_y {max(RY)/cs:.2e}, "
              f"v_z {max(RZ)/cs:.2e}; rms drho/rho max {max(RR):.2e}; "
              f"x profile of rms dv_x: edge bins {prof[[0, -1], 0].mean()/cs:.2e} interior {prof[nb//4:3*nb//4, 0].mean()/cs:.2e}; "
              f"max |mean dv_y| in x bins at t_end {np.max(np.abs(mean_dvy))/cs:.2e}"
              + (f"; max |B - B0 z| {max(BM):.2e}" if BM else ""))
        c = f"C{kk}"
        for y, ls, l in ((RX, "-", r"$v_x$"), (RY, "--", r"$v_y+q\Omega x$"), (RZ, ":", r"$v_z$")):
            ax[0].semilogy(T, np.maximum(np.asarray(y) / cs, 1e-16), ls, c=c, label=f"{lab} {l}")
        ax[0].semilogy(T, np.maximum(RR, 1e-16), "-.", c=c, label=f"{lab} " + r"$\delta\rho/\rho$")
        for k, (ls, l) in enumerate((("-", r"$v_x$"), ("--", r"$v_y+q\Omega x$"), (":", r"$v_z$"))):
            ax[1].plot(xc, prof[:, k] / cs, ls, marker="o", ms=3, c=c, label=f"{lab} {l}")
        ax[2].plot(xc, mean_dvy / cs, "o-", ms=3, c=c, label=f"{lab}, t={T[-1]:.1f}")
        if BM:
            ax[3].semilogy(T, np.maximum(BM, 1e-30), "o-", ms=3, c=c, label=lab)
        if out is None:
            out = {"x": T, "rmsvx": np.asarray(RX) / cs, "rmsvy": np.asarray(RY) / cs}
    ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel(r"rms / $c_s$ (exact: 0)"); ax[0].legend(fontsize=6)
    ax[1].set_xlabel("x"); ax[1].set_ylabel(r"time-mean rms / $c_s$ in x bins"); ax[1].legend(fontsize=6)
    ax[1].set_ylim(bottom=0)
    ax[2].axhline(0, c="k", lw=0.5)
    ax[2].set_xlabel("x"); ax[2].set_ylabel(r"mean $(v_y+q\Omega x)/c_s$ in x bins (exact: 0)"); ax[2].legend(fontsize=7)
    ax[3].set_ylabel(r"max $|B - B_0\hat z|$" + (" (zero-field control: 0)" if B0 == 0 else ""))
    ax[3].set_xlabel(r"$t$"); ax[3].legend(fontsize=7)
    fig.suptitle(f"mhdsheartest steady shear flow: q={q:g}, Omega={om:g}", fontsize=10)
    fig.tight_layout()
    finish_figure(fig, save=(f"{save}_steady.png" if save else None))
    return out


# --------------------------------------------------------------------------- #
#  Case 2: epicycle
# --------------------------------------------------------------------------- #

def plot_epicycle(inputs, labels, params, save):
    import matplotlib.pyplot as plt
    q, om, B0 = params["q"], params["omega"], params["B0"]
    cs = np.sqrt(GAMMA * P0 / RHO0)
    U0 = case_amp(2, params["amp"]) * cs
    kappa = np.sqrt(2.0 * (2.0 - q)) * om
    setup_rcparams()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    out = None
    Tmax = 0.0
    for kk, (inp, lab) in enumerate(zip(inputs, labels)):
        snaps = snapshots(inp)
        T, U, W, MB = [], [], [], []
        for t, g, B, fn in snaps:
            m = g[:, 0]
            T.append(t)
            U.append(np.sum(m * g[:, 4]) / np.sum(m))
            W.append(np.sum(m * (g[:, 5] + q * om * g[:, 1])) / np.sum(m))
            if B is not None:
                V = vol(g)
                MB.append(np.sum(B * V[:, None], axis=0) / np.sum(V))
        T, U, W = map(np.asarray, (T, U, W))
        Tmax = max(Tmax, T[-1])
        Uex = U0 * np.cos(kappa * T)
        Wex = -kappa * U0 / (2 * om) * np.sin(kappa * T)
        print(f"[mhdsheartest epicycle] {lab}: kappa {kappa:.4f}; max |<v_x> - exact|/U0 "
              f"{np.max(np.abs(U - Uex))/U0:.2e}, max |<dv_y> - exact|/U0 {np.max(np.abs(W - Wex))/U0:.2e}")
        c = f"C{kk}"
        ax[0].plot(T, U / U0, "o", ms=3, c=c, label=lab + r" $\langle v_x\rangle$")
        ax[0].plot(T, W / U0, "s", ms=3, mfc="none", c=c, label=lab + r" $\langle v_y+q\Omega x\rangle$")
        ax[1].semilogy(T, np.maximum(np.abs(U - Uex) / U0, 1e-16), "-", c=c, label=lab + r" $\langle v_x\rangle$")
        ax[1].semilogy(T, np.maximum(np.abs(W - Wex) / U0, 1e-16), "--", c=c, label=lab + r" $\langle v_y+q\Omega x\rangle$")
        o = {"x": T, "dU": np.abs(U - Uex) / U0, "dW": np.abs(W - Wex) / U0}
        if MB:
            MB = np.asarray(MB)
            Byex = -q * om * B0 * T
            print(f"[mhdsheartest epicycle] {lab}: max |<B_x> - B0| {np.max(np.abs(MB[:, 0]-B0)):.2e}, "
                  f"max |<B_z>| {np.max(np.abs(MB[:, 2])):.2e}, max |<B_y> + q Omega B0 t| {np.max(np.abs(MB[:, 1]-Byex)):.2e} "
                  f"(q Omega B0 t_end = {abs(Byex[-1]):.3g})")
            ax[2].plot(T, MB[:, 0], "o", ms=3, c=c, label=lab + r" $\langle B_x\rangle$")
            ax[2].plot(T, MB[:, 1], "s", ms=3, mfc="none", c=c, label=lab + r" $\langle B_y\rangle$")
            ax[2].plot(T, MB[:, 2], "^", ms=3, c=c, label=lab + r" $\langle B_z\rangle$")
            o["dBy"] = np.abs(MB[:, 1] - Byex)
        if out is None:
            out = o
    tt = np.linspace(0, Tmax, 500)
    ax[0].plot(tt, np.cos(kappa * tt), "k-", lw=0.8, label=r"exact, $\kappa^2=2(2-q)\Omega^2$")
    ax[0].plot(tt, -kappa / (2 * om) * np.sin(kappa * tt), "k--", lw=0.8)
    ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel(r"box mean / $U_0$"); ax[0].legend(fontsize=6)
    ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel(r"|run - exact| / $U_0$"); ax[1].legend(fontsize=6)
    if B0 != 0:
        ax[2].plot(tt, -q * om * B0 * tt, "k-", lw=0.8, label=r"exact $-q\Omega B_0 t$")
        ax[2].axhline(B0, c="k", ls="--", lw=0.8)
        ax[2].legend(fontsize=6)
    ax[2].set_xlabel(r"$t$")
    fig.suptitle(f"mhdsheartest box-mean epicycle: q={q:g}, Omega={om:g}, B0={B0:g}", fontsize=10)
    fig.tight_layout()
    finish_figure(fig, save=(f"{save}_epicycle.png" if save else None))
    return out


# --------------------------------------------------------------------------- #
#  Cases 3 and 4: shearing waves
# --------------------------------------------------------------------------- #

def wave_ode(q, om, amp_v, B0, t_out, mhd):
    """Complex amplitudes (drho/rho, dv_x, dv_y, dB_x, dB_y) of the linear
    shearing wave exp(i (k_x(t) x + k_y y)) from dv_x = amp_v, the rest 0.
    B0 along y; magnetic pressure B^2/2."""
    from scipy.integrate import solve_ivp
    c2 = GAMMA * P0 / RHO0
    kx0, ky = 2 * np.pi * NKX / LX, 2 * np.pi * NKY / LY

    def rhs(t, y):
        s, vx, vy, bx, by = y[:5] + 1j * y[5:]
        kx = kx0 + q * om * ky * t
        kv = kx * vx + ky * vy
        ds = -1j * kv
        dvx = 2 * om * vy - 1j * kx * c2 * s
        dvy = -(2 - q) * om * vx - 1j * ky * c2 * s
        dbx = dby = 0.0
        if mhd:
            # (curl dB) x B0 = i (k.B0) dB - i k (B0.dB), with k.B0 = ky B0
            dvx += 1j * ky * B0 * bx / RHO0 - 1j * kx * B0 * by / RHO0
            dvy += 1j * ky * B0 * by / RHO0 - 1j * ky * B0 * by / RHO0
            # induction: (dB.grad)v0 + (B0.grad)dv - B0 div dv
            dbx = 1j * ky * B0 * vx
            dby = -q * om * bx + 1j * ky * B0 * vy - 1j * B0 * kv
        d = np.array([ds, dvx, dvy, dbx, dby])
        return np.r_[d.real, d.imag]

    y0 = np.zeros(10); y0[1] = amp_v
    sol = solve_ivp(rhs, (0, max(t_out[-1], 1e-12)), y0, t_eval=t_out, rtol=1e-10, atol=1e-14)
    Y = sol.y[:5] + 1j * sol.y[5:]
    return Y.T


def wave_series(inp, params, mhd, B0):
    q, om = params["q"], params["omega"]
    kx0, ky = 2 * np.pi * NKX / LX, 2 * np.pi * NKY / LY
    T, F = [], []
    for t, g, B, fn in snapshots(inp):
        V = vol(g)
        ph = np.exp(-1j * ((kx0 + q * om * ky * t) * g[:, 1] + ky * g[:, 2]))
        w = 2.0 * V / np.sum(V)
        rho = g[:, 7]
        fields = [rho / np.sum(rho * V / np.sum(V)) - 1.0, g[:, 4], g[:, 5] + q * om * g[:, 1]]
        if mhd and B is not None:
            fields += [B[:, 0], B[:, 1] - B0]
        T.append(t)
        F.append([np.sum(w * f * ph) for f in fields])
    return np.asarray(T), np.asarray(F)


def plot_wave(inputs, labels, params, save, mhd):
    import matplotlib.pyplot as plt
    q, om, B0 = params["q"], params["omega"], params["B0"]
    case = 4 if mhd else 3
    if mhd and B0 == 0:
        B0 = 0.5
    cs = np.sqrt(GAMMA * P0 / RHO0)
    A = case_amp(case, params["amp"]) * cs
    kx0, ky = 2 * np.pi * NKX / LX, 2 * np.pi * NKY / LY
    names = [r"$\delta\rho/\rho$", r"$\delta v_x$", r"$\delta v_y$", r"$\delta B_x$", r"$\delta B_y$"]
    nf = 5 if mhd else 3
    setup_rcparams()
    fig, ax = plt.subplots(1, nf, figsize=(4 * nf, 4))
    out = None
    Tmax = 0.0
    for kk, (inp, lab) in enumerate(zip(inputs, labels)):
        T, F = wave_series(inp, params, mhd, B0)
        Tmax = max(Tmax, T[-1])
        Y = wave_ode(q, om, A, B0, T, mhd)
        scale = np.max(np.abs(Y[:, :nf]), axis=0)
        err = np.max(np.abs(F[:, :nf] - Y[:, :nf]), axis=0) / scale
        print(f"[mhdsheartest {'MHD' if mhd else 'hydro'} shearing wave] {lab}: max |run - linear| / max|linear| "
              + ", ".join(f"{n.strip('$')}: {e:.3f}" for n, e in zip(names, err)))
        c = f"C{kk}"
        for k in range(nf):
            ax[k].plot(T, np.abs(F[:, k]) / A, "o", ms=3, c=c, label=f"{lab} |amp| (err {err[k]:.3f})")
            ax[k].plot(T, F[:, k].real / A, "x", ms=3, c=c, label=f"{lab} Re")
        if out is None:
            out = {"x": T, "vx": np.abs(F[:, 1]) / A}
    tt = np.linspace(0, Tmax, 400)
    Y = wave_ode(q, om, A, B0, tt, mhd)
    for k in range(nf):
        ax[k].plot(tt, np.abs(Y[:, k]) / A, "k-", lw=1, label="linear |amp|")
        ax[k].plot(tt, Y[:, k].real / A, "k--", lw=0.7, label="linear Re")
        ax[k].set_title(names[k], fontsize=9)
        ax[k].set_xlabel(r"$t$")
        ax[k].axvline(-kx0 / (q * om * ky), c="0.6", lw=0.5)
        ax[k].legend(fontsize=6)
    fig.suptitle(f"mhdsheartest {'MHD' if mhd else 'hydro'} shearing wave: q={q:g}, Omega={om:g}"
                 + (f", B_y={B0:g}" if mhd else "") + r", amplitudes / ($A c_s$); swing at the grey line", fontsize=10)
    fig.tight_layout()
    finish_figure(fig, save=(f"{save}_wave.png" if save else None))
    return out


def _plot(inputs, labels, params, args):
    case = int(params["case"])
    if case in (3, 4):
        plot_wave(inputs, labels, params, args.save, mhd=(case == 4))
    else:
        {0: plot_loop, 1: plot_steady, 2: plot_epicycle}[case](inputs, labels, params, args.save)


def reference_table(inp, params, args):
    case = int(params["case"])
    if case in (3, 4):
        return plot_wave([inp], ["reference"], params, None, mhd=(case == 4))
    return {0: plot_loop, 1: plot_steady, 2: plot_epicycle}[case]([inp], ["reference"], params, None)


def main():
    standalone_cli(
        "mhdsheartest", PARAM_SPEC, _plot, reference_table=reference_table,
        description="Shearing-box (sliding patch) tests against their exact solutions.",
        add_time=False)


if __name__ == "__main__":
    main()
