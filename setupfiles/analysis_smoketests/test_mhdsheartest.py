#!/usr/bin/env python3
"""Smoke tests for IC_analysis_mhdsheartest: every case on a synthetic run that
follows the exact solution, and the exact solutions against independent checks."""

import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETUP = os.path.dirname(HERE)
sys.path.insert(0, SETUP)
sys.path.insert(0, HERE)

import test_analyses as ta      # noqa: E402  (also mutes Telegram)
import synthdata as sd          # noqa: E402
import IC_analysis_mhdsheartest as shear  # noqa: E402

# Off 1.5 and off 1, where q = 2 - q would hide a swapped factor.
Q, OMEGA = 1.2, 0.8
KAPPA = np.sqrt(2.0 * (2.0 - Q)) * OMEGA
CS = np.sqrt(shear.GAMMA * shear.P0 / shear.RHO0)


def slab(nx=32):
    """Gas on a cell-centred lattice of the slab, in the steady shear flow."""
    x = (np.arange(nx) + 0.5) / nx - 0.5
    y = 4.0 * (np.arange(4 * nx) + 0.5) / (4 * nx) - 2.0
    X, Y = np.meshgrid(x, y, indexing="ij")
    g = sd.gas_table(X.size)
    g[:, 1], g[:, 2] = X.ravel(), Y.ravel()
    g[:, 5] = -Q * OMEGA * g[:, 1]
    return g


class ShearCase(ta.AnalysisSmokeBase):
    """One case: `state(g, t)` puts the exact solution on the lattice."""
    case = None
    name_tail = ""
    times = (0.0, 0.7, 1.9)

    def setUp(self):
        if self.case is None:
            self.skipTest("base class")
        self.test = "mhdsheartest"
        super().setUp()
        self.params = {"case": self.case, "q": Q, "omega": OMEGA, "amp": 0.0,
                       "rhodiff": 1.0, "B0": self.B0}

    B0 = 0.0

    def state(self, g, t):
        raise NotImplementedError

    def perturb(self, g, B):
        """Move the run off its baseline; returns the field."""
        g[:, 4:6] += 0.05
        return 1.5 * B

    def build_run(self, parent, diverge=False):
        snaps = []
        for t in self.times:
            g = slab()
            B = self.state(g, t)
            if diverge and t > 0:
                B = self.perturb(g, B)
            snap = {"time": t, "gas": g}
            if B is not None:
                snap["aux"] = {"BField": B, "DivB": np.zeros(len(g))}
            snaps.append(snap)
        # the parameters are read back from the run name
        return sd.make_run(parent, "mhdsheartest32_N64glasscase%dq%go%ga0%sGASOLINE"
                           % (self.case, Q, OMEGA, self.name_tail), snaps, start=0)

    def table(self):
        return shear.reference_table(self.build_run(self._tmp), self.params, None)


class TestLoop(ShearCase):
    case = 0
    name_tail = "rhodiff1"

    def state(self, g, t):
        g[:, 4] = shear.U0_LOOP * np.cos(KAPPA * t)
        g[:, 5] -= KAPPA * shear.U0_LOOP / (2.0 * OMEGA) * np.sin(KAPPA * t)
        bx, by = shear.loop_exact(g[:, 1], g[:, 2], t, Q, OMEGA)
        return 1.0e-3 * np.c_[bx, by, 0.0 * bx]

    def test_exact_run_has_no_error(self):
        table = self.table()
        np.testing.assert_allclose(table["L1"], 0.0, atol=1.0e-5)
        # E/E0 over 1 + (q Omega t)^2/2: to the lattice's sampling of the loop
        np.testing.assert_allclose(table["Emag"], 1.0, rtol=0.05)

    def test_exact_field_follows_hill_orbits(self):
        """Particles integrated in Hill's equations carry the exact field."""
        rng = np.random.default_rng(1)
        ang, rad = rng.uniform(0, 2 * np.pi, 200), 0.28 * np.sqrt(rng.uniform(0.01, 1, 200))
        x0, y0 = rad * np.cos(ang), rad * np.sin(ang) + shear.Y0_LOOP
        w = np.array([x0, y0, np.full(200, shear.U0_LOOP), -Q * OMEGA * x0])

        def rhs(w):
            return np.array([w[2], w[3],
                             2 * OMEGA * w[3] + 2 * Q * OMEGA ** 2 * w[0],
                             -2 * OMEGA * w[2]])
        t, n = 1.9, 2000
        dt = t / n
        for _ in range(n):
            k1 = rhs(w); k2 = rhs(w + 0.5 * dt * k1)
            k3 = rhs(w + 0.5 * dt * k2); k4 = rhs(w + dt * k3)
            w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        bx, by = shear.loop_exact(w[0], w[1], t, Q, OMEGA)
        b0x, b0y = -np.sin(ang), np.cos(ang)
        np.testing.assert_allclose(bx, b0x, atol=1.0e-8)
        np.testing.assert_allclose(by, b0y - Q * OMEGA * t * b0x, atol=1.0e-8)


class TestSteady(ShearCase):
    case = 1
    B0 = 0.1
    name_tail = "B0.1"

    def state(self, g, t):
        return np.tile([0.0, 0.0, self.B0], (len(g), 1))

    def test_exact_run_is_steady(self):
        table = self.table()
        for key in ("rmsvx", "rmsvy"):
            np.testing.assert_allclose(table[key], 0.0, atol=1.0e-6)


class TestEpicycle(ShearCase):
    case = 2
    B0 = 0.1
    name_tail = "B0.1"

    def state(self, g, t):
        u0 = 0.1 * CS
        g[:, 4] = u0 * np.cos(KAPPA * t)
        g[:, 5] -= KAPPA * u0 / (2.0 * OMEGA) * np.sin(KAPPA * t)
        return np.tile([self.B0, -Q * OMEGA * self.B0 * t, 0.0], (len(g), 1))

    def test_exact_run_has_no_error(self):
        table = self.table()
        for key in ("dU", "dW", "dBy"):
            np.testing.assert_allclose(table[key], 0.0, atol=1.0e-6)


class WaveCase(ShearCase):
    amp = 0.01 * CS

    def state(self, g, t):
        mhd, B0 = self.case == 4, (0.5 if self.case == 4 else 0.0)
        amps = shear.wave_ode(Q, OMEGA, self.amp, B0, np.array([0.0, max(t, 1e-9)]), mhd)[-1]
        kx = 2 * np.pi * shear.NKX / shear.LX
        ky = 2 * np.pi * shear.NKY / shear.LY
        phase = np.exp(1j * ((kx + Q * OMEGA * ky * t) * g[:, 1] + ky * g[:, 2]))
        s, vx, vy, bx, by = (np.real(a * phase) for a in amps)
        # equal volumes: the mass carries the density wave
        g[:, 0] *= 1.0 + s
        g[:, 7] = 1.0 + s
        g[:, 4] = vx
        g[:, 5] += vy
        return np.c_[bx, B0 + by, 0.0 * bx] if mhd else None

    def perturb(self, g, B):
        # a larger wave: a uniform offset has no amplitude on the mode
        g[:, 4] *= 1.2
        return B

    def check_amplitudes(self):
        run = self.build_run(self._tmp)
        mhd, B0 = self.case == 4, (0.5 if self.case == 4 else 0.0)
        t, found = shear.wave_series(run, self.params, mhd, B0)
        exact = shear.wave_ode(Q, OMEGA, self.amp, B0, t, mhd)[:, :found.shape[1]]
        self.assertEqual(found.shape[1], 5 if mhd else 3)
        np.testing.assert_allclose(found, exact, atol=1.0e-5 * self.amp + 1.0e-7)


class TestHydroWave(WaveCase):
    case = 3

    def test_exact_run_recovers_the_amplitudes(self):
        self.check_amplitudes()

    def test_wave_conserves_potential_vorticity(self):
        """i (k_x v_y - k_y v_x) - (2-q) Omega drho/rho is constant."""
        t = np.linspace(0.0, 8.0 / (Q * OMEGA), 60)
        s, vx, vy = shear.wave_ode(Q, OMEGA, 0.01, 0.0, t, False).T[:3]
        kx0, ky = 2 * np.pi * shear.NKX / shear.LX, 2 * np.pi * shear.NKY / shear.LY
        kx = kx0 + Q * OMEGA * ky * t
        pv = 1j * (kx * vy - ky * vx) - (2.0 - Q) * OMEGA * s
        np.testing.assert_allclose(pv, pv[0], atol=1.0e-7 * abs(pv[0]))


class TestMHDWave(WaveCase):
    case = 4

    def test_exact_run_recovers_the_amplitudes(self):
        self.check_amplitudes()

    def test_wave_field_stays_divergence_free(self):
        t = np.linspace(0.0, 8.0 / (Q * OMEGA), 60)
        bx, by = shear.wave_ode(Q, OMEGA, 0.01, 0.5, t, True).T[3:5]
        kx0, ky = 2 * np.pi * shear.NKX / shear.LX, 2 * np.pi * shear.NKY / shear.LY
        kx = kx0 + Q * OMEGA * ky * t
        self.assertGreater(np.max(np.abs(ky * by)), 1.0e-3)
        np.testing.assert_allclose(kx * bx + ky * by, 0.0, atol=1.0e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
