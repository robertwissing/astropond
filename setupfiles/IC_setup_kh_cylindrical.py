"""Kelvin-Helmholtz instability of a cylindrical shear layer.

A dense cylinder r < rloop around the z axis streams along +z through a
lighter medium streaming along -z, at uniform pressure and in a uniform field
along z; a radial velocity perturbation localised at the layer seeds the
instability. 3-D Cartesian version of the axisymmetric (r, z) test of
Garcia-Senz's AxisSPHYNX code.
"""
import numpy as np
import IC_distribute as distribute
import IC_smoothlength as smth
import readtipsy as tip


class setup_kh_cylindrical(object):
    # glass-relaxation target: the density step (profile 2) or the tanh ramp of
    # smooth=1 (profile 3) in cylindrical radius (dICdensdir 5)
    dICdensRsmooth = 0.00125
    dICdensprofile = 2
    dICdensdir = 5
    dICdensR = 0.5
    dICdensinner = 2.0
    dICdensouter = 1.0
    inflow = 0
    rhoit = 0
    ns = 64
    npart = 0
    ngas = 0
    ndark = 0
    nstar = 0
    ndim = 3
    time = 0
    gamma = 5. / 3.
    periodic = 1
    deltastep = 0.02
    nsteps = 300
    freqout = 10
    dmsolunit = 1.0
    dkpcunit = 1.0
    adi = 1
    grav = 0
    cosmo = 0
    molweight = 1.0
    shape = 2
    rmin2 = 0
    rmax2 = 10**22
    rcylmin2 = 0
    rcylmax2 = 10**22
    rhozero = 1.0
    rhodisk = 2.0
    rloop = 0.5
    smooth = 0

    def __init__(self):
        self.x, self.y, self.z = [], [], []
        self.rho = []

    def create(self, nx, distri=0, vm=0, entry='glassfile', rhodiff=2., smooth=0):
        self.rhodisk = self.rhozero * rhodiff
        self.smooth = int(smooth)
        self.dICdensprofile = 3 if self.smooth else 2
        self.dICdensR = self.rloop
        self.dICdensinner = self.rhodisk
        self.dICdensouter = self.rhozero
        vin, vout = 0.5, -0.5      # flow along z inside / outside the cylinder
        przero = 2.5
        B0 = 0.1                   # uniform field along z
        print('Setup for cylindrical Kelvin-Helmholtz: rho', self.rhozero, '/', self.rhodisk,
              'radius', self.rloop, 'smooth', self.smooth)

        L = 1.0
        distribute.setbound(self, -L, L, -L, L, -L, L)
        deltax = self.dxbound / nx
        deltadisk = deltax * (self.rhozero / self.rhodisk)**(1. / 3.)
        if distri == 2:
            gas = tip.readtipsy(entry)[0]
            self.x, self.y, self.z = gas[:, 1], gas[:, 2], gas[:, 3]
        else:
            place = distribute.setcloseddist if distri == 0 else distribute.setrandomdist
            # outer medium, then the dense cylinder at its own spacing
            self.rcylmin2 = self.rloop**2
            place(self, -L, L, -L, L, -L, L, deltax)
            self.rcylmin2, self.rcylmax2 = 0, self.rloop**2
            place(self, -L, L, -L, L, -L, L, deltadisk)
            self.rcylmax2 = 10**22
        x, y, z = (np.asarray(c, dtype=float) for c in (self.x, self.y, self.z))
        self.x, self.y, self.z = x, y, z
        self.npart = self.ngas = len(x)

        totmass = (self.rhozero * self.dxbound * self.dybound
                   + (self.rhodisk - self.rhozero) * np.pi * self.rloop**2) * self.dzbound
        if distri == 2:
            self.mass = gas[:, 0]
        else:
            self.mass = np.full(self.npart, totmass / self.npart)
            if vm == 1:
                print("Varying masses -> ONLY FOR RAND + RELAXING TO GLASS")
                npair = self.npart // 2
                dm = 0.25 * self.mass[0] * np.random.rand(npair)
                self.mass[0:2 * npair:2] += dm
                self.mass[1:2 * npair:2] -= dm
        self.rho = self.getrho_vec(x, y, z)
        self.h = smth.getsmooth(self, self.ns)
        print('npart = ', self.npart, ' particle mass = ', self.mass[0], ' total mass = ', totmass)

        r = np.hypot(x, y)
        phi = np.arctan2(y, x)
        vr = 0.05 * np.exp(-np.abs(r - self.rloop) / 0.1) * np.sin(4. * np.pi * z)
        self.vx = vr * np.cos(phi)
        self.vy = vr * np.sin(phi)
        self.vz = vout + self.ramp(r) * (vin - vout)
        self.Bx = np.zeros(self.npart)
        self.By = np.zeros(self.npart)
        self.Bz = np.full(self.npart, B0)
        # a glass keeps the pressure uniform at its own SPH density
        rho_u = gas[:, 7] if distri == 2 else self.rho
        self.u = przero / ((self.gamma - 1.) * rho_u)

    def ramp(self, r):
        """1 inside the cylinder, 0 outside; with smooth=1 the tanh ramp of
        width dICdensRsmooth that the glass target (profile 3) uses."""
        if self.smooth:
            return 0.5 * (1. + np.tanh(0.5 * (self.rloop - r) / self.dICdensRsmooth))
        return np.where(r < self.rloop, 1., 0.)

    def getrho_vec(self, x, y, z):
        return self.rhozero + (self.rhodisk - self.rhozero) * self.ramp(np.hypot(x, y))

    def getrhoi(self, i):
        return float(self.getrho_vec(self.x[i], self.y[i], self.z[i]))
