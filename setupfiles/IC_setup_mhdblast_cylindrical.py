"""Magnetised blast wave.

A spherical Gaussian injection of thermal energy (total energytot, width w)
into a uniform medium threaded by a uniform field along z; the flow is
axisymmetric about the field direction. 3-D Cartesian version of the
axisymmetric (r, z) test of Garcia-Senz's AxisSPHYNX code.
"""
import numpy as np
import IC_distribute as distribute
import IC_smoothlength as smth
import readtipsy as tip


class setup_mhdblast_cylindrical(object):
    # glass-relaxation target: uniform density
    dICdensRsmooth = 0.1
    dICdensprofile = 1
    dICdensdir = 1
    dICdensR = 1.0
    dICdensinner = 1.0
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
    deltastep = 0.0002
    nsteps = 200
    freqout = 20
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

    def __init__(self):
        self.x, self.y, self.z = [], [], []
        self.rho = []

    def create(self, nx, distri=0, vm=0, entry='glassfile'):
        energytot = 5.0            # blast energy
        width = 0.1                # Gaussian width of the injection
        uzero = 1.0                # ambient specific internal energy
        B0 = 10.0                  # uniform field along z
        ener0 = energytot / (self.rhozero * np.pi**1.5 * width**3)
        print('Setup for the magnetised blast: E', energytot, 'width', width, 'B0', B0)

        L = 1.0
        distribute.setbound(self, -L, L, -L, L, -L, L)
        deltax = self.dxbound / nx
        if distri == 2:
            gas = tip.readtipsy(entry)[0]
            self.x, self.y, self.z = gas[:, 1], gas[:, 2], gas[:, 3]
        elif distri == 0:
            distribute.setcloseddist(self, -L, L, -L, L, -L, L, deltax)
        else:
            distribute.setrandomdist(self, -L, L, -L, L, -L, L, deltax)
        x, y, z = (np.asarray(c, dtype=float) for c in (self.x, self.y, self.z))
        self.x, self.y, self.z = x, y, z
        self.npart = self.ngas = len(x)

        totmass = self.rhozero * self.dxbound * self.dybound * self.dzbound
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

        self.u = ener0 * np.exp(-(x**2 + y**2 + z**2) / width**2) + uzero
        self.vx = np.zeros(self.npart)
        self.vy = np.zeros(self.npart)
        self.vz = np.zeros(self.npart)
        self.Bx = np.zeros(self.npart)
        self.By = np.zeros(self.npart)
        self.Bz = np.full(self.npart, B0)

    def getrho_vec(self, x, y, z):
        return np.full(np.shape(x), self.rhozero)

    def getrhoi(self, i):
        return self.rhozero
