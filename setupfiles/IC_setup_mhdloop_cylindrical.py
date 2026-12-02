"""Field loop advection around the z axis.

A sphere r < rloop holds a toroidal field of uniform magnitude A0 around the
z axis and is advected along z through a periodic box at uniform pressure;
rhodiff gives the sphere a density contrast. B_phi depends on (R, z) only, so
div B = 0. 3-D Cartesian version of the axisymmetric (r, z) test of
Garcia-Senz's AxisSPHYNX code.
"""
import numpy as np
import IC_distribute as distribute
import IC_smoothlength as smth
import readtipsy as tip


class setup_mhdloop_cylindrical(object):
    # glass-relaxation target: density step in spherical radius (dICdensdir 4)
    dICdensRsmooth = 0.003
    dICdensprofile = 2
    dICdensdir = 4
    dICdensR = 0.3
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
    deltastep = 0.1
    nsteps = 400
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
    rhodisk = 1.0
    rloop = 0.3

    def __init__(self):
        self.x, self.y, self.z = [], [], []
        self.rho = []

    def create(self, nx, distri=0, vm=0, entry='glassfile', rhodiff=1.0):
        self.rhodisk = self.rhozero * rhodiff
        self.dICdensR = self.rloop
        self.dICdensinner = self.rhodisk
        self.dICdensouter = self.rhozero
        vzero = 2.0                # advection speed along z
        przero = 1.0
        Azero = 1.e-3              # field strength inside the loop
        print('Setup for MHD field loop advection along z: A0', Azero, 'radius', self.rloop,
              'rho', self.rhozero, '/', self.rhodisk, 'pressure', przero)

        L = 1.0
        distribute.setbound(self, -L, L, -L, L, -L, L)
        deltax = self.dxbound / nx
        deltadisk = deltax * (self.rhozero / self.rhodisk)**(1. / 3.)
        if distri == 2:
            gas = tip.readtipsy(entry)[0]
            self.x, self.y, self.z = gas[:, 1], gas[:, 2], gas[:, 3]
        else:
            place = distribute.setcloseddist if distri == 0 else distribute.setrandomdist
            if self.rhodisk == self.rhozero:
                place(self, -L, L, -L, L, -L, L, deltax)
            else:
                # outer medium, then the sphere at its own spacing
                self.rmin2 = self.rloop**2
                place(self, -L, L, -L, L, -L, L, deltax)
                self.rmin2, self.rmax2 = 0, self.rloop**2
                place(self, -L, L, -L, L, -L, L, deltadisk)
                self.rmax2 = 10**22
        x, y, z = (np.asarray(c, dtype=float) for c in (self.x, self.y, self.z))
        self.x, self.y, self.z = x, y, z
        self.npart = self.ngas = len(x)

        totmass = (self.rhozero * self.dxbound * self.dybound * self.dzbound
                   + (self.rhodisk - self.rhozero) * 4. / 3. * np.pi * self.rloop**3)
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

        R = np.hypot(x, y)
        phi = np.arctan2(y, x)
        # zero on the axis, where the azimuthal direction is undefined
        Bphi = np.where(self.inside(x, y, z) & (R > 0.), Azero, 0.)
        self.Bx = -Bphi * np.sin(phi)
        self.By = Bphi * np.cos(phi)
        self.Bz = np.zeros(self.npart)
        self.vx = np.zeros(self.npart)
        self.vy = np.zeros(self.npart)
        self.vz = np.full(self.npart, vzero)
        # a glass keeps the pressure uniform at its own SPH density
        rho_u = gas[:, 7] if distri == 2 else self.rho
        self.u = przero / ((self.gamma - 1.) * rho_u)

    def inside(self, x, y, z):
        return x**2 + y**2 + z**2 < self.rloop**2

    def getrho_vec(self, x, y, z):
        return np.where(self.inside(x, y, z), self.rhodisk, self.rhozero)

    def getrhoi(self, i):
        return float(self.getrho_vec(self.x[i], self.y[i], self.z[i]))
