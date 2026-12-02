## Setup for the magnetic field loop advected through a shear flow
import numpy as np
import IC_distribute as distribute
import IC_smoothlength as smth
import readtipsy as tip
class setup_mhdloopshear(object):
    dICdensRsmooth = 0.003
    dICdensprofile = 2
    dICdensdir = 5
    dICdensR = 0.3
    dICdensinner = 1.0
    dICdensouter = 1.0
    rhoit=0
    inflow=0
    ns=64
    npart=0
    ngas=0
    ndark=0
    nstar=0
    ndim=3
    time=0
    gamma=5./3.
    periodic=1
    deltastep=0.1
    nsteps=200
    freqout=10
    dmsolunit=1.0
    dkpcunit=1.0
    adi=1
    grav=0
    cosmo=0
    molweight=1.0
    shape=2
    mass=[]
    x=[]
    y=[]
    z=[]
    vx=[]
    vy=[]
    vz=[]
    rho=[]
    u=[]
    h=[]
    P=[]
    Bx=[]
    By=[]
    Bz=[]
    Bpsi=[]
    soft=[]
    tform=[]
    metals=[]
    pot=[]
    dxbound=[]
    dybound=[]
    dzbound=[]
    totvol=[]
    rcylmin2= 0
    rmin2= 0
    rcylmax2= 10**22
    rmax2= 10**22
    rhozero=1.0
    rhodisk=2.0
    rloop=0.3
    y0=0.0
    # Shearing box: orbital frequency, shear rate q = -dln(Omega)/dln(R), no
    # vertical tidal force.
    shear_omega = 1.0
    shear_q = 1.5
    shear_vertical_gravity = 0

    def __init__(self):
        pass
    def create(self,nx,distri=0,vm=0,entry='datafiles/alfvenwave128_preglass.00000',rhodiff=1.0):
         #--setup parameters
         cs = 0.6
         q=self.shear_q
         orbvel=self.shear_omega
         przero = 1.0
         self.rhozero = 1.0
         self.rhodisk = self.rhozero*rhodiff
         self.dICdensinner = self.rhodisk
         self.dICdensouter = self.rhozero
         Azero = 1.e-3
         self.rloop = 0.3
         self.dICdensR = self.rloop
         gam1=self.gamma-1
         print('Setup for MHD current loop advection problem')
         print(' Azero        = ',Azero,', rotation speed = ',cs,
                    ' radius of loop   = ',self.rloop,', density = ',self.rhozero,', pressure = ',przero)

         #boundaries
         dz=4*np.sqrt(6)/(nx)
         ymin=-2
         xmin=-0.5
         distribute.setbound(self,xmin,-xmin,ymin,-ymin,-dz,dz)
         deltax = self.dxbound/nx
         deltadisk = deltax*(self.rhozero/self.rhodisk)**(1./3.)
         # the loop is placed (and a glass relaxed) about the origin, then moved to y0
         self.y0=0.0
         if distri==0 or distri==1:
             setdist = distribute.setcloseddist if distri==0 else distribute.setrandomdist
             self.rcylmin2 = self.rloop**2
             setdist(self,xmin,-xmin,ymin,-ymin,-dz,dz,deltax)
             self.rcylmin2 = 0.0
             self.rcylmax2 = self.rloop**2
             setdist(self,xmin,-xmin,ymin,-ymin,-dz,dz,deltadisk)
             self.rcylmax2 = 10**22
         else:
             tgdata,tddata,tsdata,data_header,time=tip.readtipsy(entry);
             self.x=tgdata[:,1]
             self.y=tgdata[:,2]
             self.z=tgdata[:,3]
         self.npart=len(self.x)
         self.ngas=self.npart
         if not self.preglass:
             self.y0=1.0
             self.y=list((np.asarray(self.y)-ymin+self.y0)%self.dybound+ymin)
         self.rho=[self.getrhoi(i) for i in range(self.npart)]
         totmass = (self.rhozero*self.dxbound*self.dybound + (self.rhodisk-self.rhozero)*np.pi*self.rloop**2)*self.dzbound
         self.mass = [totmass/self.npart]*self.npart
         if vm==1:
             print("Varying masses -> ONLY FOR RAND + RELAXING TO GLASS");
             for i in range(0,self.npart,2):
                 dmrat=0.25*self.mass[i]*np.random.rand()
                 self.mass[i]=self.mass[i]+dmrat
                 self.mass[i+1]=self.mass[i+1]-dmrat
         print('npart = ',self.npart,' particle mass = ',self.mass[0],' total mass = ',totmass)
         self.h=smth.getsmooth(self,self.ns)

         for i in range(self.npart):
             radius2 = self.x[i]**2 + (self.y[i]-self.y0)**2
             if (radius2 <= self.rloop**2):
                 self.Bx.append(Azero*(-(self.y[i]-self.y0)/np.sqrt(radius2)))
                 self.By.append(Azero*(self.x[i]/np.sqrt(radius2)))
             else:
                 self.Bx.append(0.)
                 self.By.append(0.)
             self.u.append(przero/(gam1*self.rho[i]))
             self.Bz.append(0.)
             self.vx.append(cs)
             self.vy.append(-q*orbvel*self.x[i])
             self.vz.append(0.)

    def getrhoi(self,i):
        radius2 = self.x[i]**2 + (self.y[i]-self.y0)**2
        if (radius2 <= self.rloop**2):
            return self.rhodisk
        else:
            return self.rhozero
