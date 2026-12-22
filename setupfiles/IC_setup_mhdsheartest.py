## Setup for the shearing-box (sliding patch) tests: a thin slab
## x in [-0.5,0.5], y in [-2,2] in Hill's equations with shear rate q and
## orbital frequency Omega. Each case has an exact solution, which
## IC_analysis_mhdsheartest.py compares with:
##   0  a weak field loop advected through the shearing x boundary: the shear
##      stretches it, E_mag(t)/E_mag(0) = 1 + (q Omega t)^2/2
##   1  the steady uniform shear flow v_y = -q Omega x, with a uniform
##      B_z = B0 (B0 = 0: the zero-field control): it stays steady
##   2  a uniform velocity offset amp*c_s in x and a uniform B_x = B0: the box
##      means <v_x> and <v_y + q Omega x> oscillate at the epicyclic frequency
##      kappa^2 = 2(2-q)Omega^2, <B_y> = -q Omega B0 t, <B_x>, <B_z> constant
##   3  a linear compressible hydro shearing wave (Johnson & Gammie 2005)
##   4  a linear compressible MHD shearing wave in a uniform B_y = B0
## The waves start as dv_x = amp*c_s cos(k_x x + k_y y) with k_x = -4 pi/Lx,
## k_y = 2 pi*2/Ly; k_x(t) = k_x + q Omega k_y t swings through 0 at
## t = 4/(q Omega) and the runs end at twice that.
import numpy as np
import IC_distribute as distribute
import IC_smoothlength as smth
import readtipsy as tip
class setup_mhdsheartest(object):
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
    # vertical tidal force (create() sets the first two).
    shear_omega = 1.0
    shear_q = 1.5
    shear_vertical_gravity = 0
    CASES = {0: 'loop', 1: 'steady', 2: 'epicycle', 3: 'hydro shearing wave',
             4: 'MHD shearing wave'}
    # wave numbers of cases 3 and 4 (in units of 2 pi/L)
    nkx = -2
    nky = 2

    def __init__(self):
        pass
    def create(self,nx,distri=0,vm=0,entry='datafiles/alfvenwave128_preglass.00000',
               case=0,q=1.5,omega=1.0,amp=0.0,rhodiff=1.0,B0=0.0):
         case=int(case)
         if case not in self.CASES:
             raise ValueError('mhdsheartest: unknown case %d (choose from %s)'
                              % (case, self.CASES))
         self.case=case
         self.shear_q=q
         self.shear_omega=omega
         #--setup parameters
         cs = 0.6   # the loop's advection speed in x
         orbvel=omega
         przero = 1.0
         self.rhozero = 1.0
         if case != 0:
             rhodiff = 1.0   # the other cases are uniform
         self.rhodisk = self.rhozero*rhodiff
         self.dICdensinner = self.rhodisk
         self.dICdensouter = self.rhozero
         Azero = amp if (case == 0 and amp != 0) else 1.e-3
         self.rloop = 0.3
         self.dICdensR = self.rloop
         gam1=self.gamma-1
         csound = np.sqrt(self.gamma*przero/self.rhozero)
         if amp == 0:
             amp = {0: Azero, 1: 0.0, 2: 0.1, 3: 0.01, 4: 0.01}[case]
         if case == 4 and B0 == 0:
             B0 = 0.5
         self.amp=amp
         self.B0=B0
         # run length: the loop to strain q Omega t = 3; five orbits of the
         # steady flow; three epicycles; the waves to twice the swing time
         kappa = np.sqrt(2*(2-q))*omega
         tend = {0: 3.0/(q*omega), 1: 5*2*np.pi/omega, 2: 3*2*np.pi/kappa,
                 3: 8.0/(q*omega), 4: 8.0/(q*omega)}[case]
         self.nsteps = {0: 40, 1: 200, 2: 120, 3: 160, 4: 160}[case]
         self.deltastep = tend/self.nsteps
         self.freqout = {0: 2, 1: 10, 2: 2, 3: 4, 4: 4}[case]
         print('Setup for the shearing-box test case %d (%s): q = %g, Omega = %g, amplitude %g, B0 %g, t_end %g'
               % (case, self.CASES[case], q, omega, amp, B0, tend))
         if case == 0:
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
         if (distri==0 or distri==1) and case != 0:
             setdist = distribute.setcloseddist if distri==0 else distribute.setrandomdist
             setdist(self,xmin,-xmin,ymin,-ymin,-dz,dz,deltax)
         elif distri==0 or distri==1:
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
         if not self.preglass and case == 0:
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

         kx = 2*np.pi*self.nkx/self.dxbound
         ky = 2*np.pi*self.nky/self.dybound
         for i in range(self.npart):
             self.u.append(przero/(gam1*self.rho[i]))
             self.vy.append(-q*orbvel*self.x[i])
             self.vz.append(0.)
             if case == 0:
                 radius2 = self.x[i]**2 + (self.y[i]-self.y0)**2
                 if (radius2 <= self.rloop**2):
                     self.Bx.append(Azero*(-(self.y[i]-self.y0)/np.sqrt(radius2)))
                     self.By.append(Azero*(self.x[i]/np.sqrt(radius2)))
                 else:
                     self.Bx.append(0.)
                     self.By.append(0.)
                 self.Bz.append(0.)
                 self.vx.append(cs)
             elif case == 1:
                 self.Bx.append(0.)
                 self.By.append(0.)
                 self.Bz.append(B0)
                 self.vx.append(0.)
             elif case == 2:
                 self.Bx.append(B0)
                 self.By.append(0.)
                 self.Bz.append(0.)
                 self.vx.append(amp*csound)
             else:
                 self.Bx.append(0.)
                 self.By.append(B0 if case == 4 else 0.)
                 self.Bz.append(0.)
                 self.vx.append(amp*csound*np.cos(kx*self.x[i] + ky*self.y[i]))

    def getrhoi(self,i):
        radius2 = self.x[i]**2 + (self.y[i]-self.y0)**2
        if (radius2 <= self.rloop**2):
            return self.rhodisk
        else:
            return self.rhozero
