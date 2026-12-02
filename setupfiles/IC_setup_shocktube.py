## Setup for ORZAG-TANG
import numpy as np
import IC_distribute as distribute
import IC_fixdens as fixdens
import IC_smoothlength as smth
from numba import jit
import readtipsy as tip
class setup_shocktube(object):
    dICdensRsmooth = 0.0
    dICdensprofile = 3
    dICdensdir = 6
    dICdensR = 1.0 
    dICdensinner = 1.0 # calculated depending on mass
    dICdensouter = 1.0
    inflow=0
    rhoit=0
    npart=0
    ngas=0
    ndark=0
    nstar=0
    ndim=3
    time=0
    periodic=1
    freqout=10
    ns=64
    deltastep=0.01
    nsteps=200
    dmsolunit=1.0
    dkpcunit=1.0
    adi=1
    grav=0
    cosmo=0
    molweight=1.0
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
    dxbound=[]
    dybound=[]
    dzbound=[]
    totvol=[]
    rcylmin2= 0
    rmin2= 0
    rcylmax2= 10**22
    rmax2= 10**22
    rightstate=[]
    leftstate=[]
    polyk=0.1
    gamma=5./3.
    xshock=0.0
    shape=0
    tmax=0.2
    ti=2
    
    def __init__(self):
        pass
    def create(self,nx,distri=0,vm=0,entry='datafiles/alfvenwave128_preglass.00000',choice=1):
        #Get shock parameters
         [xleft,xright]=self.choose_shock(choice)
         dxleft = -xleft/nx
         self.xshock = 0.5*(xleft + xright)

         self.dICdensprofile = 3
         self.dICdensdir = 6
         self.dICdensR = self.xshock
         self.dICdensinner = self.leftstate[0]
         self.dICdensouter = self.rightstate[0]
    
         # adjust boundaries to allow space for boundary particles and inflow
         [xleft,xright,ymin,ymax,zmin,zmax,dxright]=self.adjust_shock_boundaries(xleft,xright,dxleft)
        
        
         #3 set domain boundaries - use a longer box in x direction since
         # it is not actually periodic in x
         distribute.setbound(self,self.ti*xleft,self.ti*xright,ymin,ymax,zmin,zmax)
         
         # set limits of the different domains
         xminleft  = np.array([self.ti*xleft,ymin,zmin])
         xmaxleft  = np.array([self.ti*xright,ymax,zmax])
         xminright = np.array([self.ti*xleft,ymin,zmin])
         xmaxright = np.array([self.ti*xright,ymax,zmax])  
             
         #then divide the x axis into two halves at xshock
         xmaxleft[0]  = self.xshock
         xminright[0] = self.xshock
         if(abs(xminleft[0])>abs(xmaxright[0])):
             xmaxright[0]=-xminleft[0]
         else:
             xminleft[0]=-xmaxright[0]
         print(dxleft*nx,xmaxleft[0]-xminleft[0],dxleft,nx)


         print("distri",distri);
         if distri==0:
             distrifunc=distribute.setcloseddist;
         elif distri==1:
             distrifunc=distribute.setrandomdist;

         if distri==0 or distri==1:
             distrifunc(self,xminleft[0],xmaxleft[0],xminleft[1],xmaxleft[1],xminleft[2],xmaxleft[2],dxleft)  # set left half
             # set particle mass
             volume           = np.prod(xmaxleft-xminleft)
             totmass          = volume*self.leftstate[0]
             npart=len(self.x)
             masspart = totmass/npart
             # right half: as many equal-mass particles as its state density needs
             volume  = np.prod(xmaxright - xminright)
             totmass2 = volume*self.rightstate[0]
             self.fill_stretched(distrifunc, xminright, xmaxright, totmass2/masspart, dxright)
             self.npart=len(self.x)
             self.ngas=self.npart
             self.mass = [(totmass+totmass2)/self.npart]*self.npart
             if vm==1:
                 print("Varying masses -> ONLY FOR RAND + RELAXING TO GLASS");
                 for i in range(0,self.npart,2):
                     dmrat=0.25*self.mass[i]*np.random.rand()
                     self.mass[i]=self.mass[i]+dmrat
                     self.mass[i+1]=self.mass[i+1]-dmrat
            
         if distri==2:
             tgdata,tddata,tsdata,data_header,time=tip.readtipsy(entry);
             self.x=tgdata[:,1]
             self.y=tgdata[:,2]
             self.z=tgdata[:,3]
             self.rho=tgdata[:,7]
             self.mass=tgdata[:,0]
             self.npart=len(self.x)
             self.ngas=self.npart
             
         self.h=smth.getsmooth(self,200)
         rhozero = (self.leftstate[0]*np.prod(xmaxleft-xminleft) + self.rightstate[0]*np.prod(xmaxright - xminright)) + np.prod(xmaxright - xminleft)
         
         gam1 = self.gamma - 1.
         if (np.abs(gam1) > 1.e-3):
            uuleft  = self.leftstate[1]/(gam1*self.leftstate[0])
            uuright = self.rightstate[1]/(gam1*self.rightstate[0])
         else:
            # Isothermal presets: the EOS constant is polyk, i.e. P = polyk*rho
            # = c_s^2*rho, so the state PRESSURE entry plays no part (it is dead
            # in Phantom's table too -- #7 carries 0.006 with polyk=0.01).
            # Gasoline's isothermal path freezes u and evaluates
            # P/rho = (dConstGamma-1)*u, so store u in the SAME gamma -> 1
            # convention the .param declares. (self.rho here was a per-particle
            # list, which is neither a state density nor broadcastable: it made
            # every gamma=1 preset raise rather than run.)
            uuleft  = self.polyk/(self.isothermal_gamma - 1.)
            uuright = uuleft
        
        
         for i in range(self.npart):
            delta = self.x[i] - self.xshock
            lim=self.dxbound*0.4
            if (delta > 0.):
                if(self.x[i]>lim):
                   self.vx.append(self.rightstate[2]*np.exp(-8*(self.x[i]-lim)))
                   self.vy.append(self.rightstate[3]*np.exp(-8*(self.x[i]-lim)))
                   self.vz.append(self.rightstate[4]*np.exp(-8*(self.x[i]-lim)))
                else:
                   # State velocities verbatim (matches lattice mode, where
                   # rho_i equals the state density so any ratio is 1). Do NOT
                   # scale by self.rho here: for a glass IC that column is the
                   # relaxer's SPH estimate carrying a ~+7% kernel bias, and
                   # the old mixed conventions (rho_i/rho_l left, rho_r/rho_i
                   # right) turned that bias into a net bulk drift of the tube.
                   self.vx.append(self.rightstate[2])
                   self.vy.append(self.rightstate[3])
                   self.vz.append(self.rightstate[4])
                #if distri==2:
                #    uuright=self.rightstate[1]/(gam1*self.rho[i])
                self.u.append(uuright)
                self.Bx.append(self.rightstate[5])
                self.By.append(self.rightstate[6])
                self.Bz.append(self.rightstate[7])
            else:
                if(self.x[i]<-lim):
                   self.vx.append(self.leftstate[2]*np.exp(8*(lim+self.x[i])))
                   self.vy.append(self.leftstate[3]*np.exp(8*(lim+self.x[i])))
                   self.vz.append(self.leftstate[4]*np.exp(8*(lim+self.x[i])))
                else:
                   # State velocities verbatim -- see the right-side comment.
                   self.vx.append(self.leftstate[2])
                   self.vy.append(self.leftstate[3])
                   self.vz.append(self.leftstate[4])
                #if distri==2:
                #    uuleft=self.leftstate[1]/(gam1*self.rho[i])
                self.u.append(uuleft)
                self.Bx.append(self.leftstate[5])
                self.By.append(self.leftstate[6])
                self.Bz.append(self.leftstate[7])

    def fill_stretched(self, distrifunc, lo, hi, ntarget, delta):
        """Fill the box lo..hi with about ntarget particles: the placement's own y/z rows at
        spacing delta, and as many x columns as ntarget needs, stretched in x to the box."""
        n0 = len(self.x)
        # one x column (a 1.25*delta slab) gives the placement's particles per column
        distrifunc(self, lo[0], lo[0] + 1.25*delta, lo[1], hi[1], lo[2], hi[2], delta)
        ncross = len(self.x) - n0
        for a in (self.x, self.y, self.z, self.rho):
            del a[n0:]
        ncol = max(1, int(round(ntarget/ncross)))
        # the quarter-spacing margin keeps ncol columns under rounding (lattices) and truncation (random)
        width = (ncol + 0.25)*delta
        distrifunc(self, lo[0], lo[0] + width, lo[1], hi[1], lo[2], hi[2], delta)
        stretch = (hi[0] - lo[0])/width
        for i in range(n0, len(self.x)):
            self.x[i] = lo[0] + (self.x[i] - lo[0])*stretch

    def adjust_shock_boundaries(self,xleft,xright,dxleft):
            vxleft=self.leftstate[2]
            vxright=self.rightstate[2]
            densleft=self.leftstate[0]
            densright=self.rightstate[0]
            tmax=self.tmax
            dxright = dxleft*(densleft/densright)**(1./3) # NB: dxright here is only approximate
             # try to give y boundary that is a multiple of 6 particle spacings in the low density part
            fac = -8*(int(1.99*2./6.) + 1)*max(dxleft,dxright)
            print("FACTOR",fac)
            self.dICdensRsmooth = np.abs(fac*0.05);
            ymin   = fac*np.sqrt(0.75)
            zmin   = fac*np.sqrt(6.)/3.
            ymax  = -ymin
            zmax  = -zmin
            return xleft,xright,ymin,ymax,zmin,zmax,dxright
        
        #-----------------------------------------------------------------------
        #+
        #  Choose which shock tube problem to set up
        #+
        #-----------------------------------------------------------------------
    def choose_shock (self,choice):
        
        #--set default file output parameters
            xleft  = -0.500
            yleft  = 0.0
            zleft  = 0.0
            xright = 0.0
            yright = 0.0
            zright = 0.0
            const  = np.sqrt(4.*np.pi)
            
            #--list of shocks
            
            # shocks(:) = 'none'
            # shocks(1) = 'Sod shock'
            # shocks(2) = 'Ryu 1a'
            # shocks(3) = 'Ryu 1b'
            # shocks(4) = 'Ryu 2a'
            # shocks(5) = 'Ryu 2b'
            # shocks(6) = 'Brio-Wu (Ryu 5a)'
            # shocks(7) = 'C-shock'
            # shocks(8) = 'Steady shock'
            #[dens,press,vx,vy,vz,bx,by,bz]
            if(choice==1):
                #--Sod shock
                shocktype = "Sod shock"
                self.gamma      = 5./3.
                self.deltastep=0.002
                self.nsteps=100
                self.leftstate  = [1.000,1.0,0.,0.,0.,0.,0.,0.]
                self.rightstate = [0.125,0.1,0.,0.,0.,0.,0.,0.]
            elif(choice==2):
                #--Ryu et al. shock 1a
                shocktype = "Ryu et al. shock 1a"
                self.tmax = 0.08
                self.deltastep=0.00008
                self.nsteps=1000
                self.freqout=100
                self.ti=4
                self.gamma      =   5./3.
                self.leftstate  = [1.,20.,10.,0.,0.,5./const,5./const,0.]
                self.rightstate = [1.,1.,-10.,0.,0.,5./const,5./const,0.]
            elif(choice==3):
                #--Ryu et al. shock 1b
                shocktype = "Ryu et al. shock 1b"
                self.gamma      =  5./3.
                self.deltastep=0.0003
                self.nsteps=200
                self.leftstate  = [1.0,1. ,0.,0.,0.,5./const,5./const,0.]
                self.rightstate = [0.1,10.,0.,0.,0.,5./const,2./const,0.]
            elif(choice==4):
                #--Ryu et al. shock 2a
                shocktype  = "Ryu et al. shock 2a"
                self.deltastep=0.002
                self.nsteps=100
                self.gamma      = 5./3.
                self.leftstate  = [1.08,0.95,1.2,0.01,0.5,2./const,3.6/const,2./const]
                self.rightstate = [1.  ,1.  ,0. ,0.  ,0. ,2./const,4.0/const,2./const]
            elif(choice==5):
                #--Ryu et al. shock 2b
                shocktype = "Ryu et al. shock 2b"
                self.gamma      = 5./3.
                self.deltastep=0.00035
                self.nsteps=100
                self.leftstate  = [1.0,1. ,0.,0.,0.,3./const,6./const,0.]
                self.rightstate = [0.1,10.,0.,2.,1.,3./const,1./const,0.]
            elif(choice==6):
                #--Brio-Wu shock
                shocktype = "Brio/Wu (Ryu/Jones shock 5a)"
                self.gamma      = 2.0
                self.deltastep=0.001
                self.nsteps=100
                self.leftstate  = [1.000,1.0,0.,0.,0.,0.75, 1.,0.]
                self.rightstate = [0.125,0.1,0.,0.,0.,0.75,-1.,0.]
            elif(choice==7):
                #--C-shock
                shocktype = "C-shock"
                self.deltastep=0.0008
                self.nsteps=1000
                self.gamma      =  1.0
                self.polyk      =  0.01
                self.leftstate  = [1.,0.006, 4.45,0.,0.,1./np.sqrt(2.),1./np.sqrt(2.),0.]
                self.rightstate = [1.,0.006,-4.45,0.,0.,1./np.sqrt(2.),1./np.sqrt(2.),0.]
                xleft      = -4.00
            elif(choice==8):
                #--Steady shock (Falle 2003)
                #nx         = 512
                self.deltastep=0.0008
                self.nsteps=1000
                self.polyk      = 0.01
                self.gamma      =  1.0
                self.leftstate  = [1.7942,0.017942,-0.9759,-0.6561,0.,1.,1.74885,0.]
                self.rightstate = [1.    ,0.01    ,-1.7510, 0.    ,0.,1.,0.6    ,0.]
                xleft      = -2.0
                #Toth 2000 shocktube
            elif(choice==9): 
                self.gamma      = 5./3.
                self.tmax = 0.04
                self.deltastep=0.00008
                self.nsteps=1000
                self.leftstate  = [1.,20.,10.,0.,0.,5./const,5/const, 0.]
                self.rightstate = [1.,1.,-10.,0.,0.,5./const,5./const, 0.]
                #MHD discontinuity shocktube
            elif(choice==10): 
                #--MHD discontinuity: B_x itself jumps 20/sqrt(4pi) ->
                #  5/sqrt(4pi), so the IC carries a real div B error at x=0.
                #  That is the point of the test -- it is the divergence
                #  cleaning that has to remove it -- but it also means the
                #  preset needs its OWN timing.  On the class default
                #  (0.01 x 200 = t 2.0) the first output at t=0.1 is already
                #  past the window in which the tube is a clean pair of Riemann
                #  problems: with c_f = 8.03 on the strong-field side the
                #  central fan meets its periodic image at |x| = L/4 at
                #  t = 0.062.  Run to t = 0.05 instead, 10 outputs.
                shocktype = "MHD discontinuity"
                self.gamma      = 5./3.
                self.tmax = 0.05
                self.deltastep = 0.0005
                self.nsteps = 100
                self.freqout = 10
                self.leftstate  = [1.,1.,0.,0.,0.,20./const,20./const, 0.]
                self.rightstate = [1.,1.,0.,0.,0.,5./const,5./const, 0.]
            elif(choice==11):
                #--strong blast (Toro test 3 variant): a 1000 -> 0.1 pressure
                #  jump at equal density, so c_s = 37.4 on the left.  Needs its
                #  OWN timing: on the class default (0.01 x 200 = t 2.0) every
                #  snapshot lands long after the fan has met its periodic image
                #  at |x| = L/4 (t = L/(2 c_s) = 0.0134), and the Courant-limited
                #  run costs ~150x more than the test needs.
                shocktype = "strong blast"
                self.gamma = 1.4
                self.tmax = 0.012
                self.deltastep = 0.00012
                self.nsteps = 100
                self.leftstate  = [1.,1000.,0.,0.,0.,0.,0., 0.]
                self.rightstate = [1.,0.1,0.,0.,0.,0.,0., 0.]
            elif(choice==12):
                #--fast/slow shock (Ryu & Jones 1995); SPLASH exact_mhdshock #2
                #  B in RAW units (Bx=By=1), matching the SPLASH reference table
                shocktype = "fast slow shock"
                self.gamma      = 5./3.
                self.tmax = 0.15
                self.deltastep=0.0015
                self.nsteps=100
                self.leftstate  = [1.0,1.0,0.,0.,0.,1.0,1.0,0.]
                self.rightstate = [0.2,0.1,0.,0.,0.,1.0,0.0,0.]
            elif(choice==13):
                #--isothermal MHD shock (Balsara 1998); SPLASH exact_mhdshock #4
                #  isothermal with cs^2 = 1 (polyk=1 -> P=rho)
                shocktype = "isothermal B98"
                self.gamma      = 1.0
                self.polyk      = 1.0
                self.tmax = 0.2
                self.deltastep=0.002
                self.nsteps=100
                self.leftstate  = [1.08,1.08,1.2,0.01,0.5,2./const,3.6/const,2./const]
                self.rightstate = [1.0 ,1.0 ,0. ,0.  ,0. ,2./const,4.0/const,2./const]
            elif(choice==14):
                #--Mach 25 shock (Dai & Woodward 1994); SPLASH exact_mhdshock #6
                shocktype = "Mach 25 DW94"
                self.gamma      = 5./3.
                self.tmax = 0.03
                self.deltastep=0.0001
                self.nsteps=300
                self.freqout=30
                self.leftstate  = [1.0,1.0, 36.87,-0.1546,-0.03864,4./const,4./const,1./const]
                self.rightstate = [0.1,1.0,-36.87, 0.    , 0.     ,4./const,4./const,1./const]
            elif(choice==15):
                #--two-rarefaction (Ryu & Jones 1995); SPLASH exact_mhdshock #5
                #  perpendicular field (Bx=0, By=1 raw), symmetric diverging flow
                shocktype = "rarefaction"
                self.gamma      = 5./3.
                self.tmax = 0.1
                self.deltastep=0.001
                self.nsteps=100
                self.leftstate  = [1.0,1.0,-1.0,0.,0.,0.,1.0,0.]
                self.rightstate = [1.0,1.0, 1.0,0.,0.,0.,1.0,0.]
            elif(choice==16 or choice==17 or choice==18):
                #--Weak hydro shock series (B=0), uniform density with a pure
                #  pressure jump, so shock strength is set by one number.  Fills
                #  the gap between Sod (choice 1) and the strong blast (11):
                #  nothing else in this list is both hydro and weak.  Used to
                #  test whether an AV shock TRIGGER (e.g. RECON_DIVGATE, which
                #  fires on h|div v| > K c) still detects a weak shock.
                pratio = {16: 1.2, 17: 2.0, 18: 5.0}[choice]
                shocktype = "weak shock p%g" % pratio
                self.gamma      = 5./3.
                self.deltastep  = 0.002
                self.nsteps     = 100
                self.leftstate  = [1.0, pratio, 0.,0.,0., 0.,0.,0.]
                self.rightstate = [1.0, 1.0,    0.,0.,0., 0.,0.,0.]
            elif(choice==19):
                #--Brio-Wu (choice 6) with every B component scaled by 1e-3:
                #  beta = 1.3e6 left, 1.3e5 right, so the field is passive and
                #  v_A ~ 1e-3 c_s.  Tests whether the artificial resistivity
                #  still acts on the shock and on the By sign flip at the
                #  contact when its signal speed is the Alfven speed.
                shocktype = "weak field Brio-Wu"
                self.gamma      = 2.0
                self.deltastep=0.001
                self.nsteps=100
                self.leftstate  = [1.000,1.0,0.,0.,0.,0.75e-3, 1.e-3,0.]
                self.rightstate = [0.125,0.1,0.,0.,0.,0.75e-3,-1.e-3,0.]

            # gamma = 1 presets (C-shock, steady shock, isothermal B98) are
            # ISOTHERMAL: run them on Gasoline's runtime bGasIsothermal (u
            # frozen) at gamma -> 1, which gives P = rho*c_s^2 and the
            # isothermal signal speed -- bGasAdiabatic with dConstGamma = 1
            # exactly would make the gas PRESSURELESS.  gamma_eos is the storage
            # gamma for the u -> T write, for the same reason: at gamma = 1
            # duTFac = (gamma-1)*mu/R vanishes and convertfromcodeunits would
            # zero the thermal field on its way into the tipsy file.
            if (np.abs(self.gamma - 1.) <= 1.e-3):
                self.adi = 0
                self.isothermal_gamma = 1.0000000001
                self.gamma_eos = self.isothermal_gamma

            if (abs(xright)  < np.finfo(float).eps):
                  xright  = -xleft
            return xleft,xright
         
    def getrhoi(self,i):
        
        if (self.x[i]<self.xshock):
            return self.leftstate[0]
        else:
            return self.rightstate[0]
                           
