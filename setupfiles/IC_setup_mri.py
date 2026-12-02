## Setup for the magnetorotational instability (MRI) shearing box
from math import erf
import numpy as np
import random
import IC_distribute as distribute
import IC_fixdens as fixdens
import IC_smoothlength as smth
import readtipsy as tip
class setup_mri(object):
    dICdensRsmooth = 0.1
    dICdensprofile = 1
    dICdensdir = 1
    dICdensR = 1.0 
    dICdensinner = 1.0 # calculated depending on mass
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
    gamma=1.00001
    shape=2
    periodic=1
    grav=1
    cosmo=0
    molweight=1.0
    deltastep=1.0
    nsteps=200
    freqout=20
    dmsolunit=1.0
    dkpcunit=1.0
    adi=0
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
    stratified = 1
    adiabatic = 0
    Binvert = 0
    netflux = 0
    H = 1.0
    glass_density_table = None
    # Shearing box: orbital frequency, shear rate q = -dln(Omega)/dln(R), and
    # the vertical tidal force (on for the stratified case).
    shear_omega = 1.0
    shear_q = 1.5
    shear_vertical_gravity = 0
    def __init__(self):
        pass
    def create(self,nx,distri=0,vm=0,entry='datafiles/alfvenwave128_preglass.00000',case=2):
         #--setup parameters
         q=self.shear_q
         orbvel=self.shear_omega
         m=4
         #B0=np.sqrt(15)/(8*np.pi*m)
         self.rhozero = 1.0
         #boundaries    
         #dz = 6*deltax
 #        deltax = 1.0/nx
 #        deltadisk = deltax*(rhozero/rhodisk)**(1./3.)
 #        nxdisk=(2*rdisk)/deltadisk+(1.0-2*rdisk)
         self.H=1.0
         xmin=-self.H/2
         if case==1: # thin unstratified nonetflux
             dz=2*np.sqrt(6)/(nx)
             ymin=xmin
             self.stratified = 0
             self.Binazi = 0
             self.netflux = 0
             beta=400
         elif case==2: # regular unstratified nonetflux
             dz=-xmin
             ymin=-np.pi*dz
             #ymin=-dz
             self.stratified = 0
             self.Binazi = 0
             self.netflux = 0
             beta=400
         elif case==3: # tall unstratified nonetflux
             dz=-4.0*xmin
             ymin=-dz
             self.stratified = 0
             self.Binazi = 0
             self.netflux = 0
             beta=400
         elif case==4: #stratified netflux
             dz=(self.H/2)*4
             xmin=-np.sqrt(2)*(self.H/2)
             ymin=4.0*xmin
             self.stratified = 1
             self.Binazi = 1
             self.netflux = 1
             beta=400
         elif case==5: #unstratified netflux
             dz=-xmin
             ymin=6.28*xmin
             self.stratified = 0
             self.Binazi = 0
             self.netflux = 1
             beta=400
         elif case==6: # regular unstratified nonetflux
             dz=-xmin
             ymin=-np.pi*dz
             self.stratified = 0
             self.Binazi = 1
             self.netflux = 0
             beta=400
         elif case==7:
             dz=-xmin
             ymin=-dz
             self.stratified = 0
             self.Binazi = 0
             self.netflux = 0
             beta=400
         elif case==8: #unstratified netflux tall
             dz=-4.0*xmin
             ymin=-dz
             self.stratified = 0
             self.Binazi = 0
             self.netflux = 1
             beta=400
         self.shear_vertical_gravity = self.stratified

         if self.adiabatic==1:
                 cs=np.sqrt(self.gamma)
                 gam1=self.gamma-1
                 przero=self.rhozero
                 uzero=przero/(gam1*self.rhozero)
                 B0=np.sqrt(2*przero/beta)
         else:
             cs=1.0
             gam1=self.gamma-1
             przero=1.0
             uzero=przero/(gam1*self.rhozero)
             print("UZERO",uzero)
             B0=np.sqrt(2*przero/beta)
             
         distribute.setbound(self,xmin,-xmin,ymin,-ymin,-dz,dz)
         deltax = self.dxbound/nx
         if self.stratified==1:
             # Gaussian profile in z: the stretch map's input and, as an |z|
             # table, the glass relaxer's target
             zgrid = np.linspace(-dz,dz,20001)
             self.glass_density_table = (zgrid[10000:].copy(),self.getrho(zgrid[10000:]),'z')
         if distri==0:
             distribute.setcloseddist(self,xmin,-xmin,ymin,-ymin,-dz,dz,deltax)
         elif distri==1:
             distribute.setrandomdist(self,xmin,-xmin,ymin,-ymin,-dz,dz,deltax)
         else:
             tgdata,tddata,tsdata,data_header,time=tip.readtipsy(entry);
             self.x=tgdata[:,1]
             self.y=tgdata[:,2]
             self.z=tgdata[:,3]
         if self.stratified==1 and distri!=2 and not self.preglass:
             # a glass arrives relaxed in the profile; the pre-glass seed stays uniform
             fixdens.set_density_profile(self,-dz,dz,rhotab=self.getrho(zgrid),xtab=zgrid,icoord=2)
         self.npart=len(self.x)
         self.ngas=self.npart
         self.rho=[self.getrhoi(i) for i in range(self.npart)]
         if self.stratified==1:
             totmass = self.rhozero*self.H*np.sqrt(2*np.pi)*erf(dz/(np.sqrt(2)*self.H))*self.dxbound*self.dybound
         else:
             totmass = self.rhozero*self.dxbound*self.dybound*self.dzbound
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
             if self.preglass:
                 self.Bx.append(0.)
                 self.By.append(0.)
                 self.Bz.append(0.)
                 rand= random.uniform(-0.2*cs,0.2*cs)
                 rand2= random.uniform(-0.2*cs,0.2*cs)
                 rand3= random.uniform(-0.2*cs,0.2*cs)
                 self.vx.append(rand)
                 self.vy.append(rand2)
                 #self.vy.append(-q*orbvel*self.x[i])
                 self.vz.append(rand3)
                 self.u.append(uzero)
             else:
                 if self.netflux == 1:
                     Bterm=B0
                 else:                    
                     Bterm=B0*np.sin(2*np.pi*self.x[i]/self.H)
                 self.Bx.append(0.)
                 if self.Binazi == 1:
                     self.By.append(Bterm)
                     self.Bz.append(0.) 
                 else:                                      
                     self.By.append(0.)
                     self.Bz.append(Bterm)
                 if self.stratified==1:
                     self.u.append(cs/(gam1))
                 else:
                     self.u.append(uzero)
                 rand= random.uniform(-0.01*cs,0.01*cs)
                 rand2= random.uniform(-0.01*cs,0.01*cs)
                 self.vx.append(rand)
                 self.vy.append(-q*orbvel*self.x[i])
                 self.vz.append(rand2)

             
    def getrhoi(self,i):
        if(self.stratified==1):
            return self.rhozero*np.exp(-self.z[i]**2/(2*self.H**2))
        else:
            return self.rhozero
        
    def getrho(self,x):
        if(self.stratified==1):
            return self.rhozero*np.exp(-x**2/(2*self.H**2))
        else:
            return self.rhozero
