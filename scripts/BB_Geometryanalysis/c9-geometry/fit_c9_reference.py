#!/usr/bin/env python
"""Fit a ninefold basal-body reference from 3D RELION particle tracks.

Inputs: STARs with XYZ coordinates, orientations, area IDs and tube IDs.
Writes: standard_centriole_C9.star and reference_contract.json, not a density map.

Run from analysis/:
    python -B c9-geometry/fit_c9_reference.py --input-dir input/c9 --output-dir outputs/c9 --pixel-size 3

Use --model-json to regenerate the reference from a saved fit.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
import argparse,csv,glob,hashlib,json,math,sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as tdist
import starfile
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# ======================== User-editable parameters ========================
# Direct execution uses these values. CLI flags override the corresponding value.
# Paths are relative to the current working directory, NOT a private project tree.
INPUT_STAR_GLOB = 'input/*.star'
OUTPUT_DIRECTORY = 'topology_output_joint'
OUTPUT_STAR_FILENAME = 'standard_centriole_C9.star'
PIXEL_SIZE_ANGSTROM = 3.0
C9_ORDER = 9
PARTICLE_PERIOD_PIXELS = None          # None: estimate from all qualifying BBs.
REFERENCE_LENGTH_QUANTILE = 0.60
REFERENCE_LENGTH_MODE = 'coverage'   # Selected observed metric quantile | core.
REFERENCE_LENGTH_ESTIMATOR = 'axis-span'  # axis-span | track-coverage (legacy).
REFERENCE_LENGTH_AXIS = 'primary'    # primary geometry axis when available, explicit PCA fallback; or pca for all BBs.
INPUT_CENSORING_STATUS = 'not-assessed'  # Set known-present when view/lamella truncation is known.
REFERENCE_LENGTH_NM = None
MINIMUM_PARTICLES_PER_TUBE = 4
MINIMUM_TRACKS_PER_GEOMETRY_BB = 3
AXIS_METHOD = 'global'                # global circular surface | pca compatibility.
RADIUS_POLYNOMIAL_DEGREE = 2           # This release validates quadratic R only.
PHASE_POLYNOMIAL_DEGREE = 1            # Common physical linear slew rate.
ROLL_POLYNOMIAL_DEGREE = 1             # Common physical linear radial-roll rate.
GEOMETRY_LOSS = 'huber'
SAMPLING_METRIC = 'axial'              # axial reproduces legacy v3 sampling semantics.
BB_BOOTSTRAP_REPLICATES = 20000
LENGTH_BOOTSTRAP_REPLICATES = 10000
LENGTH_BOOTSTRAP_RANDOM_SEED = 1729
RANDOM_SEED = 20261014
DIAGNOSTICS = 'full'                  # basic | full; full adds per-track and block CV.
MAKE_PLOTS = True
RUN_SYNTHETIC_SELF_TEST = False
# Registration is deliberately fixed: each BB observed midpoint, no length stretch.
# No anchor-star/rot-knots: they belong to the old single-anchor estimator.
# ==========================================================================
VERSION = '1.1.0-rc1'
SCALE = 200.0                         # Common numerical scale in nm, never BB length.
COORD = ['rlnCoordinateX','rlnCoordinateY','rlnCoordinateZ']
ANGLES = ['rlnAngleRot','rlnAngleTilt','rlnAnglePsi']


# ---- Geometric and pose numerical core ----
def unit(v):
    v=np.asarray(v,float);n=np.linalg.norm(v)
    if n<1e-12:raise ValueError('zero direction')
    return v/n

def rz(x):
    c,s=np.cos(x),np.sin(x);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def ry(x):
    c,s=np.cos(x),np.sin(x);return np.array([[c,0,s],[0,1.,0],[-s,0,c]])

def pose(e):
    r,t,p=np.deg2rad(e);return rz(-p)@ry(-t)@rz(-r)

def pose_euler(R):
    t=np.arctan2(np.hypot(R[0,2],R[1,2]),R[2,2])
    if abs(np.sin(t))>1e-10:
        p=np.arctan2(R[1,2],-R[0,2]);Q=(rz(-p)@ry(-t)).T@R;r=np.arctan2(-Q[1,0],Q[0,0])
    else:
        r=0.;p=np.arctan2(-R[1,0],R[0,0]) if R[2,2]>0 else np.arctan2(R[1,0],-R[0,0])
    return np.rad2deg([r,t,p])

def frame(a):
    s=np.eye(3)[np.argmin(abs(a))];ex=unit(s-a*(s@a));return ex,unit(np.cross(a,ex))

def angle(a,b):return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))))

def roll_from_matrix(R,r):
    t=R[:,2];y=-r+t*(r@t)
    if np.linalg.norm(r)<1e-10 or np.linalg.norm(y)<1e-8*np.linalg.norm(r):raise ValueError('degenerate pose/radial frame')
    y=unit(y);x=np.cross(y,t);return float(np.arctan2(R[:,0]@y,R[:,0]@x))

@dataclass
class Track:
    source:str
    area_id:float
    tube_id:float
    points:np.ndarray
    angles:np.ndarray
    row_ids:np.ndarray
    tangent:np.ndarray
    pose_direction_QC:dict

def make_track(src,area,tid,p,e,ids):
    _,_,vh=np.linalg.svd(p-p.mean(0),full_matrices=False);a=unit(vh[0]);ts=np.array([pose(x)[:,2] for x in e])
    med=np.median(ts,axis=0);norm=np.linalg.norm(med)
    if norm<.5:raise ValueError('pose Z directional consensus weak')
    if a@med<0:a=-a
    dots=ts@a
    return Track(str(src),float(area),float(tid),p,e,np.asarray(ids),a,{'poseZ_median_norm':float(norm),'poseZ_dot_PCA_min_median_max':np.quantile(dots,[0,.5,1]).tolist(),'reverse_poseZ_points':int((dots<0).sum())})

def mean_axis(tr):
    a=unit(np.mean([t.tangent for t in tr],axis=0))
    if min(a@t.tangent for t in tr)<.5:raise ValueError('inconsistent track tangent directions')
    return a

def weights(ids):
    counts={i:np.sum(ids==i) for i in np.unique(ids)}
    w=np.array([1/counts[i] for i in ids],float);return w/w.sum()

def wmedian(x,w):
    ix=np.argsort(x,kind='stable');xx=x[ix];ww=w[ix];k=np.searchsorted(np.cumsum(ww),sum(ww)*.5);return float(xx[min(k,len(xx)-1)])

def arrays(tr,a,q=None,L=None,window=None):
    p=np.vstack([t.points for t in tr]);ids=np.concatenate([np.repeat(i,len(t.points)) for i,t in enumerate(tr)])
    if q is None:
        ref=p.mean(0);q=ref+min((p-ref)@a)*a
    z=(p-q)@a
    if L is None:L=float(np.ptp(z))
    if L<=1e-8:raise ValueError('zero axis span')
    mask=np.ones(len(z),bool) if window is None else (z>=window[0])&(z<=window[1])
    for i in np.unique(ids):
        if np.sum(mask&(ids==i))<4:mask[ids==i]=False
    if len(np.unique(ids[mask]))<3:raise ValueError('fewer than 3 usable distinct tracks')
    return p[mask],ids[mask],z[mask],q,L,mask

def algebraic_center(xy):
    sh=xy.mean(0);sc=max(np.sqrt(np.mean(np.sum((xy-sh)**2,axis=1))),1e-8);v=(xy-sh)/sc
    A=np.c_[2*v,np.ones(len(v))];b=np.sum(v*v,axis=1);s,_,r,_=np.linalg.lstsq(A,b,rcond=None)
    return sh+sc*s[:2] if r==3 else sh

def geometry_fit(tr,a,degree=2,loss='huber',q=None,L=None,window=None,fixed_center=None):
    a=unit(a);ex,ey=frame(a);p,ids,z,q,L,mask=arrays(tr,a,q,L,window);rel=p-q;xy=np.c_[rel@ex,rel@ey];w=weights(ids);A=np.vander(z/L,degree+1)
    fixed=fixed_center is not None
    cc=np.array([(fixed_center-q)@ex,(fixed_center-q)@ey]) if fixed else algebraic_center(xy)
    def init(c):return np.r_[c,np.linalg.lstsq(A*np.sqrt(w)[:,None],np.linalg.norm(xy-c,axis=1)*np.sqrt(w),rcond=None)[0]]
    def unpack(b):return (cc,b) if fixed else (b[:2],b[2:])
    def res(b):
        c,k=unpack(b);return np.linalg.norm(xy-c,axis=1)-A@k
    initial=init(cc)[2:] if fixed else init(cc)
    sol=least_squares(lambda b:np.sqrt(w)*res(b),initial,xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=1000)
    beta=sol.x;r=res(beta);center=wmedian(r,w);cut=max(1.345*1.4826*wmedian(abs(r-center),w),1e-6)
    eff=w.copy();converged=loss=='wls'
    for iteration in range(150 if loss=='huber' else 1):
        eff=w if loss=='wls' else w*np.minimum(1,cut/np.maximum(abs(res(beta)),1e-15))
        nxt=least_squares(lambda b:np.sqrt(eff)*res(b),beta,xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=600)
        change=max(abs(nxt.x-beta));beta=nxt.x;sol=nxt
        if change<2e-7:converged=True;break
    c,k=unpack(beta);dist=np.linalg.norm(xy-c,axis=1);r=res(beta);eff=w if loss=='wls' else w*np.minimum(1,cut/np.maximum(abs(r),1e-15))
    J=-A if fixed else np.c_[(c-xy)/dist[:,None],-A]
    JW=J*np.sqrt(eff)[:,None];sv=np.linalg.svd(JW,compute_uv=False);cond=float(sv[0]/sv[-1]);score=float(max(abs(J.T@(eff*r))))
    if not sol.success or not converged:raise ValueError('radius_center_not_converged')
    if np.linalg.matrix_rank(JW)<J.shape[1] or cond>1e8:raise ValueError('radius_center_unidentifiable')
    if score>2e-4:raise ValueError('radius_center_nonstationary')
    zs=(np.vstack([t.points for t in tr])-q)@a;low,high=float(zs.min()),float(zs.max())
    if window is not None:low,high=window
    if min(np.polyval(k,np.linspace(low/L,high/L,101)))<=0:raise ValueError('nonpositive_R')
    origin=q+c[0]*ex+c[1]*ey
    return {'axis':a,'q':q,'origin':origin,'ex':ex,'ey':ey,'L':L,'observed_domain':[low,high],'degree':degree,'loss':loss,'coeff':k,
            'n':len(p),'n_tracks':len(np.unique(ids)),'RMSE_nm':float(np.sqrt(np.average(r*r,weights=w))),
            'QC':{'condition_J':cond,'rank':int(np.linalg.matrix_rank(JW)),'n_parameters':J.shape[1],'score_max':score,'huber_cutoff_nm':cut if loss=='huber' else None,'iterations':iteration+1,'fixed_center':fixed},
            'rows':{'p':p,'ids':ids,'z':z,'radius':dist,'residual':r,'weights':w,'effective':eff}}

def global_axis_fit(tr,baseline):
    a0=baseline['axis'];x0,y0=frame(a0);q,L=baseline['q'],baseline['L']
    p=np.vstack([t.points for t in tr]);ids=np.concatenate([np.repeat(i,len(t.points)) for i,t in enumerate(tr)]);w=weights(ids)
    c=np.array([(baseline['origin']-q)@x0,(baseline['origin']-q)@y0]);b0=np.r_[0.,0.,c,baseline['coeff']]
    def unpack(b):
        a=unit(a0+b[0]*x0+b[1]*y0)
        # Continuous transverse frame: never switch argmin Cartesian seed inside optimization.
        ex=unit(x0-a*(x0@a));ey=unit(np.cross(a,ex));rel=p-q;z=rel@a/L;xy=np.c_[rel@ex,rel@ey]
        return a,ex,ey,z,xy
    def res(b):
        a,ex,ey,z,xy=unpack(b);return np.linalg.norm(xy-b[2:4],axis=1)-np.polyval(b[4:],z)
    bounds=(np.r_[-.1763,-.1763,np.repeat(-np.inf,5)],np.r_[.1763,.1763,np.repeat(np.inf,5)])
    def weighted_jacobian(b):
        # Absolute tilt steps remain resolvable when the optimum tilt is exactly zero.
        # Relative diff_step * x can collapse there and falsely report rank deficiency.
        J=np.empty((len(p),7));h=1e-5
        for j in range(2):
            plus=b.copy();minus=b.copy();plus[j]+=h;minus[j]-=h
            J[:,j]=(res(plus)-res(minus))/(2*h)
        _,_,_,zz,xy=unpack(b);dd=np.maximum(np.linalg.norm(xy-b[2:4],axis=1),1e-12)
        J[:,2:4]=(b[2:4]-xy)/dd[:,None]
        J[:,4:]=-np.vander(zz,3)
        return J*np.sqrt(w)[:,None]
    sol=least_squares(lambda b:np.sqrt(w)*res(b),b0,jac=weighted_jacobian,bounds=bounds,max_nfev=1500,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    if not sol.success:raise ValueError('global_axis_not_converged')
    if max(abs(sol.x[:2]))>.1762:raise ValueError('global_axis_hit_tilt_boundary')
    sv=np.linalg.svd(sol.jac,compute_uv=False);cond=float(sv[0]/sv[-1])
    if np.linalg.matrix_rank(sol.jac)<7 or cond>1e8:raise ValueError('global_axis_unidentifiable')
    a,_,_,_,_=unpack(sol.x)
    g=geometry_fit(tr,a,q=q,L=L,loss='huber')
    g['axis_method_QC']={'optimized_joint_WLS_RMSE_nm':float(np.sqrt(np.average(res(sol.x)**2,weights=w))),
                          'joint_J_condition':cond,'tilt_parameters':sol.x[:2],'orientation_objective':'equal-track WLS free quadratic circular surface',
                          'final_profile':'Huber center/radius at optimized WLS axis; not joint robust axis optimum','is_true_axis':False}
    return g

def ordered_track(t,a,q):
    z=(t.points-q)@a;order=np.argsort(z,kind='stable');zz=z[order];p=t.points[order];e=t.angles[order];ids=t.row_ids[order]
    steps=np.linalg.norm(np.diff(p,axis=0),axis=1);med=float(np.median(steps));dz=np.diff(zz)
    if np.any(dz<=1e-8):raise ValueError('nonmonotone_final_projection')
    valid=(steps<=3*med)&(dz<=3*med)
    return zz,p,e,ids,steps,valid,med

def support_at(tr,g,z):
    points=[];tids=[]
    for t in tr:
        zz,p,*rest=ordered_track(t,g['axis'],g['q']);valid=rest[-2]
        if z<zz[0]-1e-8 or z>zz[-1]+1e-8:continue
        exact=np.flatnonzero(abs(zz-z)<=1e-8)
        if len(exact):
            points.append(p[exact[0]]);tids.append(int(t.tube_id));continue
        k=min(max(int(np.searchsorted(zz,z,side='right'))-1,0),len(zz)-2)
        if not valid[k]:continue
        f=(z-zz[k])/(zz[k+1]-zz[k]);points.append((1-f)*p[k]+f*p[k+1]);tids.append(int(t.tube_id))
    return np.asarray(points),tids

def section_metrics(tr,g,z):
    p,tids=support_at(tr,g,z);n=len(p)
    if n<3:return {'n_tracks':n,'tube_ids':tids,'coverage_deg':None,'circle_condition':None,'center_information_per_track':None,'strong_section':False,'circle_radius_nm':None}
    rel=p-g['q'];xy=np.c_[rel@g['ex'],rel@g['ey']];c=algebraic_center(xy)
    b0=np.r_[c,np.mean(np.linalg.norm(xy-c,axis=1))]
    opt=least_squares(lambda b:np.linalg.norm(xy-b[:2],axis=1)-b[2],b0,max_nfev=200,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    c=opt.x[:2];dist=np.linalg.norm(xy-c,axis=1);U=(xy-c)/dist[:,None];ph=np.sort(np.mod(np.arctan2(U[:,1],U[:,0]),2*np.pi));cov=float(np.rad2deg(2*np.pi-np.diff(np.r_[ph,ph[0]+2*np.pi]).max()))
    J=np.c_[U,-np.ones(n)];cond=float(np.linalg.cond(J));H=U.T@U-np.outer(U.sum(0),U.sum(0))/n;eig=np.linalg.eigvalsh(H)
    info=float(eig[0]/n);hc=float(eig[-1]/max(eig[0],1e-15));r=float(dist.mean());rmse=float(np.sqrt(np.mean((dist-r)**2)))
    strong=bool(n>=4 and cov>=180 and cond<=20 and info>=.05 and hc<=10 and rmse/r<=.15)
    return {'n_tracks':n,'tube_ids':tids,'coverage_deg':cov,'circle_condition':cond,'center_information_per_track':info,'center_information_condition':hc,'circle_residual_dof':n-3,
            'circle_radius_nm':r,'circle_RMSE_nm':rmse,'strong_section':strong,'weak_circle_QC':bool(cov>=90 and cond<=50 and rmse/r<=.15)}

def linear_fit(x,y,ids,base,degree=1,loss='huber'):
    groups=list(dict.fromkeys(ids));powers=np.column_stack([x**k for k in range(degree,0,-1)]) if degree else np.empty((len(x),0))
    A=np.c_[powers,np.array([ids==g for g in groups]).T.astype(float)]
    if np.linalg.matrix_rank(A)<A.shape[1]:raise ValueError('angle_design_rank_deficient')
    def solve(w):return np.linalg.lstsq(A*np.sqrt(w)[:,None],y*np.sqrt(w),rcond=None)[0]
    beta=solve(base);r=y-A@beta;cut=max(1.345*1.4826*wmedian(abs(r-wmedian(r,base)),base),1e-8)
    for it in range(1000):
        eff=base if loss=='wls' else base*np.minimum(1,cut/np.maximum(abs(y-A@beta),1e-15));nb=solve(eff)
        delta=max(abs(nb-beta));beta=nb
        if delta<1e-10:break
    r=y-A@beta;score=float(max(abs(A.T@(eff*r))))
    if score>1e-6:raise ValueError('angle_model_not_stationary')
    intercepts={str(g):float(v) for g,v in zip(groups,beta[degree:])};gauge=float(np.median(list(intercepts.values())))
    return {'coeff':np.r_[beta[:degree],gauge],'offsets':intercepts,'score_max':score,'cutoff_rad':cut if loss=='huber' else None,
            'RMSE_deg':float(np.rad2deg(np.sqrt(np.average(r*r,weights=base)))),'effective':eff,'residual':r,'design_condition':float(np.linalg.cond(A*np.sqrt(eff)[:,None]))}

def angle_fit(tr,g,degree=1,loss='huber'):
    rows=[];per=[];sub=[]
    for ti,t in enumerate(tr):
        zz,p,e,rids,steps,valid,med=ordered_track(t,g['axis'],g['q']);cuts=np.flatnonzero(~valid)+1;chunks=np.split(np.arange(len(p)),cuts)
        rel=p-g['origin'];rad=rel-np.outer(rel@g['axis'],g['axis']);phi=np.arctan2(rad@g['ey'],rad@g['ex']);rho=np.array([roll_from_matrix(pose(a),r) for a,r in zip(e,rad)])
        for si,chunk in enumerate(chunks):
            use=chunk[(zz[chunk]>=g['observed_domain'][0]-1e-8)&(zz[chunk]<=g['observed_domain'][1]+1e-8)]
            if len(use)<4:continue
            ph=np.unwrap(phi[use]);ro=np.unwrap(rho[use]);key=f'{ti}:{si}';sub.append((ti,key,use,zz,p,e,rids,ph,ro))
            for j,k in enumerate(use):rows.append({'track_idx':ti,'tube':int(t.tube_id),'segment':si,'group':key,'row_id':int(rids[k]),'z_nm':float(zz[k]),'phase_rad':float(ph[j]),'roll_rad':float(ro[j]),'raw_Rot_deg':float(e[k,0]),'radius_nm':float(np.linalg.norm(rad[k]))})
        per.append({'tube':int(t.tube_id),'n_particles':len(p),'n_segments':len(chunks),'gaps':len(cuts),'median_step_nm':med,'max_step_nm':float(steps.max()),
                    'max_adjacent_phase_circular_step_deg':float(np.rad2deg(max(abs(np.angle(np.exp(1j*np.diff(phi))))))),
                    'max_adjacent_roll_circular_step_deg':float(np.rad2deg(max(abs(np.angle(np.exp(1j*np.diff(rho))))))),
                    **t.pose_direction_QC})
    if not rows:raise ValueError('no angle segments with >=4 points')
    ids=np.array([r['group'] for r in rows]);trackids=np.array([r['track_idx'] for r in rows]);w=weights(trackids);x=np.array([r['z_nm'] for r in rows])/g['L']
    fits={}
    for label,col in [('phase','phase_rad'),('roll','roll_rad')]:fits[label]=linear_fit(x,np.array([r[col] for r in rows]),ids,w,degree,loss)
    for label in ['phase','roll']:
        # A circular-gauge alignment only shifts integer 2pi, not any FE trend.
        offs=fits[label]['offsets'];means=np.array(list(offs.values()));target=np.angle(np.mean(np.exp(1j*means)))
        aligned=[v+2*np.pi*np.rint((target-v)/(2*np.pi)) for v in means]
        fits[label]['coeff'][-1]=float(np.median(aligned))
    for i,r in enumerate(rows):r['base_weight']=float(w[i]);r['phase_effective_weight']=float(fits['phase']['effective'][i]);r['roll_effective_weight']=float(fits['roll']['effective'][i])
    for trow in per:
        rr=[r for r in rows if r['tube']==trow['tube']]
        if rr:
            xx=np.array([r['z_nm'] for r in rr])/g['L'];gg=np.array([r['group'] for r in rr]);ww=np.ones(len(rr))/len(rr)
            for label,col in [('phase','phase_rad'),('roll','roll_rad')]:
                ft=linear_fit(xx,np.array([r[col] for r in rr]),gg,ww,1,'wls');trow[label+'_slope_deg_per_nm']=float(np.rad2deg(ft['coeff'][0])/g['L'])
            # Within-segment z variance: actual common-slope leverage, not equal biological slope weights.
            trow['within_segment_z_variance_nm2']=float(sum(np.sum((np.array([r['z_nm'] for r in rr if r['group']==k])-np.mean([r['z_nm'] for r in rr if r['group']==k]))**2) for k in set(gg))/len(rr))
    return {'phase':fits['phase'],'roll':fits['roll'],'particles':rows,'per_track':per,'degree':degree,'loss':loss,'gap_FE':'contiguous segment intercepts; point base weights equal total per original track'}

# ---- Equal-BB joint statistical core ----
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x

def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(clean(obj),f,ensure_ascii=False,indent=2,allow_nan=False)

def table(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def csvout(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(clean(rows))

def affine_radius(coeff_desc,midpoint,L,scale=SCALE):
    a,b,c=np.asarray(coeff_desc);h=scale/L;v=midpoint/L
    return np.array([a*v*v+b*v+c,(2*a*v+b)*h,a*h*h])

def hierarchy_weights(bb,track):
    bb=np.asarray(bb);track=np.asarray(track);w=np.zeros(len(bb));B=len(np.unique(bb))
    for b in np.unique(bb):
        mask=bb==b;T=len(np.unique(track[mask]))
        for tr in np.unique(track[mask]):
            m=mask&(track==tr);w[m]=1/(B*T*m.sum())
    return w

def joint_design(x,bb,B,degree=2,segments=None,bb_deviation=True):
    x=np.asarray(x,float);bb=np.asarray(bb,int)
    powers=list(range(degree+1)) if segments is None else list(range(1,degree+1))
    C=np.column_stack([x**k for k in powers]);K=len(powers);parts=[C]
    if bb_deviation:
        for b in range(B-1):parts.append(C*((bb==b).astype(float)-(bb==B-1).astype(float))[:,None])
    groups=[]
    if segments is not None:
        groups=list(dict.fromkeys(np.asarray(segments).tolist()));parts.append(np.column_stack([np.asarray(segments)==g for g in groups]).astype(float))
    return np.column_stack(parts),K,groups

def encode_start(bb_coeff,segment_intercepts=None):
    bb_coeff=np.asarray(bb_coeff,float);mu=bb_coeff.mean(0);delta=bb_coeff-mu
    return np.r_[mu,delta[:-1].ravel(),[] if segment_intercepts is None else np.asarray(segment_intercepts)]

def fit_joint(x,y,bb,track,cutoff,B,degree=2,segments=None,start=None,loss='huber',bb_deviation=True):
    x,y=np.asarray(x,float),np.asarray(y,float);bb=np.asarray(bb,int);cut=np.broadcast_to(cutoff,y.shape).astype(float);base=hierarchy_weights(bb,track)
    A,K,groups=joint_design(x,bb,B,degree,segments,bb_deviation)
    rank=np.linalg.matrix_rank(A*np.sqrt(base)[:,None])
    if rank!=A.shape[1]:raise ValueError('joint design rank deficient')
    if start is None:beta=np.linalg.lstsq(A*np.sqrt(base)[:,None],y*np.sqrt(base),rcond=None)[0]
    else:
        beta=np.asarray(start,float).copy()
        if len(beta)!=A.shape[1]:raise ValueError('wrong joint start length')
    converged=False
    for iteration in range(1000):
        residual=y-A@beta;eff=base if loss=='wls' else base*np.minimum(1,cut/np.maximum(abs(residual),1e-15))
        score=A.T@(eff*residual)
        if max(abs(score))<=1e-8:converged=True;break
        new=np.linalg.lstsq(A*np.sqrt(eff)[:,None],y*np.sqrt(eff),rcond=None)[0]
        beta=new
    if not converged:raise ValueError('joint fit nonstationary')
    mu=beta[:K]
    if bb_deviation:
        delta=np.vstack([beta[K:K*B].reshape(B-1,K),-beta[K:K*B].reshape(B-1,K).sum(0)])
        perBB=mu+delta;tail=K*B
    else:delta=None;perBB=None;tail=K
    intercepts={g:float(v) for g,v in zip(groups,beta[tail:])}
    sums={int(b):float(base[bb==b].sum()) for b in range(B)}
    return {'mean_coefficients_ascending':mu,'BB_coefficients_ascending':perBB,'BB_deviations':delta,'segment_intercepts':intercepts,
            'QC':{'rank':int(rank),'n_parameters':A.shape[1],'weighted_design_condition':float(np.linalg.cond(A*np.sqrt(eff)[:,None])),
                  'score_max':float(max(abs(score))),'iterations':iteration,'BB_base_weight_sums':sums,'total_base_weight':float(base.sum()),
                  'fixed_per_BB_cutoffs':True,'unpenalized_BB_fixed_deviations':bb_deviation,'is_REML_random_effects':False},
            'base_weights':base,'effective_weights':eff,'residuals':residual,'fitted':A@beta,'groups':groups}

def circular_mean(angles,weights=None):
    angles=np.asarray(angles,float);w=np.ones(len(angles)) if weights is None else np.asarray(weights,float)
    v=np.sum(w*np.exp(1j*angles))/sum(w);return float(np.angle(v)),float(abs(v))

def roll_centers(fit,bb,track,segments,B):
    bb=np.asarray(bb);track=np.asarray(track);segments=np.asarray(segments);centers=[];details=[]
    for b in range(B):
        tracks=np.unique(track[bb==b]);tv=[];tr=[]
        for key in tracks:
            m=(bb==b)&(track==key);sg=np.unique(segments[m]);counts=[int(np.sum(m&(segments==g))) for g in sg];alph=[fit['segment_intercepts'][g] for g in sg]
            a,r=circular_mean(alph,counts);tv.append(a);tr.append(r)
        a,r=circular_mean(tv)
        if r<.5 or min(tr)<.5:raise ValueError('low roll circular resultant')
        centers.append(a);details.append({'BB_index':b,'n_tracks':len(tracks),'BB_resultant':r,'track_resultants':tr,'scope':'segment FE midpoint prediction, segment lengths within track; equal track then equal BB'})
    mu,r=circular_mean(centers)
    if r<.5:raise ValueError('low consensus roll resultant')
    return np.array(centers),mu,{'BB_details':details,'consensus_resultant':r}

def compact(run):
    r=run['radius_fit']['mean_coefficients_ascending'];p=float(np.rad2deg(run['phase_fit']['mean_coefficients_ascending'][0])/SCALE);o=float(np.rad2deg(run['roll_fit']['mean_coefficients_ascending'][0])/SCALE)
    h=run['core_halfspan_nm'];points=np.array([-h,0,h]);R=np.polynomial.polynomial.polyval(points/SCALE,r)
    return {'n_BBs':len(run['per_BB']),'n_radius_points':len(run['radius_rows']),'n_angle_points':len(run['angle_rows']),
            'R_coefficients_ascending_for_x_equals_s_over_200nm':r,'R_physical_coefficients_for_s_nm':[r[0],r[1]/SCALE,r[2]/SCALE**2],
            'slew_deg_per_nm':p,'relative_radial_roll_deg_per_nm':o,'roll_at_registered_midpoint_deg':np.rad2deg(run['roll_midpoint_mean_rad']),
            'primary_common_core_s_nm':[-h,h],'common_core_span_nm':2*h,'radius_at_core_start_mid_end_nm':R,'diameter_at_core_start_mid_end_nm':2*R,
            'model_slew_change_over_common_core_deg':p*2*h,'model_roll_change_over_common_core_deg':o*2*h,
            'effective_signed_pitch_um':360/p/1000 if abs(p)>1e-9 else None,
            'estimand':'equal-BB mean of conditional coefficients after observed-midpoint registration; no anatomical endpoint or population claim',
            'mean_phase_origin':'arbitrary C9 placement gauge, set to zero; BB phase intercepts are not averaged'}

def bootstrap(run,n=20000,seed=20261014):
    rng=np.random.default_rng(seed);r=run['radius_fit']['BB_coefficients_ascending'];p=np.rad2deg(run['phase_fit']['BB_coefficients_ascending'][:,0])/SCALE;o=np.rad2deg(run['roll_fit']['BB_coefficients_ascending'][:,0])/SCALE;rc=run['roll_center_BB_rad'];B=len(r)
    pick=rng.integers(0,B,size=(n,B));rb=r[pick].mean(1);pb=p[pick].mean(1);ob=o[pick].mean(1);r0b=np.angle(np.mean(np.exp(1j*rc[pick]),axis=1));central=run['roll_midpoint_mean_rad'];r0b=central+np.angle(np.exp(1j*(r0b-central)))
    h=run['core_halfspan_nm'];grid=np.linspace(-h,h,201);curves=rb@np.array([np.ones(len(grid)),grid/SCALE,(grid/SCALE)**2]);original=r@np.array([np.ones(len(grid)),grid/SCALE,(grid/SCALE)**2])
    Rmean=r.mean(0)@np.array([np.ones(len(grid)),grid/SCALE,(grid/SCALE)**2]);sd=original.std(0,ddof=1);se=sd/np.sqrt(B)
    # Empirical max-t envelope is conditional to fixed BB curves and fixed registration.
    denom=np.maximum(se,1e-12);maxt=np.max(abs(curves-Rmean)/denom,axis=1);crit=float(np.quantile(maxt,.95))
    profile=[]
    for j,s in enumerate(grid):
        q=np.quantile(curves[:,j],[.025,.975])
        profile.append({'s_nm':float(s),'R_mean_nm':Rmean[j],'D_mean_nm':2*Rmean[j],'R_BB_SD_nm':sd[j],
                        'R_BB_bootstrap_pointwise_95_low_nm':q[0],'R_BB_bootstrap_pointwise_95_high_nm':q[1],
                        'D_BB_bootstrap_pointwise_95_low_nm':2*q[0],'D_BB_bootstrap_pointwise_95_high_nm':2*q[1],
                        'R_conditional_max_t_envelope_low_nm':Rmean[j]-crit*se[j],'R_conditional_max_t_envelope_high_nm':Rmean[j]+crit*se[j]})
    tcrit=float(tdist.ppf(.975,B-1));summary={}
    scalars={'slew_deg_per_nm':(p,pb),'roll_deg_per_nm':(o,ob),
             'roll_midpoint_deg':(np.rad2deg(central+np.angle(np.exp(1j*(rc-central)))),np.rad2deg(r0b))}
    for k,(values,boots) in scalars.items():
        mu=float(np.mean(values)) if k!='roll_midpoint_deg' else float(np.rad2deg(central));sdv=float(np.std(values,ddof=1));se=sdv/np.sqrt(B)
        summary[k]={'mean':mu,'BB_SD':sdv,'BB_bootstrap_percentile95':np.quantile(boots,[.025,.975]),'small_B_t_reference95':[mu-tcrit*se,mu+tcrit*se]}
    summary.update({'replicates':n,'BB_clusters':B,'seed':seed,'same_draw_carries_all_parameters':True,'fixed_BB_axes_centers_domains_and_fits':True,
                    'not_end_to_end_measurement_or_axis_CI':True,'pointwise_radius_percentiles_are_not_simultaneous':True,
                    'empirical_max_t_envelope_critical':crit,'max_t_scope':'fixed-curve BB resampling envelope over declared 201-point core, no calibrated population coverage claim',
                    'mean_R_coefficients_percentile95':np.quantile(rb,[.025,.975],axis=0),
                    'between_BB_vector_sample_covariance':np.cov(np.c_[r,p,o],rowvar=False,ddof=1),
                    'mean_vector_empirical_bootstrap_covariance':np.cov(np.c_[rb,pb,ob],rowvar=False,ddof=1),
                    'mean_vector_empirical_bootstrap_expected_covariance':np.cov(np.c_[r,p,o],rowvar=False,ddof=0)/B,
                    'small_B_iid_reference_mean_covariance':np.cov(np.c_[r,p,o],rowvar=False,ddof=1)/B,
                    'roll_center_SD_uses_consensus_relative_circular_unwrap':True,
                    'mean_vector_order':['R0','R_x','R_x2','slew_deg_per_nm','roll_deg_per_nm']})
    draws=[{'rep':i,'R0_nm':rb[i,0],'R_x_nm':rb[i,1],'R_x2_nm':rb[i,2],'slew_deg_per_nm':pb[i],'roll_deg_per_nm':ob[i],'roll_midpoint_deg':np.rad2deg(r0b[i])} for i in range(n)]
    return summary,profile,draws

def leave_one_BB(run):
    r=run['radius_fit']['BB_coefficients_ascending'];p=np.rad2deg(run['phase_fit']['BB_coefficients_ascending'][:,0])/SCALE;o=np.rad2deg(run['roll_fit']['BB_coefficients_ascending'][:,0])/SCALE;rc=run['roll_center_BB_rad'];h=run['core_halfspan_nm'];full=r.mean(0);grid=np.linspace(-h,h,201)
    rows=[]
    for b,bb in enumerate(run['per_BB']):
        keep=np.arange(len(r))!=b;mean=r[keep].mean(0);mu0,_=circular_mean(rc[keep]);d=2*np.polynomial.polynomial.polyval(grid/SCALE,mean-full)
        rows.append({'omitted_source':bb['source'],'n_retained_BBs':int(keep.sum()),'R0_nm':mean[0],'R_x_nm':mean[1],'R_x2_nm':mean[2],
                    'slew_deg_per_nm':p[keep].mean(),'roll_deg_per_nm':o[keep].mean(),'roll_midpoint_deg':np.rad2deg(mu0),
                    'max_abs_D_change_on_frozen_core_nm':max(abs(d)),'frozen_core_halfspan_nm':h,'scope':'drop whole BB conditional coefficient vector; same other BB frames and evaluation core'})
    return rows

def pooled_diagnostic(run):
    aa=run['angle_rows'];B=len(run['per_BB']);x=np.array([r['x'] for r in aa]);bb=np.array([r['BB'] for r in aa]);tr=np.array([r['track'] for r in aa]);sg=np.array([r['segment'] for r in aa]);out={}
    for label in ['phase','roll']:
        y=np.array([r[label+'_rad'] for r in aa]);cut=np.array([r[label+'_cutoff_rad'] for r in aa])
        pooled=fit_joint(x,y,bb,tr,cut,B,1,sg,loss='wls',bb_deviation=False);per=fit_joint(x,y,bb,tr,cut,B,1,sg,loss='wls')
        w=hierarchy_weights(bb,tr);info=np.zeros(B)
        for b in range(B):
            for g in np.unique(sg[bb==b]):
                m=(bb==b)&(sg==g);center=np.average(x[m],weights=w[m]);info[b]+=sum(w[m]*(x[m]-center)**2)
        rates=per['BB_coefficients_ascending'][:,0]/SCALE;truth=np.average(rates,weights=info);actual=pooled['mean_coefficients_ascending'][0]/SCALE
        if abs(truth-actual)>1e-10:raise ValueError('pooled FE leverage oracle failed')
        out[label]={'equal_BB_WLS_rate_deg_per_nm':np.rad2deg(rates.mean()),'pooled_common_WLS_rate_deg_per_nm':np.rad2deg(actual),
                    'variance_leverage_expected_rate_deg_per_nm':np.rad2deg(truth),'BB_information_fraction':info/info.sum(),
                    'BBs':len(rates),'note':'equal BB base totals do not make a no-deviation pooled FE rate equal the BB arithmetic mean'}
    return out

def registration_sensitivity(run,n=5000,seed=20261015):
    rng=np.random.default_rng(seed);coeff=run['radius_fit']['BB_coefficients_ascending'];roll=np.rad2deg(run['roll_fit']['BB_coefficients_ascending'][:,0])/SCALE;rc=np.rad2deg(run['roll_center_BB_rad']);guard=run['core_halfspan_nm']-20;grid=np.linspace(-guard,guard,101);B=len(coeff);rows=[]
    for width in [5.,10.,20.]:
        shift=rng.uniform(-width,width,size=(n,B));d=shift/SCALE
        c0=(coeff[:,0]+coeff[:,1]*d+coeff[:,2]*d*d).mean(1);c1=(coeff[:,1]+2*coeff[:,2]*d).mean(1);c2=np.repeat(coeff[:,2].mean(),n)
        mean=np.c_[c0,c1,c2];curve=2*mean@np.array([np.ones(len(grid)),grid/SCALE,(grid/SCALE)**2]);baseline=2*coeff.mean(0)@np.array([np.ones(len(grid)),grid/SCALE,(grid/SCALE)**2]);delta=curve-baseline
        perturbed_roll=np.angle(np.mean(np.exp(1j*np.deg2rad(rc+roll*shift)),axis=1))
        original_roll=run['roll_midpoint_mean_rad']
        roll_shift=np.rad2deg(np.angle(np.exp(1j*(perturbed_roll-original_roll))))
        rows.append({'uniform_origin_perturbation_halfwidth_nm':width,'draws':n,'guarded_core_s_nm':[-guard,guard],
                     'D0_shift_2p5_50_97p5_nm':np.quantile(2*(c0-coeff[:,0].mean()),[.025,.5,.975]),
                     'max_absolute_D_change_on_guarded_core_50_95_nm':np.quantile(np.max(abs(delta),axis=1),[.5,.95]),
                     'mean_roll_center_shift_2p5_50_97p5_deg':np.quantile(roll_shift,[.025,.5,.975]),
                     'linear_slew_roll_rates_unchanged_by_translation':True,'is_confidence_interval':False,
                     'scope':'hypothetical frozen-frame origin perturbation scenario; not measured registration error'})
    return rows

def plot_result(out,run,profile):
    z=np.array([p['s_nm'] for p in profile]);mean=np.array([p['D_mean_nm'] for p in profile]);low=np.array([p['D_BB_bootstrap_pointwise_95_low_nm'] for p in profile]);hi=np.array([p['D_BB_bootstrap_pointwise_95_high_nm'] for p in profile]);per=run['per_BB'];colors=plt.cm.tab10(np.arange(len(per)))
    fig,axs=plt.subplots(2,2,figsize=(12.5,8.5))
    for b,bb in enumerate(per):
        rr=run['radius_fit']['BB_coefficients_ascending'][b];axs[0,0].plot(z,2*np.polynomial.polynomial.polyval(z/SCALE,rr),color=colors[b],lw=1,alpha=.65,label=bb['source'])
    axs[0,0].fill_between(z,low,hi,color='#333333',alpha=.16,label='BB bootstrap pointwise 95%');axs[0,0].plot(z,mean,'k-',lw=2.8,label='equal-BB joint mean');axs[0,0].legend(ncol=3,fontsize=8)
    axs[0,0].set(xlabel='Observed-midpoint aligned s (nm), no stretch',ylabel='AB carrier diameter (nm)')
    ph=np.array([p['slew_deg_per_nm'] for p in per]);ro=np.array([p['roll_deg_per_nm'] for p in per]);x=np.arange(len(per))
    axs[0,1].bar(x,ph,color=colors);axs[0,1].axhline(ph.mean(),color='k',lw=2);axs[0,1].set_xticks(x,[p['source'] for p in per],rotation=30);axs[0,1].set_ylabel('Per-BB conditional slew rate (deg/nm)')
    axs[1,0].bar(x,ro,color=colors);axs[1,0].axhline(ro.mean(),color='k',lw=2);axs[1,0].set_xticks(x,[p['source'] for p in per],rotation=30);axs[1,0].set_ylabel('Per-BB relative-radial roll rate (deg/nm)')
    supp=table(out/'joint_support_profile.csv');ss=np.array([float(p['s_nm']) for p in supp]);count=np.array([int(p['BBs_inside_observed_domains']) for p in supp]);n3=np.array([int(p['BBs_local_ge3tracks']) for p in supp]);strong=np.array([int(p['BBs_local_strong_section']) for p in supp])
    axs[1,1].plot(ss,count,label='inside observed domain');axs[1,1].plot(ss,n3,label='local >=3 tracks');axs[1,1].plot(ss,strong,label='local strong section');axs[1,1].axvspan(z.min(),z.max(),alpha=.07,color='black');axs[1,1].set(xlabel='Midpoint-aligned s (nm)',ylabel='Number of BB labels');axs[1,1].legend(fontsize=8)
    for ax in axs.ravel():ax.grid(alpha=.15)
    fig.suptitle('Joint standard-reference parameters: 8 independently modeled BBs, equal BB weight\nObserved midpoint alignment, no length stretching; not anatomical endpoint registration',fontsize=12);fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(out/'joint_parameters.png',dpi=160);plt.close(fig)

# ---- Portable input, pipeline, CLI and geometric STAR generation ----
def dependency_versions():
    import scipy
    import importlib.metadata
    versions={'python':sys.version.split()[0],'numpy_imported':np.__version__,'scipy_imported':scipy.__version__,
              'pandas_imported':getattr(sys.modules.get('pandas'),'__version__',None),
              'matplotlib_imported':getattr(sys.modules.get('matplotlib'),'__version__',None)}
    for package in ['numpy','starfile']:
        try:versions[package+'_distribution_metadata']=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package+'_distribution_metadata']=None
    if versions['numpy_distribution_metadata']!=versions['numpy_imported']:
        versions['environment_note']='NumPy import version and distribution metadata differ; record both, do not infer the loaded version from metadata alone.'
    return versions


def parse_arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog='Joint BB inference replaces the legacy single-anchor and Rot-knot estimator; those options are explicitly rejected, not silently ignored.')
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument('--input-glob',default=INPUT_STAR_GLOB,help='Native coordinate STAR glob, relative to working directory unless explicitly absolute.')
    inputs.add_argument('--input-dir',default=None,help='Convenience alias: read *.star in this directory.')
    p.add_argument('--model-json',default=None,help='Generation-only mode using a prior portable joint model/parameter contract; no historical project files needed.')
    p.add_argument('--output-dir',default=OUTPUT_DIRECTORY,help='New output directory; existing targets are refused.')
    p.add_argument('--output-star-name',default=OUTPUT_STAR_FILENAME,help='Filename only for the geometric reference STAR.')
    p.add_argument('--pixel-size',type=float,default=PIXEL_SIZE_ANGSTROM,help='Angstrom per input/output pixel, required for physical nm inference.')
    p.add_argument('--c9-order',type=int,default=C9_ORDER,help='Rotational order; 9 is the supported biological reference.')
    period=p.add_mutually_exclusive_group()
    period.add_argument('--period',type=float,default=PARTICLE_PERIOD_PIXELS,help='Override learned sampling period in PIXELS, preserving legacy v3 units.')
    period.add_argument('--step-nm',type=float,default=None,help='Explicit physical sampling step in nm; mutually exclusive with --period.')
    p.add_argument('--length-quantile',type=float,default=REFERENCE_LENGTH_QUANTILE,help='Linear quantile across BB labels of the selected observed length metric; not a biological full-length quantile.')
    p.add_argument('--length-mode',choices=['coverage','core'],default=REFERENCE_LENGTH_MODE,help='Selected observed-metric quantile or joint common observed core; neither is biological full length.')
    p.add_argument('--length-estimator',choices=['axis-span','track-coverage'],default=REFERENCE_LENGTH_ESTIMATOR,help='axis-span: range of all qualifying points on one BB axis; track-coverage: legacy maximum per-track polyline with gap chords.')
    p.add_argument('--length-axis',choices=['primary','pca'],default=REFERENCE_LENGTH_AXIS,help='For axis-span only: selected geometry axis if available, explicit PCA-tangent fallback otherwise; or PCA for all BBs.')
    p.add_argument('--input-censoring',choices=['not-assessed','known-present','known-absent'],default=INPUT_CENSORING_STATUS,help='User-provided truncation annotation only; no censoring correction or full-length inference is performed.')
    p.add_argument('--reference-length-nm',type=float,default=REFERENCE_LENGTH_NM,help='Manual display length, prior to period quantization.')
    p.add_argument('--minimum-particles',type=int,default=MINIMUM_PARTICLES_PER_TUBE,help='Minimum points in an individual input track.')
    p.add_argument('--minimum-tracks',type=int,default=MINIMUM_TRACKS_PER_GEOMETRY_BB,help='Minimum distinct qualifying tracks for a conditional BB geometry; at least 3.')
    p.add_argument('--axis-method',choices=['global','pca'],default=AXIS_METHOD,help='Circular-surface axis or equal-track PCA compatibility frame.')
    p.add_argument('--radius-degree',type=int,choices=[2],default=RADIUS_POLYNOMIAL_DEGREE,help='Validated release uses a free quadratic radius, not a forced peak.')
    p.add_argument('--phase-degree',type=int,choices=[1],default=PHASE_POLYNOMIAL_DEGREE,help='Validated release uses a physical linear BB slew rate.')
    p.add_argument('--roll-degree',type=int,choices=[1],default=ROLL_POLYNOMIAL_DEGREE,help='Validated release uses linear relative-radial roll, not free Rot knots.')
    p.add_argument('--loss',choices=['huber','wls'],default=GEOMETRY_LOSS,help='Profile loss; global-axis orientation itself is fitted by WLS.')
    p.add_argument('--sampling-metric',choices=['axial'],default=SAMPLING_METRIC,help='Uniform axial steps reproduce legacy v3 generation; this is not arc-length resampling.')
    p.add_argument('--bootstrap',type=int,default=BB_BOOTSTRAP_REPLICATES,help='Whole-BB paired resamples, not independent particles.')
    p.add_argument('--length-bootstrap',type=int,default=LENGTH_BOOTSTRAP_REPLICATES,help='Whole-BB coverage quantile resamples; descriptive coverage, not full-length CI.')
    p.add_argument('--seed',type=int,default=RANDOM_SEED,help='Paired bootstrap random seed.')
    p.add_argument('--length-seed',type=int,default=LENGTH_BOOTSTRAP_RANDOM_SEED,help='Coverage quantile bootstrap seed, independent from BB parameter bootstrap.')
    p.add_argument('--diagnostics',choices=['basic','full'],default=DIAGNOSTICS,help='Basic: joint/BB/axis/origin checks; full also adds per-track LOTO and fixed-axis blocked CV.')
    p.add_argument('--canonical-offset-px',nargs=3,type=float,default=[0.,0.,0.],metavar=('X','Y','Z'),help='Optional canvas translation in pixels; does not change fitted geometry.')
    p.add_argument('--no-plots',action='store_true',default=not MAKE_PLOTS,help='Skip optional matplotlib figures.')
    p.add_argument('--self-test',action='store_true',default=RUN_SYNTHETIC_SELF_TEST,help='Run synthetic joint/Euler/STAR tests without input data.')
    p.add_argument('--anchor-star',default=None,help='Deprecated single-anchor option; supplied values are rejected in joint mode.')
    p.add_argument('--anchor-area-id',type=float,default=None,help='Deprecated single-anchor option; not a joint BB filter.')
    p.add_argument('--rot-knots',type=int,default=None,help='Deprecated circular interpolation option; not silently mapped to roll degree.')
    a=p.parse_args(argv)
    if a.anchor_star is not None or a.anchor_area_id is not None or a.rot_knots is not None:
        p.error('Single-anchor/Rot-knot options are not joint estimators. Remove --anchor-star/--anchor-area-id/--rot-knots; see the migration table.')
    if a.pixel_size is None or not np.isfinite(a.pixel_size) or a.pixel_size<=0:p.error('--pixel-size must be positive Angstrom/pixel')
    if not 0<=a.length_quantile<=1:p.error('--length-quantile must lie in [0,1]')
    if a.minimum_particles<4 or a.minimum_tracks<3:p.error('Require --minimum-particles >=4 and --minimum-tracks >=3')
    if a.c9_order<3 or a.c9_order>360:p.error('--c9-order must lie between 3 and 360')
    if a.radius_degree!=2 or a.phase_degree!=1 or a.roll_degree!=1:p.error('This validated release requires R degree2 and angle degree1')
    if a.bootstrap<100 or a.length_bootstrap<100:p.error('Bootstrap replicate counts must be >=100')
    if a.seed<0 or a.length_seed<0:p.error('Random seeds must be nonnegative integers')
    for value in [a.period,a.step_nm,a.reference_length_nm]:
        if value is not None and (not np.isfinite(value) or value<=0):p.error('Period/step/reference length overrides must be finite and positive')
    if a.period is not None and a.step_nm is not None:p.error('--period and --step-nm cannot both be supplied, including editable defaults')
    if Path(a.output_star_name).name!=a.output_star_name or Path(a.output_star_name).suffix.lower()!='.star':p.error('--output-star-name must be a .star filename, not a path')
    if not np.isfinite(a.canonical_offset_px).all():p.error('Canvas offset must be finite')
    return a


def read_native_star(path,pixel_size):
    # A generated geometric reference must not silently re-enter the native sample.
    with Path(path).open(encoding='utf-8-sig') as f:
        head=''.join(f.readline() for _ in range(8))
    if 'C9_REFERENCE_GEOMETRY' in head:raise ValueError('Generated reference STAR cannot be a native input: '+Path(path).name)
    data=starfile.read(path)
    if isinstance(data,dict):
        candidates=[v for v in data.values() if hasattr(v,'columns') and set(COORD+ANGLES+['rlnAreaID','rlnHelicalTubeID']).issubset(v.columns)]
        if len(candidates)!=1:raise ValueError('Need one unambiguous numeric particles loop: '+Path(path).name)
        df=candidates[0].copy()
    else:df=data.copy()
    required=COORD+ANGLES+['rlnAreaID','rlnHelicalTubeID']
    if not set(required).issubset(df.columns):raise ValueError('Missing 3D coordinates, poses or Area/Tube ID: '+Path(path).name)
    values=df[required].to_numpy(float)
    if len(df)==0 or not np.isfinite(values).all():raise ValueError('Empty/nonfinite native STAR: '+Path(path).name)
    for key in ['rlnAreaID','rlnHelicalTubeID']:
        v=df[key].to_numpy(float)
        if not np.allclose(v,np.round(v),rtol=0.,atol=1e-9) or np.any(np.rint(v)<1) or np.any(v>=2**53):raise ValueError('IDs must be positive, exactly representable integers below 2**53: '+key)
    p=df[COORD].to_numpy(float).copy();origin_rows=np.zeros(len(df),bool)
    for j,ax in enumerate('XYZ'):
        op=df['rlnOrigin'+ax].to_numpy(float) if 'rlnOrigin'+ax in df else np.zeros(len(df))
        oa=df['rlnOrigin'+ax+'Angst'].to_numpy(float)/pixel_size if 'rlnOrigin'+ax+'Angst' in df else np.zeros(len(df))
        if not np.isfinite(op).all() or not np.isfinite(oa).all():raise ValueError('Nonfinite origin shift')
        if np.any(abs(op)>1e-12) and np.any(abs(oa)>1e-12):raise ValueError('Resolve dual pixel/Angstrom origins before fitting: '+Path(path).name)
        p[:,j]-=op+oa;origin_rows|=(abs(op)+abs(oa)>0)
    return p*(pixel_size*.1),df[ANGLES].to_numpy(float),np.rint(df.rlnAreaID.to_numpy(float)).astype(np.int64),np.rint(df.rlnHelicalTubeID.to_numpy(float)).astype(np.int64),int(origin_rows.sum())


def collect_inputs(paths,a):
    groups={};manifest=[];coverage=[]
    for path in paths:
        p,e,area,tube,shiftrows=read_native_star(path,a.pixel_size);source=path.stem
        manifest.append({'source_file':path.name,'sha256':sha(path),'n_input_rows':len(p),'origin_corrected_rows':shiftrows})
        for ar in np.unique(area):
            tr=[];all_tids=np.unique(tube[area==ar]);omitted=[]
            for tid in all_tids:
                ii=np.flatnonzero((area==ar)&(tube==tid))
                if len(ii)<a.minimum_particles:omitted.append({'tube':int(tid),'points':len(ii)});continue
                tr.append(make_track(path.name,ar,tid,p[ii],e[ii],ii))
            name=source+'_A'+str(ar)
            if name in groups:raise ValueError('Duplicate source basename/area; use unique input filenames')
            groups[name]={'source':source,'area':int(ar),'tracks':tr,'n_input_points':int((area==ar).sum()),'n_input_tracks':len(all_tids),'omitted_short_tracks':omitted}
            if tr:
                ax=mean_axis(tr);span=float(np.ptp(np.vstack([t.points for t in tr])@ax));steps=[];arcs=[]
                for t in tr:
                    pp=t.points[np.argsort(t.points@t.tangent,kind='stable')];dd=np.linalg.norm(np.diff(pp,axis=0),axis=1)
                    steps.append(float(np.median(dd)));arcs.append(float(dd.sum()))
                coverage.append({'source':source,'area':int(ar),'n_input_points':int((area==ar).sum()),'n_input_tracks':len(all_tids),'n_qualifying_tracks':len(tr),
                                 'PCA_tracked_union_span_nm':span,'max_track_polyline_including_gap_chords_nm':max(arcs),'median_track_median_step_nm':float(np.median(steps))})
    return groups,manifest,coverage


def fit_geometry_BB(tr,a):
    baseline=geometry_fit(tr,mean_axis(tr),loss=a.loss)
    g=baseline if a.axis_method=='pca' else global_axis_fit(tr,baseline)
    if a.loss=='wls' and a.axis_method=='global':
        oldQC=g.get('axis_method_QC',{});g=geometry_fit(tr,g['axis'],q=g['q'],L=g['L'],loss='wls');g['axis_method_QC']=oldQC;g['axis_method_QC']['final_profile']='WLS profile on WLS circular-surface axis'
    return g,baseline


def fit_BB(tr,a):
    g,baseline=fit_geometry_BB(tr,a)
    return g,angle_fit(tr,g,degree=1,loss=a.loss),baseline


def annotate_length_axes(groups,coverage,geometry_models,a):
    """Ranges of all qualifying points on one unit axis per BB; not connected support."""
    for row in coverage:
        name=row['source']+'_A'+str(row['area']);tracks=groups[name]['tracks'];points=np.vstack([t.points for t in tracks]);pa=mean_axis(tracks)
        pz=points@pa;row.update({'PCA_axis_x':pa[0],'PCA_axis_y':pa[1],'PCA_axis_z':pa[2],
            'PCA_tracked_union_span_nm':float(np.ptp(pz)),'PCA_projection_min_nm':float(pz.min()),'PCA_projection_max_nm':float(pz.max())})
        if name in geometry_models:
            ax=unit(geometry_models[name]['geometry']['axis']);role='selected-'+a.axis_method+'-geometry';fallback=False
        else:
            ax=pa;fallback=True
            role='PCA-tangent-fallback-insufficient-tracks' if len(tracks)<a.minimum_tracks else 'PCA-tangent-fallback-geometry-unavailable'
        z=points@ax
        row.update({'primary_axis_x':ax[0],'primary_axis_y':ax[1],'primary_axis_z':ax[2],
            'primary_axis_projection_min_nm':float(z.min()),'primary_axis_projection_max_nm':float(z.max()),
            'primary_axis_tracked_union_span_nm':float(np.ptp(z)),'primary_length_axis_role':role,'primary_length_axis_is_fallback':fallback,
            'geometry_axis_available':name in geometry_models,'input_censoring_annotation':a.input_censoring,
            'censoring_annotation_scope':'input dataset; not an individual BB endpoint/censoring classification',
            'endpoint_completeness':'not established by this script','span_measure':'observed min-max hull including internal gaps, not connected coverage'})
    return coverage


def joint_from_BB(models,loss='huber'):
    rr=[];aa=[];meta=[];rs=[];ps=[];os=[];sp={};so={};B=len(models)
    if B<2:raise ValueError('Joint estimation needs >=2 independently framed BBs; sparse/failed BBs remain in the ledger')
    for b,(name,record) in enumerate(models.items()):
        g,angles,tr=record['geometry'],record['angles'],record['tracks'];lo,hi=g['observed_domain'];mid=.5*(lo+hi);span=hi-lo;source=record['source'];area=record['area']
        rs.append(affine_radius(g['coeff'],mid,g['L']));ps.append([angles['phase']['coeff'][0]/g['L']*SCALE]);os.append([angles['roll']['coeff'][0]/g['L']*SCALE])
        for t in tr:
            z=(t.points-g['origin'])@g['axis'];rad=t.points-g['origin']-np.outer(z,g['axis']);radius=np.linalg.norm(rad,axis=1)
            for j,pid in enumerate(t.row_ids):
                rr.append({'BB':b,'source':source,'area':area,'row_id':int(pid),'track':f'{source}/A{area}/T{int(t.tube_id)}','z_nm':z[j],'s_nm':z[j]-mid,'x':(z[j]-mid)/SCALE,'radius_nm':radius[j],'cutoff_nm':g['QC']['huber_cutoff_nm'] if loss=='huber' else np.inf})
        for row in angles['particles']:
            group=name+'/'+row['group'];z=row['z_nm'];aa.append({'BB':b,'source':source,'area':area,'row_id':row['row_id'],'track':f'{source}/A{area}/T{row["tube"]}','segment':group,
                'z_nm':z,'s_nm':z-mid,'x':(z-mid)/SCALE,'phase_rad':row['phase_rad'],'roll_rad':row['roll_rad'],
                'phase_cutoff_rad':angles['phase']['cutoff_rad'] if loss=='huber' else np.inf,'roll_cutoff_rad':angles['roll']['cutoff_rad'] if loss=='huber' else np.inf})
            sp[group]=angles['phase']['offsets'][row['group']]+angles['phase']['coeff'][0]*mid/g['L']
            so[group]=angles['roll']['offsets'][row['group']]+angles['roll']['coeff'][0]*mid/g['L']
        meta.append({'BB_index':b,'name':name,'source':source,'area':area,'axis_method':record['axis_method'],'n_radius_points':sum(len(t.points) for t in tr),'n_angle_points':len(angles['particles']),
                     'n_tracks':len(tr),'midpoint_original_z_nm':mid,'own_span_nm':span,'geometry':g,'tracks':tr})
    def vec(rows,key):return np.array([r[key] for r in rows])
    rf=fit_joint(vec(rr,'x'),vec(rr,'radius_nm'),vec(rr,'BB'),vec(rr,'track'),vec(rr,'cutoff_nm'),B,2,start=encode_start(rs),loss=loss)
    groups=list(dict.fromkeys(r['segment'] for r in aa))
    pf=fit_joint(vec(aa,'x'),vec(aa,'phase_rad'),vec(aa,'BB'),vec(aa,'track'),vec(aa,'phase_cutoff_rad'),B,1,vec(aa,'segment'),encode_start(ps,[sp[g] for g in groups]),loss=loss)
    of=fit_joint(vec(aa,'x'),vec(aa,'roll_rad'),vec(aa,'BB'),vec(aa,'track'),vec(aa,'roll_cutoff_rad'),B,1,vec(aa,'segment'),encode_start(os,[so[g] for g in groups]),loss=loss)
    rc,mu,cq=roll_centers(of,vec(aa,'BB'),vec(aa,'track'),vec(aa,'segment'),B);per=[]
    for b,m in enumerate(meta):
        per.append({'source':m['source'],'area':m['area'],'axis_method':m['axis_method'],'n_radius_points':m['n_radius_points'],'n_angle_points':m['n_angle_points'],'n_tracks':m['n_tracks'],
                    'observed_span_nm':m['own_span_nm'],'frozen_midpoint_z_nm':m['midpoint_original_z_nm'],'R0_nm':rf['BB_coefficients_ascending'][b,0],
                    'R_x_nm':rf['BB_coefficients_ascending'][b,1],'R_x2_nm':rf['BB_coefficients_ascending'][b,2],
                    'slew_deg_per_nm':np.rad2deg(pf['BB_coefficients_ascending'][b,0])/SCALE,'roll_deg_per_nm':np.rad2deg(of['BB_coefficients_ascending'][b,0])/SCALE,
                    'roll_midpoint_deg':np.rad2deg(rc[b]),'BB_joint_weight':1/B})
    eq={'radius_max_difference_from_independent_affine_nm':float(np.max(abs(rf['BB_coefficients_ascending']-np.array(rs)))),
        'phase_max_difference_rad_per_nm':float(np.max(abs(pf['BB_coefficients_ascending']-np.array(ps)))/SCALE),
        'roll_max_difference_rad_per_nm':float(np.max(abs(of['BB_coefficients_ascending']-np.array(os)))/SCALE)}
    if eq['radius_max_difference_from_independent_affine_nm']>1e-4 or max(eq[k] for k in eq if k!='radius_max_difference_from_independent_affine_nm')>1e-7:raise ValueError('Joint/independent stationary solution equivalence failed')
    return {'radius_fit':rf,'phase_fit':pf,'roll_fit':of,'roll_center_BB_rad':rc,'roll_midpoint_mean_rad':mu,'roll_center_QC':cq,'radius_rows':rr,'angle_rows':aa,
            'BB_metadata':meta,'per_BB':per,'core_halfspan_nm':min(m['own_span_nm']/2 for m in meta),'affine_equivalence':eq}


def support_counts(run,grid):
    out=[]
    for s in grid:
        inside=[];n3=[];strong=[]
        for m in run['BB_metadata']:
            if abs(s)>m['own_span_nm']/2+1e-8:continue
            inside.append(m['source']);sec=section_metrics(m['tracks'],m['geometry'],s+m['midpoint_original_z_nm'])
            if sec['n_tracks']>=3:n3.append(m['source'])
            if sec['strong_section']:strong.append(m['source'])
        out.append({'s_nm':float(s),'BBs_inside_observed_domains':len(inside),'BBs_local_ge3tracks':len(n3),'BBs_local_strong_section':len(strong),
                    'inside_sources':inside,'ge3track_sources':n3,'strong_sources':strong,'same_full_parameter_cohort':len(inside)==len(run['per_BB'])})
    return out


def failure_row(ex):return {'success':False,'error':str(ex),'failure_type':type(ex).__name__}
def full_diagnostics(groups,models,a):
    loto=[];blocks=[]
    for name,m in models.items():
        tr=m['tracks'];full=m['geometry'];lo,hi=full['observed_domain'];span=hi-lo
        for omitted in tr:
            train=[t for t in tr if t is not omitted]
            row={'BB':name,'omitted_tube':int(omitted.tube_id),'axis_method':a.axis_method}
            try:
                if len(train)<a.minimum_tracks:raise ValueError('insufficient distinct training tracks')
                g,angles,_=fit_BB(train,a);z=(omitted.points-g['origin'])@g['axis'];rad=omitted.points-g['origin']-np.outer(z,g['axis']);err=np.linalg.norm(rad,axis=1)-np.polyval(g['coeff'],z/g['L']);inside=(z>=g['observed_domain'][0])&(z<=g['observed_domain'][1])
                anchors=np.array([full['origin']+(lo+f*span)*full['axis'] for f in [.1,.5,.9]]);testz=(anchors-g['origin'])@g['axis'];diam=2*np.polyval(g['coeff'],testz/g['L'])
                row.update({'success':True,'heldout_n':len(err),'heldout_n_inside':int(inside.sum()),'radius_RMSE_all_nm':np.sqrt(np.mean(err**2)),
                    'radius_RMSE_inside_nm':np.sqrt(np.mean(err[inside]**2)) if inside.any() else None,'axis_shift_from_full_deg':angle(g['axis'],full['axis']),
                    'D10_full_world_anchor_nm':diam[0],'D50_full_world_anchor_nm':diam[1],'D90_full_world_anchor_nm':diam[2],
                    'anchor_extrapolated':bool(np.any(testz<g['observed_domain'][0]-1e-7)|np.any(testz>g['observed_domain'][1]+1e-7)),
                    'scope':'end-to-end per-track training frame; same world anchor points, candidate-normal planes'})
            except Exception as ex:row.update(failure_row(ex))
            loto.append(row)
        for block in range(5):
            lower=lo+block*span/5;upper=lo+(block+1)*span/5;train=[];test=[]
            for t in tr:
                z=(t.points-full['q'])@full['axis'];held=(z>=lower)&((z<upper) if block<4 else (z<=upper+1e-8));test.extend(t.points[held]);keep=~held
                if keep.sum()>=a.minimum_particles:train.append(make_track(t.source,t.area_id,t.tube_id,t.points[keep],t.angles[keep],t.row_ids[keep]))
            for degree in [0,1,2]:
                row={'BB':name,'block':block,'radius_degree':degree,'test_n':len(test),'scope':'full-data primary axis fixed; training center refit; not axis cross-validation'}
                try:
                    if len(train)<a.minimum_tracks or not test:raise ValueError('insufficient block training/test support')
                    g=geometry_fit(train,full['axis'],degree=degree,loss=a.loss,q=full['q'],L=full['L']);pp=np.array(test);zz=(pp-g['origin'])@g['axis'];rad=pp-g['origin']-np.outer(zz,g['axis']);err=np.linalg.norm(rad,axis=1)-np.polyval(g['coeff'],zz/g['L'])
                    row.update({'success':True,'radius_RMSE_nm':np.sqrt(np.mean(err**2)),'radius_MAE_nm':np.mean(abs(err))})
                except Exception as ex:row.update(failure_row(ex))
                blocks.append(row)
    return loto,blocks


def reference_positions(parameters,requested_length_nm,step_nm,order=9,mode='coverage',pixel_size=3.,offset_px=(0.,0.,0.)):
    if requested_length_nm<=0 or step_nm<=0 or pixel_size<=0:raise ValueError('Positive reference length, step and pixel scale required')
    # Python round (nearest, ties-to-even) matches the old v3; core uses floor to stay inside it.
    n=int(np.floor(requested_length_nm/step_nm)) if mode=='core' else int(round(requested_length_nm/step_nm))
    if n<1:raise ValueError('Reference length shorter than one sampling interval')
    if n*order>2000000:raise ValueError('Requested reference exceeds safety point limit')
    length=n*step_nm;z=np.arange(n+1,dtype=float)*step_nm;s=z-length/2;coef=np.array(parameters['R_physical_coefficients_for_s_nm']);r=np.polynomial.polynomial.polyval(s,coef)
    # Check the whole continuous domain, including an internal quadratic extremum.
    test=[-length/2,length/2]
    if abs(coef[2])>1e-18:
        turning=-coef[1]/(2*coef[2])
        if -length/2<turning<length/2:test.append(turning)
    if min(np.polynomial.polynomial.polyval(test,coef))<=0:raise ValueError('Nonpositive model radius on requested display domain; shorten length')
    k=np.deg2rad(parameters['slew_deg_per_nm']);omega=parameters['relative_radial_roll_deg_per_nm'];rho0=parameters['roll_at_registered_midpoint_deg'];nm_per_px=pixel_size*.1;rows=[];poses=[];support=parameters['primary_common_core_s_nm']
    for tid in range(1,order+1):
        for j,sv in enumerate(s):
            phi=2*np.pi*(tid-1)/order+k*sv;er=np.array([np.cos(phi),np.sin(phi),0.]);ep=np.array([-np.sin(phi),np.cos(phi),0.]);dr=coef[1]+2*coef[2]*sv;tangent=unit(np.array([0.,0.,1.])+dr*er+r[j]*k*ep)
            yy=unit(-er+tangent*(er@tangent));xx=np.cross(yy,tangent);rotation=np.column_stack([xx,yy,tangent])@rz(np.deg2rad(rho0+omega*sv));eu=pose_euler(rotation);p=np.array([r[j]*er[0],r[j]*er[1],z[j]])/nm_per_px+np.array(offset_px)
            rows.append({'rlnCoordinateX':p[0],'rlnCoordinateY':p[1],'rlnCoordinateZ':p[2],'rlnOriginX':0.,'rlnOriginY':0.,'rlnOriginZ':0.,
                         'rlnAngleRot':eu[0],'rlnAngleTilt':eu[1],'rlnAnglePsi':eu[2],'rlnAreaID':1,'rlnHelicalTubeID':tid,'rlnAngleTiltPrior':eu[1],'rlnAnglePsiPrior':eu[2]})
            poses.append({'tube':tid,'axial_index':j,'s_nm':sv,'radius_nm':r[j],'model_phase_deg':np.rad2deg(phi),'model_radial_roll_deg':rho0+omega*sv,
                          'outside_joint_common_core':bool(sv<support[0]-1e-8 or sv>support[1]+1e-8),'matrix_roundtrip_error':np.max(abs(pose(eu)-rotation))})
    meta={'rotational_order':order,'pixel_size_angstrom':pixel_size,'coordinate_units':'pixels','reference_point':'AB midpoint, no outward shift',
          'requested_display_length_nm':requested_length_nm,'output_axial_span_nm':length,'sampling_step_nm':step_nm,'sampling_step_px':step_nm/nm_per_px,
          'sampling_metric':'uniform axial (legacy v3)','length_rounding':'floor periods for core; Python nearest/ties-to-even round otherwise',
          'intervals':n,'points_per_track':n+1,'total_points':len(rows),'statistical_s_domain_nm':[-length/2,length/2],
          'joint_common_core_s_nm':support,'model_predicted_points_outside_common_core':sum(p['outside_joint_common_core'] for p in poses),
          'canonical_offset_px':list(offset_px),'statistical_midpoint_axis_output_xyz_px':[offset_px[0],offset_px[1],offset_px[2]+length/(2*nm_per_px)],
          'has_sample_layer_at_statistical_midpoint':bool(np.any(abs(s)<1e-8)),
          'negative_XY_coordinates_expected_in_zero_centered_canonical_frame':True,
          'Euler_contract':'Rz(-psi)Ry(-tilt)Rz(-rot); local+Z tangent; inward-radial frame then Rz(relative roll)',
          'is_particle_extraction_STAR':False,'is_density_rendered':False,'is_biological_full_length':False,'matrix_roundtrip_max_error':max(p['matrix_roundtrip_error'] for p in poses)}
    return rows,poses,meta


def write_reference_star(path,rows,pixel_size):
    columns=COORD+['rlnOriginX','rlnOriginY','rlnOriginZ']+ANGLES+['rlnAreaID','rlnHelicalTubeID','rlnAngleTiltPrior','rlnAnglePsiPrior']
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        f.write('# C9_REFERENCE_GEOMETRY\n# pixel_size_angstrom: '+format(pixel_size,'.10g')+'\n# Canonical AB reference, pixels; not extracted particles or rendered density.\n\ndata_\n\nloop_\n')
        for i,name in enumerate(columns,1):f.write('_'+name+' #'+str(i)+'\n')
        for row in rows:f.write('\t'.join(str(int(row[k])) if k in ['rlnAreaID','rlnHelicalTubeID'] else format(row[k],'.10f') for k in columns)+'\n')
    reread=starfile.read(path)
    if len(reread)!=len(rows) or list(reread.columns)!=columns:raise ValueError('STAR write/read schema mismatch')
    got=reread[columns].to_numpy(float);expected=np.array([[r[k] for k in columns] for r in rows])
    if not np.isfinite(got).all() or np.max(abs(got-expected))>1e-8:raise ValueError('STAR readback values changed beyond print tolerance')


def censoring_annotations_from_contract(obj):
    """Preserve dataset-level facts across saved summary/reference wrappers, not BB labels."""
    allowed={'not-assessed','known-present','known-absent'};annotations=[]
    for part in [obj,obj.get('sampling_summary'),obj.get('sampling')]:
        if part is None:continue
        if not isinstance(part,dict):raise ValueError('Invalid saved censoring metadata container')
        values=part.get('all_recorded_censoring_annotations',[])
        if not isinstance(values,list):raise ValueError('Saved censoring annotations must be a list')
        annotations.extend(values)
        annotation=part.get('input_censoring_annotation')
        if annotation is not None:annotations.append(annotation)
        known=part.get('known_truncated_tracks_recorded',False)
        if not isinstance(known,bool):raise ValueError('Saved known-truncation flag must be Boolean')
        if known:annotations.append('known-present')
    if any(v not in allowed for v in annotations):raise ValueError('Unknown saved input-censoring annotation')
    return sorted(set(annotations))


def sampling_summary(coverage,a,excluded_BBs=None,require_selected_length=True,inherited_censoring_annotations=None):
    """Empirical quantile of an explicitly chosen observed metric; no censor correction."""
    if not coverage:raise ValueError('No qualifying tracks for sampling/observed extent')
    ids=[(str(r['source']),int(r['area'])) for r in coverage]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate BB identities in saved coverage records')
    arcs=np.array([float(r['max_track_polyline_including_gap_chords_nm']) for r in coverage]);pca=np.array([float(r['PCA_tracked_union_span_nm']) for r in coverage]);steps=np.array([float(r['median_track_median_step_nm']) for r in coverage])
    if not np.isfinite(np.r_[arcs,pca,steps]).all() or min(np.r_[arcs,pca,steps])<=0:raise ValueError('Invalid observed extent or sampling step')
    required=['primary_axis_tracked_union_span_nm','primary_length_axis_role','primary_axis_x','primary_axis_y','primary_axis_z']
    missing=[str(r['source'])+'_A'+str(r['area']) for r in coverage if not all(k in r for k in required)]
    primary=None
    if not missing:
        primary=np.array([float(r['primary_axis_tracked_union_span_nm']) for r in coverage])
        for r in coverage:
            ax=np.array([r['primary_axis_x'],r['primary_axis_y'],r['primary_axis_z']],float)
            if not np.isfinite(ax).all() or abs(np.linalg.norm(ax)-1)>1e-7:raise ValueError('Saved primary length axis is not finite/unit')
        if not np.isfinite(primary).all() or min(primary)<=0:raise ValueError('Invalid primary-axis observed extent')
    if a.length_estimator=='track-coverage':
        values=arcs;axis_rule='not applicable: legacy per-track 3D polyline';metric='max qualifying-track polyline including gap chords'
    elif a.length_axis=='pca':
        values=pca;axis_rule='equal-track pose-directed PCA for every BB';metric='all qualifying points max-minus-min on one BB PCA axis'
    else:
        values=primary;axis_rule='selected BB geometry axis when available, explicit PCA-tangent fallback otherwise';metric='all qualifying points max-minus-min on the recorded primary/fallback unit BB axis'
    if values is None and require_selected_length:
        raise ValueError('Saved model lacks primary-axis observed spans/provenance for '+', '.join(missing)+'. Re-run native inputs or explicitly choose --length-axis pca / --length-estimator track-coverage; no silent fallback.')
    learned=float(np.median(steps));rng=np.random.default_rng(a.length_seed);q=None;interval=None
    if values is not None:
        q=float(np.quantile(values,a.length_quantile,method='linear'))
        boot=np.quantile(values[rng.integers(0,len(values),(a.length_bootstrap,len(values)))],a.length_quantile,axis=1,method='linear');interval=np.quantile(boot,[.05,.95])
    annotations=sorted(set([a.input_censoring]+[r.get('input_censoring_annotation','not-assessed') for r in coverage]+list(inherited_censoring_annotations or [])))
    return {'length_contract_version':2,'coverage_BB_labels':len(coverage),'coverage_records':coverage,'learned_step_nm':learned,'learned_step_px':learned/(a.pixel_size*.1),
            'step_estimator':'median_BB(median_track(median consecutive Euclidean point step))); same qualifying BB cohort as length',
            'length_estimator':a.length_estimator,'length_axis':a.length_axis if a.length_estimator=='axis-span' else 'not-applicable','selected_length_axis_rule':axis_rule,'selected_length_metric':metric,
            'length_quantile':a.length_quantile,'quantile_method':'numpy linear','selected_length_quantile_nm':q,
            'legacy_max_track_quantile_nm':float(np.quantile(arcs,a.length_quantile,method='linear')),
            'all_BB_PCA_axis_span_quantile_nm':float(np.quantile(pca,a.length_quantile,method='linear')),
            'primary_axis_span_quantile_nm':float(np.quantile(primary,a.length_quantile,method='linear')) if primary is not None else None,
            'missing_primary_span_sources':missing,'observed_length_BB_bootstrap90_interval_nm':interval,'length_bootstrap_replicates':a.length_bootstrap,
            'length_bootstrap_scope':'fixed per-BB axis and observed scalar, whole-BB empirical resampling; not censoring correction or biological full-length CI',
            'excluded_BBs_without_qualifying_tracks':excluded_BBs if excluded_BBs is not None else [],'exclusion_list_source':'native input ledger or stored complete list' if excluded_BBs is not None else 'not stored in older cached contract',
            'input_censoring_annotation':a.input_censoring,'all_recorded_censoring_annotations':annotations,'known_truncated_tracks_recorded':'known-present' in annotations,
            'censoring_correction_performed':False,'endpoint_completeness_inferred':False,'span_is_extreme_range_not_connected_coverage_measure':True,
            'is_guaranteed_anatomical_full_length_lower_bound':False,'is_biological_length_or_lattice_period':False}


def save_joint_outputs(out,run,a):
    primary=out/'primary';primary.mkdir();fits={k:{kk:vv for kk,vv in run[k].items() if kk not in ['base_weights','effective_weights','residuals','fitted']} for k in ['radius_fit','phase_fit','roll_fit']}
    dump(primary/'joint_model.json',{'summary':compact(run),**fits,'roll_center_QC':run['roll_center_QC'],'affine_equivalence':run['affine_equivalence']})
    csvout(primary/'per_BB_joint_coefficients.csv',run['per_BB']);csvout(primary/'joint_radius_particles.csv',run['radius_rows']);csvout(primary/'joint_angle_particles.csv',run['angle_rows'])
    bs,pr,draws=bootstrap(run,a.bootstrap,a.seed);dump(primary/'BB_bootstrap_summary.json',bs);csvout(primary/'BB_bootstrap_draws.csv',draws);csvout(primary/'joint_profile.csv',pr)
    csvout(primary/'leave_one_BB_out.csv',leave_one_BB(run));dump(primary/'pooled_FE_diagnostic.json',pooled_diagnostic(run));dump(primary/'registration_sensitivity.json',registration_sensitivity(run,seed=a.seed+1))
    half=max(m['own_span_nm']/2 for m in run['BB_metadata']);csvout(primary/'joint_support_profile.csv',support_counts(run,np.linspace(-half,half,251)))
    if not a.no_plots:
        if plt is None:raise ValueError('Install matplotlib or supply --no-plots')
        plot_result(primary,run,pr)


def run_self_test():
    # Exact unequal-BB polynomial and sum-zero oracle, no biological sample claim.
    x=np.concatenate([np.linspace(-1,1,9),np.linspace(-.6,.8,13),np.linspace(-.9,.7,11)]);bb=np.repeat(np.arange(3),[9,13,11]);tr=np.array(['T'+str(b) for b in bb]);coef=np.array([[100,2,-3],[104,-5,-6],[98,1,-2.]])
    y=np.array([np.polynomial.polynomial.polyval(xi,coef[b]) for xi,b in zip(x,bb)]);ft=fit_joint(x,y,bb,tr,np.ones(len(x)),3)
    assert np.max(abs(ft['mean_coefficients_ascending']-coef.mean(0)))<1e-10
    poles=[]
    for tilt in [0.,1e-12,np.pi-1e-12,np.pi]:
        R=rz(.37)@ry(tilt)@rz(-.63);poles.append(float(np.max(abs(pose(pose_euler(R))-R))))
    assert max(poles)<1e-9
    params={'R_physical_coefficients_for_s_nm':[101.,-.01,-.0001],'slew_deg_per_nm':-.04,'relative_radial_roll_deg_per_nm':.06,
            'roll_at_registered_midpoint_deg':-32.,'primary_common_core_s_nm':[-100.,100.]}
    rows,poses,meta=reference_positions(params,310.,10.,9,'coverage',3.)
    assert len(rows)==9*32 and not meta['has_sample_layer_at_statistical_midpoint']
    matrices=np.array([pose([r[k] for k in ANGLES]) for r in rows]);points=np.array([[r[k] for k in COORD] for r in rows]);n=meta['points_per_track'];err=0.
    for tube in range(9):
        Q=rz(2*np.pi*tube/9);err=max(err,float(np.max(abs(matrices[tube*n:(tube+1)*n]-Q@matrices[:n]))))
        assert np.max(abs(points[tube*n:(tube+1)*n]-points[:n]@Q.T))<1e-9
    assert err<1e-9 and meta['matrix_roundtrip_max_error']<1e-9
    return {'self_test_passed':True,'joint_mean_max_error':float(np.max(abs(ft['mean_coefficients_ascending']-coef.mean(0)))),
            'Euler_pole_matrix_max_error':max(poles),'C9_pose_covariance_max_error':err,'STAR_point_count':len(rows),'reference_extrapolation_flag_tested':True,
            'scope':'synthetic software tests, not anatomical validation'}


def main(argv=None):
    a=parse_arguments(argv)
    if a.self_test:
        print(json.dumps(run_self_test(),indent=2));return
    inherited_censoring=[]
    out=Path(a.output_dir)
    if out.exists():raise FileExistsError('Refusing to overwrite output directory: '+str(out))
    if a.model_json:
        model_input_hash=sha(a.model_json)
        obj=json.loads(Path(a.model_json).read_text(encoding='utf-8'));summary=obj.get('summary',obj.get('joint_parameters',obj))
        inherited_censoring=censoring_annotations_from_contract(obj)
        if 'R_physical_coefficients_for_s_nm' not in summary:
            summary={'R_physical_coefficients_for_s_nm':obj['radius_polynomial_ascending_s_nm'],'slew_deg_per_nm':obj['phase_rate_deg_per_nm'],
                     'relative_radial_roll_deg_per_nm':obj['relative_radial_roll_rate_deg_per_nm'],'roll_at_registered_midpoint_deg':obj['relative_radial_roll_at_midpoint_deg'],
                     'primary_common_core_s_nm':obj['primary_no_BB_observed_domain_extrapolation_range_s_nm'],'common_core_span_nm':obj['common_core_span_nm']}
        ss=obj.get('sampling_summary')
        if ss is not None and ss.get('coverage_records'):
            need_data_length=a.reference_length_nm is None and a.length_mode=='coverage'
            ss=sampling_summary(ss['coverage_records'],a,excluded_BBs=ss.get('excluded_BBs_without_qualifying_tracks'),require_selected_length=need_data_length,inherited_censoring_annotations=inherited_censoring)
        if a.period is None and a.step_nm is None and ss is None:raise ValueError('Generation-only model lacks learned period; supply --period in px or --step-nm')
        if a.reference_length_nm is None and a.length_mode=='coverage' and ss is None:raise ValueError('Generation-only model lacks coverage data; supply --reference-length-nm or --length-mode core')
        out.mkdir(parents=True);models=None;run=None;manifest=[]
    else:
        pattern=str(Path(a.input_dir)/'*.star') if a.input_dir else a.input_glob;paths=sorted(Path(p) for p in glob.glob(pattern,recursive=True) if Path(p).is_file())
        if not paths:raise ValueError('No input STARs matched. Set INPUT_STAR_GLOB or --input-glob/--input-dir.')
        if len({p.name for p in paths})!=len(paths):raise ValueError('Input basenames must be unique for portable BB IDs')
        out.mkdir(parents=True);groups,manifest,coverage=collect_inputs(paths,a);models={};geometry_models={};ledger=[]
        for name,record in groups.items():
            tr=record['tracks'];row={k:v for k,v in record.items() if k!='tracks'};row['BB']=name;row['n_qualifying_tracks']=len(tr);row['geometry_axis_available']=False;row['input_censoring_annotation']=a.input_censoring
            if len(tr)<a.minimum_tracks:row.update({'parameter_eligible':False,'reason':'insufficient independent tracks for an unconstrained radial center'})
            else:
                try:
                    print('FIT',name,flush=True);g,baseline=fit_geometry_BB(tr,a)
                    geometry_models[name]={'geometry':g};row['geometry_axis_available']=True;dest=out/'per_BB'/name
                    dump(dest/'geometry.json',{k:v for k,v in g.items() if k!='rows'})
                    angles=angle_fit(tr,g,degree=1,loss=a.loss);models[name]={**record,'geometry':g,'angles':angles,'PCA_geometry':baseline,'axis_method':a.axis_method};row['parameter_eligible']=True
                    dump(dest/'model.json',{'geometry':{k:v for k,v in g.items() if k!='rows'},'angles':{k:{kk:vv for kk,vv in v.items() if kk not in ['effective','residual']} if isinstance(v,dict) else v for k,v in angles.items() if k not in ['particles','per_track']}})
                    csvout(dest/'per_track_angles.csv',angles['per_track'])
                except Exception as ex:row.update({'parameter_eligible':False,**failure_row(ex)})
            ledger.append(row)
        coverage=annotate_length_axes(groups,coverage,geometry_models,a)
        excluded=[{'source':r['source'],'area':r['area'],'n_input_points':r['n_input_points'],'reason':'no track meets minimum-particles'} for r in groups.values() if not r['tracks']]
        ss=sampling_summary(coverage,a,excluded_BBs=excluded)
        length_by_BB={r['source']+'_A'+str(r['area']):r for r in coverage}
        for row in ledger:
            cr=length_by_BB.get(row['BB']);row['observed_length_eligible']=cr is not None
            if cr is not None:
                row['primary_length_axis_role']=cr['primary_length_axis_role'];row['primary_axis_tracked_union_span_nm']=cr['primary_axis_tracked_union_span_nm'];row['PCA_tracked_union_span_nm']=cr['PCA_tracked_union_span_nm']
        csvout(out/'all_BB_information_ledger.csv',ledger);csvout(out/'sampling_coverage.csv',coverage)
        run=joint_from_BB(models,a.loss);summary=compact(run);save_joint_outputs(out,run,a);sensitivity=[]
        # Same BB cohort or an explicit failure, never silently compare different cohorts.
        alternative={}
        for name,m in models.items():
            try:
                if a.axis_method=='global':g=m['PCA_geometry'];method='pca'
                else:
                    g=global_axis_fit(m['tracks'],m['PCA_geometry']);method='global'
                    if a.loss=='wls':
                        oldQC=g.get('axis_method_QC',{});g=geometry_fit(m['tracks'],g['axis'],q=g['q'],L=g['L'],loss='wls');g['axis_method_QC']=oldQC;g['axis_method_QC']['final_profile']='WLS profile on WLS circular-surface axis'
                aa=angle_fit(m['tracks'],g,loss=a.loss);alternative[name]={**m,'geometry':g,'angles':aa,'axis_method':method}
            except Exception as ex:sensitivity.append({'BB':name,**failure_row(ex)})
        if len(alternative)==len(models):sensitivity.append({'same_cohort_axis_alternative':True,'success':True,'summary':compact(joint_from_BB(alternative,a.loss))})
        dump(out/'axis_sensitivity.json',sensitivity)
        if a.diagnostics=='full':
            loto,blocks=full_diagnostics(groups,models,a);csvout(out/'leave_one_track_out.csv',loto);csvout(out/'blocked_radius_CV.csv',blocks)
        for p,m in zip(paths,manifest):
            if sha(p)!=m['sha256']:raise RuntimeError('Input changed during calculation: '+p.name)
    step=a.step_nm if a.step_nm is not None else a.period*a.pixel_size*.1 if a.period is not None else ss['learned_step_nm']
    if a.reference_length_nm is not None:length=a.reference_length_nm;mode='manual'
    elif a.length_mode=='core':length=summary['common_core_span_nm'];mode='core'
    else:length=ss['selected_length_quantile_nm'];mode='coverage'
    rows,pose_rows,refmeta=reference_positions(summary,length,step,a.c9_order,mode,a.pixel_size,a.canonical_offset_px)
    recorded_annotations=sorted(set([a.input_censoring]+inherited_censoring+(ss.get('all_recorded_censoring_annotations',[]) if ss is not None else [])))
    known_truncated='known-present' in recorded_annotations
    refmeta.update({'all_recorded_censoring_annotations':recorded_annotations,
        'configured_length_estimator':a.length_estimator,'configured_length_axis':a.length_axis,
        'applied_display_length_basis':ss['selected_length_metric'] if mode=='coverage' else mode,
        'input_censoring_annotation':a.input_censoring,'known_truncated_tracks_recorded':known_truncated,
        'censoring_correction_performed':False,'endpoint_completeness_inferred':False,'is_guaranteed_anatomical_full_length_lower_bound':False})
    write_reference_star(out/a.output_star_name,rows,a.pixel_size);csvout(out/'reference_particle_contract.csv',pose_rows)
    dump(out/'reference_contract.json',{'reference_contract_version':2,'input_censoring_annotation':a.input_censoring,'all_recorded_censoring_annotations':recorded_annotations,'known_truncated_tracks_recorded':known_truncated,
        'sampling':refmeta,'length_selection_mode':mode,'sampling_summary':ss,'joint_parameters':summary,
        'no_density_rendered':True,'canvas_translation_does_not_change_geometry':True,'map_origin_and_renderer_local_flips_are_separate_contracts':True})
    dump(out/'joint_parameters.json',{'summary':summary,'sampling_summary':ss,'version':VERSION,'model_reference_point':'AB midpoint','registration':'observed midpoint, no stretch',
        'input_censoring_annotation':a.input_censoring,'all_recorded_censoring_annotations':recorded_annotations,'known_truncated_tracks_recorded':known_truncated})
    if a.model_json and sha(a.model_json)!=model_input_hash:raise RuntimeError('Generation input model changed during execution')
    effective={k:v for k,v in vars(a).items() if k not in ['input_glob','input_dir','model_json','output_dir']}
    effective.update({'registration':'observed midpoint, no length stretch','common_numerical_scale_nm':SCALE,'mode':'generation-only' if a.model_json else 'native-fullraw-joint'})
    dump(out/'input_manifest.json',{'effective_configuration':effective,'software_versions':dependency_versions(),
         'generation_only':bool(a.model_json),'source_model_file':Path(a.model_json).name if a.model_json else None,'source_model_sha256':model_input_hash if a.model_json else None,
         'sources':manifest,'input_files_unchanged':True,'source_paths_are_ids_not_private_absolute_paths':True,
         'algorithm_version':VERSION,'script_sha256':sha(Path(__file__)),'python_version':sys.version.split()[0],'numpy_version':np.__version__,
         'estimation_settings':{'pixel_size_angstrom':a.pixel_size,'axis_method':a.axis_method,'loss':a.loss,'minimum_particles':a.minimum_particles,'minimum_tracks':a.minimum_tracks,
                                'radius_degree':a.radius_degree,'phase_degree':a.phase_degree,'roll_degree':a.roll_degree,'bootstrap':a.bootstrap,'seed':a.seed},
         'no_input_STAR_writes':True,'no_renderer_execution':True})
    print(json.dumps(clean({'output_star_name':a.output_star_name,'joint_parameters':summary,'reference':refmeta}),indent=2),flush=True)

if __name__=='__main__':
    main()
