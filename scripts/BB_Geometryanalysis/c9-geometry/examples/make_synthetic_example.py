"""Create noiseless, known-truth BB input STARs; no real experimental data."""
from pathlib import Path
import argparse,importlib.util,json,sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.dont_write_bytecode=True

def load_estimator():
    path=Path(__file__).resolve().parents[1]/'fit_c9_reference.py'
    spec=importlib.util.spec_from_file_location('synthetic_estimator',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def create_example(output_dir,pixel_size=3.0):
    out=Path(output_dir)
    if out.exists():raise FileExistsError('Refuse to overwrite synthetic input')
    if pixel_size<=0:raise ValueError('pixel_size must be positive')
    out.mkdir(parents=True);m=load_estimator();offsets=[-2.,0.,2.,1.];rates=[-.04,-.05,-.045,-.055];rolls=[.05,.065,.06,.055];centers=[-30.,-32.,-34.,-31.]
    columns=m.COORD+['rlnOriginX','rlnOriginY','rlnOriginZ']+m.ANGLES+['rlnAreaID','rlnHelicalTubeID','rlnAngleTiltPrior','rlnAnglePsiPrior']
    for b in range(4):
        Q=Rotation.from_euler('ZY',[15+11*b,20+7*b],degrees=True).as_matrix();rows=[]
        for tid in range(1,10):
            for s in np.linspace(-200.,200.,51):
                radius=100+offsets[b]-.01*s-.0001*s*s;dr=-.01-.0002*s;phi=.13+2*np.pi*(tid-1)/9+np.deg2rad(rates[b])*s
                er=np.array([np.cos(phi),np.sin(phi),0.]);ep=np.array([-np.sin(phi),np.cos(phi),0.]);t=np.array([0.,0.,1.])+dr*er+radius*np.deg2rad(rates[b])*ep;t/=np.linalg.norm(t)
                y=-er+t*(er@t);y/=np.linalg.norm(y);x=np.cross(y,t);rho=np.deg2rad(centers[b]+rolls[b]*s)
                Z=Rotation.from_rotvec(np.array([0.,0.,rho])).as_matrix();R=Q@np.column_stack([x,y,t])@Z
                aa,bb,cc=Rotation.from_matrix(R).as_euler('ZYZ');eu=np.rad2deg([np.pi-cc,bb,-np.pi-aa]);eu[[0,2]]=(eu[[0,2]]+180)%360-180
                if np.max(abs(m.pose(eu)-R))>1e-10:raise ValueError('Independent SciPy Euler mapping failed')
                point=(Q@np.array([radius*er[0],radius*er[1],s])+np.array([300.,300.,300.]))/(pixel_size*.1)
                vals=[*point,0.,0.,0.,*eu,1,tid,eu[1],eu[2]];rows.append(vals)
        with (out/f'synthetic_bb_{b+1}.star').open('x',encoding='utf-8',newline='\n') as f:
            f.write('# SYNTHETIC SOFTWARE-VALIDATION INPUT, NOT EXPERIMENTAL DATA\n\ndata_\n\nloop_\n')
            for k,c in enumerate(columns,1):f.write('_'+c+' #'+str(k)+'\n')
            for row in rows:f.write('\t'.join(format(float(v),'.10f') for v in row)+'\n')
    truth={'synthetic_only':True,'pixel_size_angstrom':pixel_size,'n_BBs':4,'n_tracks':36,'n_points':1836,
           'R_physical_coefficients_for_s_nm':[100.25,-.01,-.0001],'slew_deg_per_nm':float(np.mean(rates)),
           'relative_radial_roll_deg_per_nm':float(np.mean(rolls)),
           'roll_at_registered_midpoint_deg':float(np.rad2deg(np.angle(np.mean(np.exp(1j*np.deg2rad(centers)))))),
           'observed_span_nm':400.,'note':'Shared midpoint and true axes are known only for this noiseless software fixture.'}
    (out/'expected_truth.json').write_text(json.dumps(truth,indent=2),encoding='utf-8');return truth

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',required=True);p.add_argument('--pixel-size',type=float,default=3.);a=p.parse_args()
    print(json.dumps(create_example(a.output_dir,a.pixel_size),indent=2))
