"""Portable software tests. No project paths or unpublished inputs are required."""
from pathlib import Path
import contextlib,hashlib,importlib.util,io,json,sys,tempfile,unittest
import numpy as np
from scipy.spatial.transform import Rotation
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
m=load(ROOT/'fit_c9_reference.py','test_public_estimator');example=load(ROOT/'examples/make_synthetic_example.py','test_example')

class PortablePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch=tempfile.TemporaryDirectory(prefix='bb-c9-public-tests-');cls.root=Path(cls.scratch.name).resolve()
        # Verify the absolute cleanup target is our newly created system-temp folder.
        assert cls.root.parent==Path(tempfile.gettempdir()).resolve() and cls.root.name.startswith('bb-c9-public-tests-')
        cls.inputs=cls.root/'inputs';cls.truth=example.create_example(cls.inputs);cls.results=cls.root/'results'
        with contextlib.redirect_stdout(io.StringIO()):
            m.main(['--input-glob',str(cls.inputs/'*.star'),'--output-dir',str(cls.results),'--bootstrap','100','--length-bootstrap','100','--diagnostics','basic','--no-plots'])
        cls.summary=json.loads((cls.results/'joint_parameters.json').read_text(encoding='utf-8'))['summary']
    @classmethod
    def tearDownClass(cls):
        assert Path(cls.scratch.name).resolve()==cls.root
        cls.scratch.cleanup()
    def test_builtin_selftest(self):
        self.assertTrue(m.run_self_test()['self_test_passed'])
    def test_fullraw_known_truth(self):
        self.assertEqual(self.summary['n_BBs'],4)
        self.assertLess(np.max(abs(np.array(self.summary['R_physical_coefficients_for_s_nm'])-self.truth['R_physical_coefficients_for_s_nm'])),1e-4)
        for k in ['slew_deg_per_nm','relative_radial_roll_deg_per_nm','roll_at_registered_midpoint_deg']:
            self.assertAlmostEqual(self.summary[k],self.truth[k],places=5)
    def test_config_and_privacy(self):
        manifest=json.loads((self.results/'input_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['effective_configuration']['bootstrap'],100)
        self.assertEqual(manifest['effective_configuration']['length_quantile'],.6)
        self.assertNotIn(str(self.root),json.dumps(manifest))
        self.assertTrue(manifest['no_input_STAR_writes'])
    def test_joint_weights_and_means(self):
        model=json.loads((self.results/'primary/joint_model.json').read_text(encoding='utf-8'))
        for key in ['radius_fit','phase_fit','roll_fit']:
            fit=model[key];bb=np.array(fit['BB_coefficients_ascending']);mu=np.array(fit['mean_coefficients_ascending'])
            self.assertLess(np.max(abs(bb.mean(0)-mu)),1e-10)
            self.assertLess(np.max(abs(np.sum(fit['BB_deviations'],axis=0))),1e-10)
            self.assertTrue(all(abs(v-.25)<1e-12 for v in fit['QC']['BB_base_weight_sums'].values()))
    def test_reference_star_and_matrices(self):
        contract=json.loads((self.results/'reference_contract.json').read_text(encoding='utf-8'));c=contract['sampling'];pars=contract['joint_parameters'];df=m.starfile.read(self.results/'standard_centriole_C9.star')
        self.assertEqual(len(df),9*(c['intervals']+1));self.assertEqual(len(df.columns),13)
        self.assertTrue(np.all(df[['rlnOriginX','rlnOriginY','rlnOriginZ']].to_numpy()==0))
        for tid in range(1,10):
            rows=df[df.rlnHelicalTubeID==tid]
            for row in rows.itertuples(index=False):
                p=np.array([row.rlnCoordinateX,row.rlnCoordinateY,row.rlnCoordinateZ])*.3;s=p[2]-c['output_axial_span_nm']/2;coef=pars['R_physical_coefficients_for_s_nm'];R=np.polynomial.polynomial.polyval(s,coef);phi=2*np.pi*(tid-1)/9+np.deg2rad(pars['slew_deg_per_nm'])*s
                er=np.array([np.cos(phi),np.sin(phi),0.]);ep=np.array([-np.sin(phi),np.cos(phi),0.]);self.assertLess(np.max(abs(p[:2]-R*er[:2])),1e-8)
                t=np.array([0.,0.,1.])+(coef[1]+2*coef[2]*s)*er+R*np.deg2rad(pars['slew_deg_per_nm'])*ep;t/=np.linalg.norm(t);y=-er+t*(er@t);y/=np.linalg.norm(y);x=np.cross(y,t)
                rho=pars['roll_at_registered_midpoint_deg']+pars['relative_radial_roll_deg_per_nm']*s;expected=np.column_stack([x,y,t])@Rotation.from_rotvec([0,0,np.deg2rad(rho)]).as_matrix()
                got=Rotation.from_euler('ZYZ',[-row.rlnAnglePsi,-row.rlnAngleTilt,-row.rlnAngleRot],degrees=True).as_matrix()
                self.assertLess(np.max(abs(got-expected)),1e-8)
    def test_generation_from_reference_contract(self):
        replay=self.root/'replay'
        with contextlib.redirect_stdout(io.StringIO()):m.main(['--model-json',str(self.results/'reference_contract.json'),'--output-dir',str(replay),'--no-plots'])
        self.assertEqual((self.results/'standard_centriole_C9.star').read_bytes(),(replay/'standard_centriole_C9.star').read_bytes())
    def test_period_pixel_units(self):
        params=self.summary
        rows1,_,_=m.reference_positions(params,200,8.,pixel_size=3.)
        rows2,_,_=m.reference_positions(params,200,(8/.3)*3*.1,pixel_size=3.)
        a=np.array([[r[k] for k in m.COORD+m.ANGLES] for r in rows1]);b=np.array([[r[k] for k in m.COORD+m.ANGLES] for r in rows2]);self.assertLess(np.max(abs(a-b)),1e-9)
    def test_fractional_identifiers_rejected(self):
        original=m.starfile.read(self.inputs/'synthetic_bb_1.star')
        for key in ['rlnAreaID','rlnHelicalTubeID']:
            for value in [1.000005,123456.2,2**53]:
                df=original.copy();df.loc[0,key]=value;path=self.root/(key+str(value)+'.star');m.starfile.write(df,path,overwrite=False)
                with self.assertRaises(ValueError):m.read_native_star(path,3.)
    def test_near_integer_normalization(self):
        df=m.starfile.read(self.inputs/'synthetic_bb_1.star');df.loc[:,'rlnHelicalTubeID']=1.9999999999;path=self.root/'near_integer.star';m.starfile.write(df,path,overwrite=False,float_format='%.12f')
        _,_,_,tube,_=m.read_native_star(path,3.);self.assertTrue(np.all(tube==2))
    def test_legacy_and_invalid_flags(self):
        cases=[['--anchor-star','x.star'],['--anchor-area-id','1'],['--rot-knots','9'],['--phase-degree','2'],['--pixel-size','0'],['--seed','-1'],['--length-seed','-1'],['--period','20','--step-nm','8']]
        for case in cases:
            with self.subTest(case=case),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as cm:m.parse_arguments(case)
            self.assertEqual(cm.exception.code,2)
    def test_no_overwrite(self):
        before=hashlib.sha256((self.results/'standard_centriole_C9.star').read_bytes()).hexdigest()
        with self.assertRaises(FileExistsError):m.main(['--model-json',str(self.results/'joint_parameters.json'),'--output-dir',str(self.results)])
        self.assertEqual(hashlib.sha256((self.results/'standard_centriole_C9.star').read_bytes()).hexdigest(),before)

if __name__=='__main__':unittest.main()
