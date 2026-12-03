"""Axis-span tests use known projected ranges, not anatomical length or private data."""
from pathlib import Path
import argparse,copy,importlib.util,sys,unittest,contextlib,io,json,tempfile
import numpy as np
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parents[1]/'fit_c9_reference.py'
spec=importlib.util.spec_from_file_location('observed_length_estimator',P);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def args(**overrides):
    a=m.parse_arguments(['--bootstrap','100','--length-bootstrap','100'])
    for k,v in overrides.items():setattr(a,k,v)
    return a

def fixture():
    def track(src,tid,x,z0,z1):
        p=np.c_[np.repeat(x,4),np.zeros(4),np.linspace(z0,z1,4)];return m.make_track(src+'.star',1,tid,p,np.zeros((4,3)),np.arange(4))
    A=[track('A',1,-100,0,30),track('A',2,100,40,70),track('A',3,0,20,50)];B=[track('B',1,0,0,20)]
    groups={'A_A1':{'tracks':A},'B_A1':{'tracks':B}}
    cov=[{'source':'A','area':1,'max_track_polyline_including_gap_chords_nm':30.,'PCA_tracked_union_span_nm':70.,'median_track_median_step_nm':10.},
         {'source':'B','area':1,'max_track_polyline_including_gap_chords_nm':20.,'PCA_tracked_union_span_nm':20.,'median_track_median_step_nm':20/3}]
    # Deliberately tilted candidate axis illustrates that a projected hull is not a true-length lower bound.
    ax=np.array([.5,0.,np.sqrt(3)/2]);geom={'A_A1':{'geometry':{'axis':ax}}}
    return groups,cov,geom

class ObservedLengthTests(unittest.TestCase):
    def test_defaults_and_old_interface_are_explicit(self):
        a=args();self.assertEqual(a.length_estimator,'axis-span');self.assertEqual(a.length_axis,'primary');self.assertEqual(a.input_censoring,'not-assessed')
        self.assertEqual(args(length_estimator='track-coverage').length_estimator,'track-coverage')
    def test_common_axis_extrema_and_fallback(self):
        groups,cov,geom=fixture();a=args(input_censoring='known-present');out=m.annotate_length_axes(groups,cov,geom,a)
        pts=np.vstack([t.points for t in groups['A_A1']['tracks']]);expected=np.ptp(pts@geom['A_A1']['geometry']['axis'])
        self.assertAlmostEqual(out[0]['primary_axis_tracked_union_span_nm'],expected,places=10)
        self.assertEqual(out[0]['primary_length_axis_role'],'selected-global-geometry');self.assertFalse(out[0]['primary_length_axis_is_fallback'])
        self.assertAlmostEqual(out[1]['primary_axis_tracked_union_span_nm'],20.,places=10);self.assertTrue(out[1]['primary_length_axis_is_fallback'])
    def test_geometry_axis_does_not_require_angle_eligibility(self):
        groups,cov,geom=fixture();self.assertNotIn('angles',geom['A_A1']);out=m.annotate_length_axes(groups,cov,geom,args())
        self.assertTrue(out[0]['geometry_axis_available']);self.assertFalse(out[0]['primary_length_axis_is_fallback'])
    def test_axis_span_is_not_connected_length_or_longest_track(self):
        groups,cov,_=fixture();out=m.annotate_length_axes(groups,cov,{},args())
        self.assertAlmostEqual(out[0]['PCA_tracked_union_span_nm'],70.)
        self.assertEqual(out[0]['max_track_polyline_including_gap_chords_nm'],30.)
        # The union of intervals [0,30],[20,50],[40,70] happens to be connected here;
        # all-point extrema remain 70 even if an internal interval were unobserved.
        groups['A_A1']['tracks']=groups['A_A1']['tracks'][:2]
        out=m.annotate_length_axes(groups,cov,{},args());self.assertAlmostEqual(out[0]['PCA_tracked_union_span_nm'],70.)
    def test_quantiles_same_cohort_and_no_censoring_correction(self):
        groups,cov,geom=fixture();a=args(input_censoring='known-present');out=m.annotate_length_axes(groups,cov,geom,a);s=m.sampling_summary(out,a,excluded_BBs=[])
        primary=[r['primary_axis_tracked_union_span_nm'] for r in out]
        self.assertAlmostEqual(s['selected_length_quantile_nm'],np.quantile(primary,.6,method='linear'))
        self.assertAlmostEqual(s['all_BB_PCA_axis_span_quantile_nm'],50.)
        self.assertAlmostEqual(s['legacy_max_track_quantile_nm'],26.)
        self.assertAlmostEqual(s['learned_step_nm'],25/3)
        self.assertTrue(s['known_truncated_tracks_recorded']);self.assertFalse(s['censoring_correction_performed']);self.assertFalse(s['is_guaranteed_anatomical_full_length_lower_bound'])
    def test_all_pca_and_legacy_selection(self):
        groups,cov,geom=fixture();out=m.annotate_length_axes(groups,cov,geom,args())
        s=m.sampling_summary(out,args(length_axis='pca'));self.assertAlmostEqual(s['selected_length_quantile_nm'],50.)
        old=m.sampling_summary(out,args(length_estimator='track-coverage'));self.assertAlmostEqual(old['selected_length_quantile_nm'],26.);self.assertEqual(old['length_axis'],'not-applicable')
    def test_older_contract_requires_explicit_available_metric(self):
        _,cov,_=fixture()
        with self.assertRaisesRegex(ValueError,'no silent fallback'):m.sampling_summary(cov,args())
        self.assertAlmostEqual(m.sampling_summary(cov,args(length_axis='pca'))['selected_length_quantile_nm'],50.)
        self.assertAlmostEqual(m.sampling_summary(cov,args(length_estimator='track-coverage'))['selected_length_quantile_nm'],26.)
        self.assertIsNone(m.sampling_summary(cov,args(),require_selected_length=False)['selected_length_quantile_nm'])
    def test_inherited_known_present_annotation_is_not_erased(self):
        groups,cov,geom=fixture();out=m.annotate_length_axes(groups,cov,geom,args(input_censoring='known-present'))
        s=m.sampling_summary(out,args(input_censoring='not-assessed'));self.assertTrue(s['known_truncated_tracks_recorded']);self.assertEqual(s['input_censoring_annotation'],'not-assessed')
    def test_explicit_zero_qualifying_exclusion_and_duplicate_rejection(self):
        groups,cov,geom=fixture();out=m.annotate_length_axes(groups,cov,geom,args());excluded=[{'source':'EMPTY','area':1,'reason':'no track meets minimum-particles'}]
        s=m.sampling_summary(out,args(),excluded_BBs=excluded);self.assertEqual(s['excluded_BBs_without_qualifying_tracks'],excluded);self.assertEqual(s['coverage_BB_labels'],2)
        with self.assertRaises(ValueError):m.sampling_summary(out+[copy.deepcopy(out[0])],args())
    def test_saved_primary_axis_unit_validation(self):
        groups,cov,geom=fixture();out=m.annotate_length_axes(groups,cov,geom,args());out[0]['primary_axis_x']=7.
        with self.assertRaisesRegex(ValueError,'unit'):m.sampling_summary(out,args())

    def test_summary_only_censoring_fact_survives_multiple_generations(self):
        groups,cov,geom=fixture();cov=m.annotate_length_axes(groups,cov,geom,args())
        summary={'R_physical_coefficients_for_s_nm':[100.,-.01,-.0001],'slew_deg_per_nm':-.04,'relative_radial_roll_deg_per_nm':.06,'roll_at_registered_midpoint_deg':-32.,'primary_common_core_s_nm':[-100.,100.],'common_core_span_nm':200.}
        with tempfile.TemporaryDirectory(prefix='bb-censor-chain-') as d:
            root=Path(d).resolve();self.assertEqual(root.parent,Path(tempfile.gettempdir()).resolve())
            model=root/'source.json';model.write_text(json.dumps({'summary':summary,'sampling_summary':{'coverage_records':cov}}),encoding='utf-8')
            for i in range(3):
                out=root/('g'+str(i));command=['--model-json',str(model),'--output-dir',str(out),'--length-bootstrap','100','--no-plots']
                if i==0:command+=['--input-censoring','known-present']
                with contextlib.redirect_stdout(io.StringIO()):m.main(command)
                loaded=json.loads((out/'joint_parameters.json').read_text(encoding='utf-8'));self.assertTrue(loaded['known_truncated_tracks_recorded'])
                self.assertIn('known-present',loaded['all_recorded_censoring_annotations'])
                self.assertTrue(loaded['sampling_summary']['known_truncated_tracks_recorded'])
                self.assertTrue(all(r['input_censoring_annotation']=='not-assessed' for r in loaded['sampling_summary']['coverage_records']))
                model=out/('reference_contract.json' if i%2==0 else 'joint_parameters.json')
    def test_manual_model_without_sampling_summary_keeps_censoring_fact(self):
        summary={'R_physical_coefficients_for_s_nm':[100.,-.01,-.0001],'slew_deg_per_nm':-.04,'relative_radial_roll_deg_per_nm':.06,'roll_at_registered_midpoint_deg':-32.,'primary_common_core_s_nm':[-100.,100.],'common_core_span_nm':200.}
        with tempfile.TemporaryDirectory(prefix='bb-censor-manual-') as d:
            root=Path(d).resolve();self.assertEqual(root.parent,Path(tempfile.gettempdir()).resolve());model=root/'model.json';model.write_text(json.dumps({'summary':summary}),encoding='utf-8')
            for i in range(2):
                out=root/('g'+str(i));command=['--model-json',str(model),'--output-dir',str(out),'--reference-length-nm','160','--step-nm','8','--no-plots']
                if i==0:command+=['--input-censoring','known-present']
                with contextlib.redirect_stdout(io.StringIO()):m.main(command)
                obj=json.loads((out/'reference_contract.json').read_text(encoding='utf-8'));self.assertTrue(obj['known_truncated_tracks_recorded']);self.assertTrue(obj['sampling']['known_truncated_tracks_recorded'])
                model=out/'joint_parameters.json'

if __name__=='__main__':unittest.main()
