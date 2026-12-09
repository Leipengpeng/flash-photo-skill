_H='negative_delta_component_fraction'
_G='final.png'
_F='identity'
_E='overwrite'
_D='depth'
_C='RGB'
_B='D01'
_A='delta_linear'
from pathlib import Path
import json,tempfile,unittest,cv2,numpy as np
from PIL import Image
import delta_transfer as dt,relight_layers as common
class DeltaTests(unittest.TestCase):
	def setUp(A):A.temp=tempfile.TemporaryDirectory();A.root=Path(A.temp.name);C=np.random.default_rng(17);A.codes=C.integers(30,220,(72,96,3),dtype=np.uint8);A.source=A.root/'source.png';Image.fromarray(A.codes).save(A.source);A.relit=A.root/'relit.png';Image.fromarray(A.codes).save(A.relit);A.depth=A.root/'depth.png';Image.fromarray(np.tile(np.linspace(0,255,96).astype(np.uint8),(72,1))).save(A.depth);B=np.zeros((72,96,3),np.uint8);B[:,:48]=[242,170,133];B[:,48:]=[128,128,128];A.materials=A.root/'materials.png';Image.fromarray(B).save(A.materials);A.coverage=A.root/'coverage.png';Image.fromarray(np.pad(np.full((72,48),255,np.uint8),((0,0),(0,48)))).save(A.coverage)
	def tearDown(A):A.temp.cleanup()
	def pair(A,**B):return dt.prepare_pair(A.source,A.relit,depth=A.depth,materials=A.materials,coverage=A.coverage,registration=_F,**B)
	def test_identical_images_have_zero_fields_for_every_method(A):
		C=A.pair()
		for B in dt.METHODS:
			D=dt.filter_method(C,B)
			for E in D.values():A.assertLess(float(np.abs(E).max()),2e-06,B)
	def test_raw_linear_delta_reconstructs_reference_at_matching_grid(A):B=np.clip(A.codes.astype(int)+np.array([12,-14,7]),0,255).astype(np.uint8);Image.fromarray(B).save(A.relit);C=A.pair();D=dt.filter_method(C,_B);E=dt.compose_field(C.native,D,A.root/'reconstructed');np.testing.assert_array_equal(np.array(Image.open(A.root/'reconstructed/final.png')),B);A.assertGreater(E[_H],0)
	def test_strength_zero_is_exact_for_delta_and_log_gain(A):
		C=[{_A:np.full((18,24,3),-.12,np.float32)},{'log_gain':np.full((18,24),1.5,np.float32),'chroma_delta':np.full((18,24,3),-.04,np.float32)}]
		for(D,E)in enumerate(C):B=A.root/f"zero{D}";dt.compose_field(A.codes,E,B,strength=0);np.testing.assert_array_equal(np.array(Image.open(B/_G)),A.codes)
	def test_negative_difference_is_not_discarded(A):C={_A:np.full((18,24,3),-.02,np.float32)};D=dt.compose_field(A.codes,C,A.root/'negative');B=np.array(Image.open(A.root/'negative/final.png'));A.assertTrue(np.all(B<=A.codes));A.assertTrue(np.any(B<A.codes));A.assertEqual(D[_H],1)
	def test_native_grid_and_overlay_reconstruct_signed_result(A):B=np.full((90,4300,3),100,np.uint8);C={_A:np.zeros((9,430,3),np.float32)};C[_A][:,:200]=[.08,-.03,.02];G=dt.compose_field(B,C,A.root/'wide');D=np.array(Image.open(A.root/'wide/final.png'));E=np.array(Image.open(A.root/'wide/effect_overlay.png'));A.assertEqual(D.shape,B.shape);F=E[:,:,3:4].astype(np.float64)/255;H=np.rint(E[:,:,:3]*F+B*(1-F)).astype(np.uint8);A.assertLessEqual(int(np.abs(H.astype(int)-D).max()),1);A.assertLessEqual(G['overlay']['reconstruction_max_code_error'],1)
	def test_constant_fields_survive_smoothing_families(D):
		A=D.pair();A.delta[:]=[.03,-.05,.11]
		for B in[_B,'D02','D03','D04','D05','D06','D07','D08','D09','D11']:C=dt.filter_method(A,B)[_A];np.testing.assert_allclose(C,np.broadcast_to([.03,-.05,.11],C.shape),atol=1e-05,err_msg=B)
	def test_guidance_preserves_a_corresponding_depth_boundary(B):C=np.zeros((64,96),np.float32);C[:,48:]=1;A=np.zeros((64,96,3),np.float32);A[:,48:]=.2;D=dt.guided(A,C,10,1e-05);E=dt.gaussian(A,5);B.assertLess(abs(float(D[32,47,0])),abs(float(E[32,47,0])));B.assertGreater(float(D[32,48,0]),float(E[32,48,0]))
	def test_semantic_normalization_keeps_region_constants_separate(D):A=np.zeros((64,96),np.uint8);A[:,48:]=1;B=np.full((64,96,3),-.08,np.float32);B[:,48:]=.15;C=dt.normalized_semantic(B,A,8);np.testing.assert_allclose(C[:,:48],-.08,atol=2e-06);np.testing.assert_allclose(C[:,48:],.15,atol=2e-06)
	def test_d12_soft_coverage_is_only_one_experimental_branch(A):C=A.pair();C.delta[:]=.08;D=dt.filter_method(C,_B)[_A];B=dt.filter_method(C,'D12')[_A];np.testing.assert_allclose(D,.08);A.assertTrue(np.all(B<=D));A.assertGreater(float(B[36,55,0]),0);A.assertGreater(float(B[36,20,0]),float(B[36,85,0]))
	def test_registration_only_moves_reference_and_corrects_small_translation(C):F=np.random.default_rng(5);G=cv2.GaussianBlur(F.integers(0,256,(256,320),dtype=np.uint8),(0,0),1.5);A=np.repeat(G[:,:,None],3,axis=2);E=cv2.warpAffine(A,np.float32([[1,0,4],[0,1,-3]]),(320,256),borderMode=cv2.BORDER_REFLECT_101);H=A.copy();I,D=dt.align_reference(A,E,'ecc');np.testing.assert_array_equal(A,H);C.assertEqual(D['applied'],'ecc-euclidean');C.assertLessEqual(D['proposed_shift_pixels'],D['maximum_allowed_shift_pixels']);B=slice(12,-12),slice(12,-12);C.assertLess(np.mean(np.abs(I[B].astype(float)-A[B])),np.mean(np.abs(E[B].astype(float)-A[B]))*.2)
	def test_flow_is_bounded_and_identical_images_skip_it(B):A=common.srgb_to_linear(B.codes);D,C=dt.bounded_flow_reference(A,A);np.testing.assert_array_equal(D,A);B.assertFalse(C['source_warped']);E=np.roll(A,2,axis=1);F,C=dt.bounded_flow_reference(A,E,max_displacement=3);B.assertLessEqual(C.get('actual_max_displacement_working_px',0),3.001)
	def test_ratio_mismatch_and_missing_guides_are_explicit(A):
		B=A.root/'square.png';Image.new(_C,(64,64)).save(B)
		with A.assertRaisesRegex(ValueError,'aspect ratio'):dt.prepare_pair(A.source,B)
		with A.assertRaisesRegex(ValueError,_D):dt.run_lab(A.source,A.relit,A.root/'missing',methods=['D06'])
		A.assertFalse((A.root/'missing/manifest.json').exists())
	def test_exif_orientation_is_normalized_without_rewriting_source(A):B=A.root/'oriented.jpg';E=Image.new(_C,(80,60),(80,100,120));C=Image.Exif();C[274]=6;E.save(B,exif=C);D=A.root/'turned.png';Image.new(_C,(60,80),(90,110,130)).save(D);F=B.read_bytes();G=dt.prepare_pair(B,D,registration=_F);A.assertEqual(G.native.shape[:2],(80,60));A.assertEqual(B.read_bytes(),F)
	def test_cached_field_replays_and_binds_to_original(A):
		C={_A:np.full((18,24,3),[.03,-.03,.04],np.float32)};B=A.root/'field.npz';dt.save_working_field(C,B,common.file_hash(A.source),'reference-hash','D02');D=A.root/'direct';E=A.root/'reuse';dt.compose_field(A.codes,C,D);dt.apply_saved(A.source,B,E);np.testing.assert_array_equal(np.array(Image.open(D/_G)),np.array(Image.open(E/_G)));F=A.root/'other.png';Image.new(_C,(96,72),(100,100,100)).save(F)
		with A.assertRaisesRegex(ValueError,'different original'):dt.apply_saved(F,B,A.root/'wrong')
	def test_small_end_to_end_manifest_and_input_bytes(A):
		B='all';F=np.clip(A.codes.astype(int)+[15,-10,5],0,255).astype(np.uint8);Image.fromarray(F).save(A.relit);G=A.source.read_bytes();H=A.relit.read_bytes();C=dt.run_lab(A.source,A.relit,A.root/B,depth=A.depth,materials=A.materials,coverage=A.coverage,registration=_F,methods=list(dt.METHODS),save_working=True);A.assertEqual(C['count'],14);A.assertEqual(C['network_calls_by_engine'],0)
		for D in C['methods']:A.assertTrue((A.root/B/D['final']).is_file());A.assertTrue((A.root/B/D['field']).is_file());E=json.loads((A.root/B/D['report']).read_text(encoding='utf-8'));A.assertEqual(E['aesthetic_evaluation'],'user only; no ranking or beauty rejection');A.assertEqual(E['native_size'],[96,72]);A.assertTrue(E['source_unchanged'])
		A.assertEqual(A.source.read_bytes(),G);A.assertEqual(A.relit.read_bytes(),H)
	def test_bad_strength_nonfinite_data_and_input_overwrite_rejected(A):
		D='bad';E={_A:np.zeros((18,24,3),np.float32)}
		for F in[-1,4,float('nan')]:
			with A.assertRaises(ValueError):dt.compose_field(A.codes,E,A.root/D,strength=F)
		with A.assertRaises(ValueError):dt.compose_field(A.codes,{_A:np.full((18,24,3),np.nan)},A.root/D)
		C=A.root/'collision';C.mkdir();B=C/'original-sRGB.png';Image.fromarray(A.codes).save(B);G=B.read_bytes()
		with A.assertRaisesRegex(ValueError,_E):dt.run_lab(B,A.relit,C,methods=[_B])
		A.assertEqual(B.read_bytes(),G)
	def test_apply_protects_a_legal_source_named_preview_jpg(A):
		F='working.npz';E='preview.jpg';B=A.root/'preview-collision';B.mkdir();C=B/E;Image.fromarray(A.codes).save(C,quality=97);D=B/F;dt.save_working_field({_A:np.zeros((18,24,3),np.float32)},D,common.file_hash(C),'reference',_B);G=C.read_bytes();H=D.read_bytes()
		with A.assertRaisesRegex(ValueError,_E):dt.apply_saved(C,D,B)
		A.assertEqual(C.read_bytes(),G);A.assertEqual(D.read_bytes(),H);A.assertEqual({A.name for A in B.iterdir()},{E,F})
	def test_apply_protects_cache_named_report_json(A):
		D='report.json';B=A.root/'cache-report-collision';B.mkdir();C=B/D
		with C.open('wb')as E:np.savez_compressed(E,delta_linear=np.zeros((18,24,3),np.float32),source_sha256=np.asarray(common.file_hash(A.source)))
		F=C.read_bytes()
		with A.assertRaisesRegex(ValueError,_E):dt.apply_saved(A.source,C,B)
		A.assertEqual(C.read_bytes(),F);A.assertEqual({A.name for A in B.iterdir()},{D})
	def test_run_protects_reference_maps_and_delta_preview_inputs(A):
		J='source';I='coverage';H='materials';D='relit';K=[(D,'_working/relit-unaligned-sRGB.png'),(_D,'_working/depth-working.png'),(H,'_working/structure-confidence.png'),(I,'_working/soft-coverage.png'),(J,'D01/delta-signed.png'),(D,'D01/delta-positive.png'),(_D,'D01/delta-negative.png')]
		for(L,(E,F))in enumerate(K):
			C=A.root/f"aux-collision-{L}";B=C/F;B.parent.mkdir(parents=True);Image.fromarray(A.codes).save(B,format='PNG');G={J:A.source,D:A.relit,_D:A.depth,H:A.materials,I:A.coverage};G[E]=B;M=B.read_bytes()
			with A.subTest(role=E,path=F):
				with A.assertRaisesRegex(ValueError,_E):dt.run_lab(**G,out=C,methods=[_B],save_working=True)
				A.assertEqual(B.read_bytes(),M);A.assertEqual([A for A in C.rglob('*')if A.is_file()],[B])
if __name__=='__main__':unittest.main(verbosity=2)
