_V='specular.png'
_U='absolute'
_T='second.png'
_S='first.png'
_R='effect_overlay.png'
_Q='source'
_P='add_only_preserves_each_original_channel'
_O='mask_zero_pixels_exact'
_N='mask.png'
_M='overlay'
_L='zero_EV_pixels_exact'
_K='additive.png'
_J='reused'
_I='nan'
_H='aspect ratio'
_G='additive_linear'
_F='field'
_E='RGB'
_D=True
_C='relight_arrays.npz'
_B=None
_A='final.png'
import tempfile,unittest,subprocess,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageCms,ImageOps
import relight_layers as relight
class CompositorTests(unittest.TestCase):
	def setUp(A):A.temporary=tempfile.TemporaryDirectory();A.root=Path(A.temporary.name);B=np.random.default_rng(17);A.original=B.integers(0,256,size=(96,128,3),dtype=np.uint8);A.source=A.root/'source.png';Image.fromarray(A.original).save(A.source)
	def tearDown(A):A.temporary.cleanup()
	def field(C,value=192,size=(32,24),name='field.png'):A=value;B=C.root/name;Image.new(_E,size,(A,A,A)).save(B);return B
	def render(A,field=_B,**C):B=A.root/'render';D=relight.composite(A.source,field or A.field(),B,**C);E=np.array(Image.open(B/_A));return E,D,B
	def test_neutral_field_is_exact_and_transparent(A):
		D,B,E=A.render(A.field(128),save_arrays=_D);np.testing.assert_array_equal(D,A.original);A.assertTrue(B[_L]);A.assertEqual(B[_M]['alpha_max'],0)
		with np.load(E/_C)as C:A.assertTrue(np.all(C['ev']==0));A.assertTrue(np.all(C['delta_linear']==0))
	def test_zero_strength_is_exact_even_for_non_neutral_field(A):B,C,D=A.render(strength=0);np.testing.assert_array_equal(B,A.original);A.assertEqual(C['applied_ev_max'],0)
	def test_mask_zero_pixels_are_exact(A):B=np.full((96,128),255,dtype=np.uint8);B[:,:64]=0;C=A.root/_N;Image.fromarray(B).save(C);D,E,F=A.render(mask_path=C);np.testing.assert_array_equal(D[:,:64],A.original[:,:64]);A.assertTrue(np.any(D[:,64:]>A.original[:,64:]));A.assertTrue(E[_O])
	def test_default_add_only_never_reduces_ambient_channels(A):D=np.full((24,32,3),[230,80,145],dtype=np.uint8);B=A.root/'colored.png';Image.fromarray(D).save(B);C,E,F=A.render(B);A.assertTrue(np.all(C>=A.original));np.testing.assert_array_equal(C[:,:,1],A.original[:,:,1]);A.assertTrue(E[_P])
	def test_signed_mode_can_reduce_and_add_channels(A):D=np.full((24,32,3),[192,64,128],dtype=np.uint8);C=A.root/'signed.png';Image.fromarray(D).save(C);B,E,F=A.render(C,mode='signed');A.assertTrue(np.any(B[:,:,0]>A.original[:,:,0]));A.assertTrue(np.any(B[:,:,1]<A.original[:,:,1]));np.testing.assert_array_equal(B[:,:,2],A.original[:,:,2]);A.assertIsNone(E[_P])
	def test_ratio_mismatch_is_rejected(A):
		with A.assertRaisesRegex(ValueError,_H):A.render(A.field(size=(30,30)))
		B=A.root/_N;Image.new('L',(24,24),255).save(B)
		with A.assertRaisesRegex(ValueError,_H):A.render(mask_path=B)
	def test_exif_orientation_and_prepare_agree(A):B=A.root/'oriented.jpg';G=Image.fromarray(A.original);C=Image.Exif();C[274]=6;C[34853]={};G.save(B,exif=C);A.source=B;H=A.field(128,size=(24,32));I,D,J=A.render(H);E=np.array(ImageOps.exif_transpose(Image.open(B)).convert(_E));np.testing.assert_array_equal(I,E);A.assertEqual(D[_Q]['stored_size'],[128,96]);A.assertEqual(D['native_size'],[96,128]);A.assertNotIn(34853,Image.open(J/_A).getexif());F=A.root/'prepared';relight.prepare(B,F,256);np.testing.assert_array_equal(np.array(Image.open(F/'prepared.png')),E)
	def test_icc_decode_and_identity_use_the_same_srgb_base(A):
		D=Image.fromarray(A.original);B=A.root/'profiled.png';C=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'));D.save(B,icc_profile=C.tobytes());A.source=B;E,F,G=A.render(A.field(128));H=np.array(ImageCms.profileToProfile(Image.open(B),C,relight.SRGB_PROFILE,outputMode=_E));np.testing.assert_array_equal(E,H);A.assertTrue(F[_Q]['embedded_icc'])
		with Image.open(G/_A)as I:A.assertIn('icc_profile',I.info)
	def test_overlay_reconstructs_final_at_full_native_size(A):C,B,F=A.render();D=np.array(Image.open(F/_R));E=D[:,:,3:4].astype(float)/255;G=np.rint(D[:,:,:3]*E+A.original*(1-E)).astype(np.uint8);A.assertLessEqual(np.abs(G.astype(int)-C.astype(int)).max(),1);A.assertLessEqual(B[_M]['reconstruction_max_code_error'],1);A.assertEqual(C.shape,A.original.shape);A.assertEqual(B[_F]['size'],[32,24]);A.assertTrue(B['source_unchanged'])
	def test_rolloff_neutrality_positive_monotonicity_and_no_hard_white_clip(B):A=np.array([[[.95,.7,.3],[.9,.9,.9],[1.,.5,.4]]],dtype=np.float32);np.testing.assert_array_equal(relight.soft_rolloff(A,A),A);C=relight.soft_rolloff(A,A*4);B.assertTrue(np.all(C>=A));B.assertTrue(np.all(C<=1));B.assertLess(C[0,0,0],1);B.assertLess(C[0,1,0],1)
	def test_invalid_number_and_source_overwrite_are_rejected(A):
		with A.assertRaises(ValueError):A.render(strength=float(_I))
		with A.assertRaises(ValueError):relight.composite(A.source,A.field(name=_A),A.root)
	def test_transparent_data_and_source_are_rejected_including_palette_transparency(A):
		D='opaque';B=A.root/'transparent.png';Image.new('RGBA',(32,24),(128,128,128,0)).save(B)
		with A.assertRaisesRegex(ValueError,D):A.render(B)
		C=Image.new('P',(128,96),0);C.info['transparency']=0;C.save(B)
		with A.assertRaisesRegex(ValueError,D):relight.prepare(B,A.root/'reference')
	def test_multiple_lamps_add_linear_contributions_instead_of_ev(A):A.original.fill(55);Image.fromarray(A.original).save(A.source);F=A.field(160,name=_S);G=A.field(192,name=_T);B=[.4,1.3];C,D,K=A.render([F,G],field_strengths=B,smooth=0,edge_radius=0);E=relight.srgb_to_linear(A.original);H=1+B[0]*(2**(32/127*2)-1)+B[1]*(2**(64/127*2)-1);I=relight.linear_to_srgb(E*H);np.testing.assert_array_equal(C,I);A.assertEqual(len(D['fields']),2);A.assertEqual(D['parameters']['field_strengths'],B);J=relight.linear_to_srgb(E*2**(B[0]*32/127*2+B[1]*64/127*2));A.assertFalse(np.array_equal(C,J))
	def test_zero_power_second_lamp_preserves_first_lamp_result(A):C=A.field(192,name=_S);D=A.field(240,name=_T);E,B,B=A.render(C);F,B,B=A.render([C,D],field_strengths=[1,0]);np.testing.assert_array_equal(F,E)
	def test_saved_npz_reuses_native_field_without_filtering_or_regeneration(A):B=np.full((24,32,3),128,dtype=np.uint8);B[3:22,2:19]=[210,150,131];C=A.root/'pattern.png';Image.fromarray(B).save(C);F,H,G=A.render(C,save_arrays=_D);D=A.root/_J;E=relight.composite(A.source,G/_C,D,smooth=12,edge_radius=30);np.testing.assert_array_equal(np.array(Image.open(D/_A)),F);A.assertEqual(E[_F]['processing'],'no repeated smoothing or guided filtering');A.assertTrue(E[_F]['source_hash_verified'])
	def test_saved_npz_can_adjust_light_power_and_reject_wrong_source(A):
		E,H,G=A.render(save_arrays=_D);B=A.root/'weighted';C=G/_C;relight.composite(A.source,C,B,field_strengths=[0]);np.testing.assert_array_equal(np.array(Image.open(B/_A)),A.original);relight.composite(A.source,C,B,field_strengths=[.5]);D=np.array(Image.open(B/_A));A.assertTrue(np.all(D>=A.original));A.assertTrue(np.all(D<=E));A.assertTrue(np.any(D<E));F=A.root/'different.png';Image.new(_E,(128,96),(20,30,40)).save(F)
		with A.assertRaisesRegex(ValueError,'different original'):relight.composite(F,C,A.root/'wrong')
	def test_wrong_lamp_weight_count_is_rejected(A):
		with A.assertRaisesRegex(ValueError,'one field-strength'):A.render([A.field(),A.field()],field_strengths=[.5])
	def test_absolute_addition_lights_black_pixels_without_a_diffuse_field(A):A.original.fill(0);Image.fromarray(A.original).save(A.source);C=np.zeros((24,32,3),dtype=np.uint8);C[9:15,13:19]=255;D=A.root/'highlights.png';Image.fromarray(C).save(D);E=A.root/_U;B=relight.composite(A.source,_B,E,additive_paths=[D],additive_scale=.2,additive_smooth=0);F=np.array(Image.open(E/_A));A.assertGreater(F[48,64,0],100);np.testing.assert_array_equal(F[:28],A.original[:28]);A.assertEqual(B['additive_fields'][0]['size'],[32,24]);A.assertIsNone(B[_F]);A.assertTrue(B[_L])
	def test_additive_coverage_zero_and_zero_strength_are_exact(A):C=A.field(255,name=_K);D=np.full((96,128),255,dtype=np.uint8);D[:,:64]=0;E=A.root/'coverage.png';Image.fromarray(D).save(E);B=A.root/_U;G=relight.composite(A.source,A.field(),B,mask_path=E,additive_paths=[C]);F=np.array(Image.open(B/_A));np.testing.assert_array_equal(F[:,:64],A.original[:,:64]);A.assertTrue(G[_O]);A.assertTrue(np.all(F>=A.original));relight.composite(A.source,A.field(),B,additive_paths=[C],strength=0);np.testing.assert_array_equal(np.array(Image.open(B/_A)),A.original)
	def test_diffuse_and_absolute_addition_are_summed_before_one_rolloff(A):A.original[:]=[185,155,100];Image.fromarray(A.original).save(A.source);H=A.field(192);C=A.root/_V;Image.new(_E,(32,24),(255,210,128)).save(C);D=A.root/'mixed';I=relight.composite(A.source,H,D,smooth=0,edge_radius=0,additive_paths=[C],additive_strengths=[.8],additive_scale=.45,additive_smooth=0);B=relight.srgb_to_linear(A.original);E=np.float32(2**(64/127*2));F=np.asarray([255,210,128],dtype=np.float32)/255*np.float32(.8*.45);G=relight.linear_to_srgb(relight.soft_rolloff(B,B*E+F));np.testing.assert_array_equal(np.array(Image.open(D/_A)),G);A.assertAlmostEqual(I['additive_linear_max'],.36,places=5);J=relight.linear_to_srgb(relight.soft_rolloff(B,relight.soft_rolloff(B,B*E)+F));A.assertFalse(np.array_equal(J,G))
	def test_saved_absolute_light_reuses_exactly_including_black_channels(A):
		A.original[:,:64]=0;A.original[:,64:,1]=0;Image.fromarray(A.original).save(A.source);D=np.zeros((24,32,3),dtype=np.uint8);D[4:20,5:28]=[240,190,90];E=A.root/_V;Image.fromarray(D).save(E);B=A.root/'first';relight.composite(A.source,A.field(),B,additive_paths=[E],additive_scale=.3,save_arrays=_D);F=np.array(Image.open(B/_A))
		with np.load(B/_C)as G:A.assertIn(_G,G);A.assertTrue(np.any(G[_G][:,:64]>0))
		C=A.root/_J;J=relight.composite(A.source,B/_C,C,smooth=40,edge_radius=40,additive_scale=0);np.testing.assert_array_equal(np.array(Image.open(C/_A)),F);A.assertTrue(J[_F]['includes_saved_additive_linear']);H=np.array(Image.open(C/_R));I=H[:,:,3:4].astype(float)/255;K=np.rint(H[:,:,:3]*I+A.original*(1-I)).astype(np.uint8);A.assertLessEqual(np.abs(K.astype(int)-F.astype(int)).max(),1)
	def test_additive_and_saved_lights_have_independent_linear_power_controls(A):A.original.fill(45);Image.fromarray(A.original).save(A.source);D=A.field(255,name='white.png');E=A.root/'red.png';Image.new(_E,(32,24),(255,0,0)).save(E);B=A.root/'both';relight.composite(A.source,_B,B,additive_paths=[D,E],additive_strengths=[.7,0],save_arrays=_D);F=A.root/'single';relight.composite(A.source,_B,F,additive_paths=[D],additive_strengths=[.7]);np.testing.assert_array_equal(np.array(Image.open(B/_A)),np.array(Image.open(F/_A)));C=A.root/'half';relight.composite(A.source,B/_C,C,field_strengths=[.5]);G=A.root/'directhalf';relight.composite(A.source,_B,G,additive_paths=[D],additive_strengths=[.35]);np.testing.assert_array_equal(np.array(Image.open(C/_A)),np.array(Image.open(G/_A)));relight.composite(A.source,B/_C,C,field_strengths=[0]);np.testing.assert_array_equal(np.array(Image.open(C/_A)),A.original)
	def test_additive_bad_inputs_and_overwrite_are_rejected(A):
		C='additive_scale';D=A.field(255,name=_K);B=A.root/'bad'
		for E in({C:-.1},{C:float(_I)},{'additive_smooth':-1},{'additive_strengths':[1,2]}):
			with A.assertRaises(ValueError):relight.composite(A.source,_B,B,additive_paths=[D],**E)
		with A.assertRaisesRegex(ValueError,_H):relight.composite(A.source,_B,B,additive_paths=[A.field(255,(32,32),'square.png')])
		with A.assertRaisesRegex(ValueError,'overwrite'):relight.composite(A.source,_B,A.root,additive_paths=[A.field(255,name=_A)])
		with A.assertRaisesRegex(ValueError,'At least one'):relight.composite(A.source,_B,B)
		A.assertFalse(B.exists())
	def test_malformed_saved_absolute_array_is_rejected(A):
		B=A.root/'bad.npz'
		for C in(np.zeros((4,5,3)),np.full((96,128,3),-.2),np.full((96,128,3),np.nan)):
			np.savez(B,ev=np.zeros((96,128,3)),additive_linear=C)
			with A.assertRaises(ValueError):relight.composite(A.source,B,A.root/'bad')
	def test_cli_accepts_additive_only_without_an_ev_field(A):D=A.field(255,name=_K);B=A.root/'cli';C=subprocess.run([sys.executable,str(Path(relight.__file__)),'composite','--source',str(A.source),'--additive-field',str(D),'--additive-strength','0.5','--additive-scale','0.3','--additive-smooth','0','--out',str(B)],capture_output=_D,text=_D);A.assertEqual(C.returncode,0,C.stderr);A.assertTrue((B/_A).exists())
	def test_texture_modulation_keeps_detail_and_reuses_without_double_processing(A):
		C=np.full((96,128,3),50,dtype=np.uint8);C[:,60:64]=120;Image.fromarray(C).save(A.source);D=A.field(255,name='texture-additive.png');B=A.root/'textured';relight.composite(A.source,_B,B,additive_paths=[D],additive_scale=.1,additive_texture=1,save_arrays=_D)
		with np.load(B/_C)as E:A.assertGreater(float(E[_G][48,62,0]),float(E[_G][48,30,0]))
		F=A.root/_J;relight.composite(A.source,B/_C,F,additive_texture=1);np.testing.assert_array_equal(np.array(Image.open(B/_A)),np.array(Image.open(F/_A)))
		for G in[-.1,1.1,float(_I)]:
			with A.assertRaises(ValueError):relight.composite(A.source,_B,A.root/'bad-texture',additive_paths=[D],additive_texture=G)
	def test_neutral_specular_shoulder_is_local_and_preserves_colored_rims(C):A=np.array([[[.8,.4,.3],[.8,.4,.3],[.8,.4,.3]]],dtype=np.float32);D=np.array([[[1.4,1.2,1.1],[1.4,1.2,1.1],[.8,.4,.3]]],dtype=np.float32);E=np.array([[[.7,.7,.7],[.7,.4,.1],[0,0,0]]],dtype=np.float32);B=relight.neutral_specular_shoulder(A,D,E);np.testing.assert_array_equal(B[0,1:],A[0,1:]);C.assertTrue(np.all(B>=A));C.assertLess(np.ptp(B[0,0]),np.ptp(A[0,0]))
	def test_many_legal_additive_sources_save_and_replay(A):D=A.field(255,name='many-additive.png');B=A.root/'many';relight.composite(A.source,_B,B,additive_paths=[D]*9,additive_strengths=[4]*9,additive_scale=4,strength=2,save_arrays=_D);C=A.root/'many-reused';relight.composite(A.source,B/_C,C);np.testing.assert_array_equal(np.array(Image.open(B/_A)),np.array(Image.open(C/_A)))
if __name__=='__main__':unittest.main(verbosity=2)
