_I='methods'
_H='delta_linear.npz'
_G='final'
_F='bit_depth'
_E='delta_linear'
_D='result'
_C='reference.png'
_B='source.png'
_A='F06'
from pathlib import Path
import argparse,contextlib,hashlib,json,subprocess,sys,io,tempfile,unittest,cv2,numpy as np,tifffile
from PIL import Image
import native_fusion as native,_native_fusion_core as core
from _native_image_io import save_rgb_png
class NativeFusionTests(unittest.TestCase):
	def test_constant_illumination_is_preserved(F):
		B,C=np.mgrid[0:48,0:64];D=np.stack((.2+.08*np.sin(C*.3),.3+.08*np.cos(B*.3),.25+.08*np.sin((C+B)*.3)),axis=2).astype(np.float32)
		for A in(.0,.5):
			G=np.full((768,3),A,np.float32);H,K=core.make_models(D,(D+.001)*np.float32(2**A)-.001,G);E=np.tile(np.arange(9),(100,1))
			for I in native.METHODS:J=core.evaluate_gain(I,H,E,E);F.assertLess(float(np.max(np.abs(J-A))),2e-05)
	def test_exact_area_footprint_reduction(C):A=np.array([[[0,0,0],[255,255,255]],[[255,255,255],[0,0,0]]],np.uint8);B=native.area_reduce_codes(A,(1,1));np.testing.assert_allclose(B,[[[.5,.5,.5]]],atol=1e-07)
	def test_native_identity_orientation_delta_and_cache(J):
		R='final.png'
		with tempfile.TemporaryDirectory()as S:
			A=Path(S);D,E=np.mgrid[0:64,0:80];K=np.stack(((E*3+D)%220+10,(D*3+E)%220+10,(E+D*2)%220+10),axis=2).astype(np.uint8);L=Image.Exif();L[274]=6;B=A/_B;Image.fromarray(K).save(B,exif=L,icc_profile=core.SRGB_ICC);F,T=core.load_source(B);M=A/_C;Image.fromarray(F).save(M,icc_profile=core.SRGB_ICC);N=argparse.Namespace(source=str(B),reference=str(M),out=str(A/_D),methods=[_A,'F04'],strength=1.,max_aspect_error=.01)
			with contextlib.redirect_stdout(io.StringIO()):native.run(N)
			for G in native.METHODS:
				H=A/_D/G
				with Image.open(H/R)as I:np.testing.assert_array_equal(np.array(I),F)
				with np.load(H/_H)as O:np.testing.assert_array_equal(O[_E],np.zeros_like(O[_E]))
				for P in(1.,.0):
					C=argparse.Namespace(source=str(B),model=str(H/'model.npz'),out=str(A/(G+str(P))),strength=P)
					with contextlib.redirect_stdout(io.StringIO()):native.apply(C)
					with Image.open(Path(C.out)/G/R)as I:np.testing.assert_array_equal(np.array(I),F)
			Q=A/'other.png';Image.fromarray(K).save(Q);C=argparse.Namespace(source=str(Q),model=str(A/'result/F06/model.npz'),out=str(A/'bad'),strength=1.)
			with J.assertRaisesRegex(ValueError,'another source'):native.apply(C)
			with J.assertRaisesRegex(ValueError,'already exists'):native.run(N)
	def test_native_16bit_tiff_to_png_preserves_values_and_replays(A):
		Q='model';L=False
		with tempfile.TemporaryDirectory()as R:
			C=Path(R);I,J=np.mgrid[0:32,0:48];G=np.stack((1000+31*J+501*I,2000+529*J+37*I,2500+89*J+271*I),axis=-1);G=G.astype(np.uint16);D=C/'source.tiff';tifffile.imwrite(D,G,photometric='rgb',extratags=[(274,'H',1,6,L),(34675,'B',len(core.SRGB_ICC),core.SRGB_ICC,L)]);E=np.rot90(G,k=3);S,T=core.load_source(D);np.testing.assert_array_equal(S,E);A.assertEqual(T[_F],16);M=C/'reference.jpg';U=core.linear_to_srgb(core.srgb_to_linear(E)*1.5);Image.fromarray(U).resize((16,24)).save(M,quality=95);V=str(Path(native.__file__).resolve());W=subprocess.run([sys.executable,V,'run','--source',str(D),'--reference',str(M),'--out',str(C/'native')],check=True,capture_output=True);B=json.loads(W.stdout.splitlines()[-1]);A.assertEqual(B['format'],'PNG');A.assertEqual(B['size'],[32,48]);A.assertEqual(B[_F],16);H=Path(B[_G]);A.assertEqual(B['sha256'],hashlib.sha256(H.read_bytes()).hexdigest());F=cv2.imdecode(np.frombuffer(H.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)[...,::-1];A.assertEqual(F.dtype,np.dtype('uint16'));A.assertFalse(np.array_equal(F,E));A.assertGreater(np.unique(F[...,0]).size,256)
			with Image.open(H)as X:A.assertTrue(X.info['icc_profile'])
			with np.load(H.parent/_H)as Y:Z=core.linear_to_srgb(core.srgb_to_linear(E)+Y[_E],np.uint16);np.testing.assert_array_equal(Z,F)
			for(N,a)in((.0,E),(1.,F)):
				K=argparse.Namespace(source=str(D),model=B[Q],out=str(C/f"replay{N}"),strength=N)
				with contextlib.redirect_stdout(io.StringIO()):b=native.apply(K)
				c,e=core.load_source(b[_I][0][_G]);np.testing.assert_array_equal(c,a)
			with np.load(B[Q],allow_pickle=L)as O:d={A:O[A]for A in O.files if A!='source_bit_depth'}
			P=C/'legacy.npz';np.savez(P,**d);K=argparse.Namespace(source=str(D),model=str(P),out=str(C/'legacy-replay'),strength=1.)
			with A.assertRaisesRegex(ValueError,'different source bit depth'):native.apply(K)
	def test_native_16bit_png_zero_strength_preserves_low_bits(A):
		with tempfile.TemporaryDirectory()as H:
			B=Path(H);C=np.arange(1536,dtype=np.uint16).reshape(32,48)*31;D=np.stack((C,C+3,C+7),axis=-1);F=B/_B;I,J=cv2.imencode('.png',D[...,::-1]);A.assertTrue(I);F.write_bytes(J.tobytes());G=B/_C;save_rgb_png(G,D//2,core.SRGB_ICC);K=argparse.Namespace(source=str(F),reference=str(G),out=str(B/_D),methods=[_A],strength=.0,max_aspect_error=.01)
			with contextlib.redirect_stdout(io.StringIO()):E=native.run(K)[_I][0]
			L=cv2.imdecode(np.frombuffer(Path(E[_G]).read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)[...,::-1];np.testing.assert_array_equal(L,D);A.assertEqual(E[_F],16);A.assertEqual(E['size'],[48,32])
	def test_protected_input_and_bad_aspect_are_rejected(C):
		E='RGB'
		with tempfile.TemporaryDirectory()as F:
			B=Path(F);A=B/_B;D=B/_C;Image.new(E,(64,48),(100,110,120)).save(A);Image.new(E,(48,64),(100,110,120)).save(D);G=A.read_bytes()
			with C.assertRaisesRegex(ValueError,'protected input'):native.preflight([A],B,[_A])
			H=argparse.Namespace(source=str(A),reference=str(D),out=str(B/'bad-aspect'),methods=[_A],strength=1.,max_aspect_error=.01)
			with C.assertRaisesRegex(ValueError,'aspect mismatch'):native.run(H)
			C.assertEqual(A.read_bytes(),G)
if __name__=='__main__':unittest.main()
