_X='inputs_unchanged'
_W='reference_sha256'
_V='source_sha256'
_U='policy'
_T='strength'
_S='reference'
_R='native_size'
_Q='confidence'
_P='format'
_O='final.png'
_N='original-sRGB.png'
_M='pair.npz'
_L='features'
_K='source'
_J='working_size'
_I='method'
_H='manifest.json'
_G='F06'
_F='methods'
_E='version'
_D='bit_depth'
_C=False
_B='sha256'
_A=True
from pathlib import Path
import argparse,json,math,struct,time,numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import _native_fusion_core as core
from _native_image_io import save_rgb_png
VERSION='4.0-native-F04-F06'
DEFAULT_METHOD=_G
METHODS=DEFAULT_METHOD,'F04'
def area_reduce_codes(codes,size):
	I=codes;D,E=I.shape[:2];F,A=map(int,size)
	if not(0<F<=E and 0<A<=D):raise ValueError('Area integration only reduces images')
	K=core.area_weights(D,A);L=core.area_weights(E,F);J=np.empty((A,F,3),np.float32)
	for B in range(0,A,8):C=min(A,B+8);G=math.floor(B*D/A);H=min(D,math.ceil(C*D/A));M=core.srgb_to_linear(I[G:H]);N=K[B:C,G:H].dot(M.reshape(H-G,E*3)).reshape(C-B,E,3);J[B:C]=L.dot(N.transpose(1,0,2).reshape(E,(C-B)*3)).reshape(F,C-B,3).transpose(1,0,2)
	return J
def preflight(inputs,out,methods):
	A=out;A=Path(A).resolve()
	for B in inputs:
		B=Path(B).resolve()
		if B==A or A in B.parents:raise ValueError('Output contains a protected input')
	for C in[A/_H,A/_M,A/_N,*(A/B/_O for B in methods)]:
		if C.exists():raise ValueError('Output already exists; choose a new directory: '+str(C))
	A.mkdir(parents=_A,exist_ok=_A);return A
def query(codes,working_size,y,stop,ct,st):B=stop;A=codes;E,C=A.shape[:2];F,G=working_size;H=np.tile((np.arange(C,dtype=np.float32)+.5)*F/C-.5,B-y);I=np.repeat((np.arange(y,B,dtype=np.float32)+.5)*G/E-.5,C);J=np.iinfo(A.dtype).max*.075;D=np.column_stack((H/4.,I/4.,A[y:B].reshape(-1,3).astype(np.float32)/J));K,L=ct.query(D,k=9,workers=2);K,M=st.query(D[:,:2],k=9,workers=2);return L,M
def render(codes,features,working_size,fields,methods,strength=1.):
	H=features;D=methods;B=codes;K=cKDTree(H,balanced_tree=_A,compact_nodes=_A);L=cKDTree(H[:,:2],balanced_tree=_A,compact_nodes=_A);E,M=B.shape[:2];I={A:np.empty_like(B)for A in D};J={A:0 for A in D}
	for A in range(0,E,8):
		C=min(E,A+8);N,O=query(B,working_size,A,C,K,L);P=core.srgb_to_linear(B[A:C]).reshape(-1,3)
		for F in D:
			Q=np.clip(core.evaluate_gain(F,fields,N,O)*strength,-3,3);G=P*np.exp2(Q)
			if not np.isfinite(G).all():raise ValueError('Non-finite composition')
			J[F]+=int(np.count_nonzero(G>1));I[F][A:C]=core.linear_to_srgb(G,B.dtype).reshape(C-A,M,3)
		if A%512==0:print('native rows '+str(C)+'/'+str(E),flush=_A)
	return I,J
def describe_final(path,width,height,bit_depth):
	E=bit_depth;D=height;C=width;A=path
	with A.open('rb')as F:B=F.read(26)
	if len(B)!=26 or B[:16]!=b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':raise ValueError('Final artifact is not a PNG')
	G,H,I,J=struct.unpack('>IIBB',B[16:])
	if(G,H,I,J)!=(C,D,E,2):raise ValueError('Final PNG does not match the requested RGB dimensions and bit depth')
	return{'final':str(A),_P:'PNG','size':[C,D],_D:E,_B:core.file_hash(A)}
def export(out,codes,final,clips,source_info,reference_info,working_size,features,fields,strength):
	N='model.npz';I=working_size;H=reference_info;D=source_info;C=codes;J=[];E,F=C.shape[:2];save_rgb_png(out/_N,C,core.SRGB_ICC)
	for(B,G)in final.items():A=out/B;A.mkdir(exist_ok=_A);K=A/_O;save_rgb_png(K,G,core.SRGB_ICC);L=describe_final(K,F,E,np.iinfo(G.dtype).bits);O=core.export_result(A,G,C,core);M={A:fields[A]for A in('R08','F02',_G,_Q)};M.update(features=features,working_size=np.array(I,np.int32),method=np.array(B),source_sha256=np.array(D[_B]),reference_sha256=np.array(H[_B]),source_bit_depth=np.array(D[_D]),version=np.array(VERSION),policy_json=np.array(json.dumps(core.POLICY,sort_keys=_A)));core.save_npz(A/N,M);P={_E:VERSION,_I:B,_R:[F,E],_J:list(I),_K:D,_S:H,_T:strength,_U:core.POLICY,'output':L,'clip_above_one_component_fraction':clips[B]/(E*F*3),'delta':O,'source_warped':_C,'reference_warped':_C,'ordinary_spatial_interpolation':_C,'RGB_blur_or_post_sharpening':_C,'actual_numeric_guide_maps_used':[],'algorithm_module_sha256':core.file_hash(Path(core.__file__))};core.write_json(A/'report.json',P);J.append(dict(L,method=B,delta=str(A/'delta_linear.npz'),model=str(A/N)))
	return J
def run(args):
	A=args;V=time.perf_counter();O=list(dict.fromkeys(A.methods));H=preflight((A.source,A.reference),A.out,O);I,J=core.load_source(A.source);P,K=core.load_source(A.reference);E,F=I.shape[:2];B,C=P.shape[:2];M=abs(F/E/(C/B)-1)
	if M>A.max_aspect_error:raise ValueError('Full-FOV aspect mismatch exceeds explicit tolerance: '+str(M))
	if C>F or B>E:Q=min(F/C,E/B,1.);C=min(F,max(1,round(C*Q)));B=min(E,max(1,round(B*Q)))
	if min(B,C)<8:raise ValueError('Working observations are too small for the fixed model')
	G=area_reduce_codes(P,(C,B));D=area_reduce_codes(I,(C,B));core.save_npz(H/_M,{'source_low_linear':D,'reference_linear':G,'raw_signed_delta_linear':G-D,_V:np.array(J[_B]),_W:np.array(K[_B])});Image.fromarray(np.clip(np.rint(128+127*(G-D)),0,255).astype(np.uint8)).save(H/'raw-delta-preview.png');L=core.make_anchors(D,G,core);print('fit common R08 observations',flush=_A);R,S=core.model_neighbors(L);W,a=core.fit_nuisance(L,R,S,D);del R,S;T,N=core.make_models(D,G,W);N={B:A for(B,A)in N.items()if not isinstance(A,np.ndarray)};X,Y=render(I,L[_L],(C,B),T,O,A.strength);Z=export(H,I,X,Y,J,K,(C,B),L[_L],T,A.strength)
	if core.file_hash(A.source)!=J[_B]or core.file_hash(A.reference)!=K[_B]:raise ValueError('An input changed during processing')
	U={_E:VERSION,_F:Z,_K:J,_S:K,_R:[F,E],_J:[C,B],'relative_aspect_error':M,'mapping':'full-FOV pixel-area observations; no pixelwise content registration','raw_delta_definition':'reference_linear-source_low_linear; signed float32','raw_preview_definition':'round(128+127*raw_delta); neutral128; not alpha','case_facts':N,_X:_A,_U:core.POLICY,'seconds':time.perf_counter()-V};core.write_json(H/_H,U);return U
def apply(args):
	L='source_bit_depth';A=args
	with np.load(A.model,allow_pickle=_C)as B:
		D=str(B[_I]);E=B[_L];F=B[_J].tolist();G=str(B[_V]);M=str(B[_W]);N=int(B[L])if L in B else 8
		if str(B[_E])!=VERSION or json.loads(str(B['policy_json']))!=core.POLICY:raise ValueError('Cached model uses a different frozen policy')
		H={A:B[A]for A in('R08','F02',_G,_Q)}
	if D not in METHODS:raise ValueError('Unknown approved method')
	I,C=core.load_source(A.source)
	if C[_B]!=G:raise ValueError('Model belongs to another source file')
	if C[_D]!=N:raise ValueError('Cached model uses a different source bit depth; run fusion again from the original')
	J=preflight((A.source,A.model),A.out,[D]);O={'path':'cached full-relit reference',_B:M};P,Q=render(I,E,F,H,[D],A.strength);R=export(J,I,P,Q,C,O,F,E,H,A.strength);K={_E:VERSION,_F:R,_K:C,'from_model':str(Path(A.model).resolve()),_T:A.strength,_X:core.file_hash(A.source)==G};core.write_json(J/_H,K);return K
def cli():
	K='--strength';J='--out';I='--source';E='run';F=argparse.ArgumentParser(description=__doc__);G=F.add_subparsers(dest='command',required=_A);B=G.add_parser(E);B.add_argument(I,required=_A);B.add_argument('--reference',required=_A);B.add_argument(J,required=_A);B.add_argument('--methods',nargs='+',choices=METHODS,default=[DEFAULT_METHOD],help=argparse.SUPPRESS);B.add_argument('--max-aspect-error',type=float,default=.01);B.add_argument(K,type=float,default=1.);C=G.add_parser('apply');C.add_argument(I,required=_A);C.add_argument('--model',required=_A);C.add_argument(J,required=_A);C.add_argument(K,type=float,default=1.);A=F.parse_args()
	if not math.isfinite(A.strength)or not 0<=A.strength<=3:raise ValueError('Strength must be finite in [0,3]')
	if A.command==E and(not math.isfinite(A.max_aspect_error)or not 0<=A.max_aspect_error<=.01):raise ValueError('Aspect tolerance must be in [0,.01]')
	L=run(A)if A.command==E else apply(A);D=L[_F];H={'out':str(Path(A.out).resolve()),_F:[A[_I]for A in D]}
	if len(D)==1:H.update((A,D[0][A])for A in('final','model',_P,'size',_D,_B))
	print(json.dumps(H))
if __name__=='__main__':cli()
