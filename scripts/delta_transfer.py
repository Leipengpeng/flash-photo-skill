from __future__ import annotations
_AH='strength must be finite in 0..3'
_AG='network_calls_by_engine'
_AF='native_size'
_AE='relit_reference'
_AD='materials'
_AC='source_warped'
_AB='guided_epsilon'
_AA='guided_radius'
_A9='flow_max_edge'
_A8='coverage_sigma'
_A7='depth_epsilon'
_A6='depth_radius'
_A5='chroma_sigma'
_A4='gain_sigma'
_A3='mid_weight'
_A2='coarse_sigma'
_A1='fine_sigma'
_A0='sigma_color'
_z='diameter'
_y='gaussian'
_x='manifest'
_w='confidence'
_v='registered'
_u='unaligned'
_t='negative'
_s='positive'
_r='signed'
_q='count'
_p='aesthetic_evaluation'
_o='fb_threshold_working_px'
_n='max_displacement_working_px'
_m='depth_floor'
_l='max_abs_ev'
_k='sigma_space'
_j='D13'
_i='D08'
_h='D07'
_g='D06'
_f='utf-8'
_e='version'
_d='applied'
_c='reflect'
_b='pair'
_a='coverage'
_Z='depth'
_Y='field'
_X='preview'
_W='final'
_V='log_gain'
_U='sha256'
_T='ecc'
_S='identity'
_R='radius'
_Q='sigma'
_P='D12'
_O='overlay'
_N='chroma_delta'
_M='ijk,k->ij'
_L='source'
_K='report'
_J='reason'
_I='epsilon'
_H=1.
_G=False
_F='family'
_E='name'
_D=True
_C='parameters'
_B='delta_linear'
_A=None
import argparse
from dataclasses import dataclass
import json,math
from pathlib import Path
from typing import Any
import cv2,numpy as np
from PIL import Image
from scipy.fft import dctn,idctn
from scipy.ndimage import gaussian_filter
import relight_layers as common
VERSION='3.0-delta-lab'
COMPOSE_OUTPUTS={_W:'final.png',_O:'effect_overlay.png',_X:'preview.jpg'}
METHOD_OUTPUTS={_r:'delta-signed.png',_s:'delta-positive.png',_t:'delta-negative.png',_Y:'field.npz',_K:'report.json'}
WORKING_DIRECTORY='_working'
WORKING_OUTPUTS={_L:'source-sRGB.png',_u:'relit-unaligned-sRGB.png',_v:'relit-registered-sRGB.png',_w:'structure-confidence.png',_Z:'depth-working.png',_a:'soft-coverage.png',_b:'pair.json'}
RUN_OUTPUTS={_L:'original-sRGB.png',_x:'manifest.json'}
METHODS={'D00':{_E:'未配准原始差值',_F:'unaligned-linear',_C:{}},'D01':{_E:'配准后原始差值',_F:'linear',_C:{}},'D02':{_E:'小尺度高斯',_F:_y,_C:{_Q:2.}},'D03':{_E:'大尺度高斯',_F:_y,_C:{_Q:8.}},'D04':{_E:'差值自身双边',_F:'delta-bilateral',_C:{_z:9,_A0:.08,_k:5.}},'D05':{_E:'原图亮度引导',_F:'source-guided',_C:{_R:12,_I:.002}},_g:{_E:'深度引导',_F:'depth-guided',_C:{_R:20,_I:.003}},_h:{_E:'RGB与深度联合双边',_F:'rgb-depth-joint',_C:{_R:4,'stride':2,'sigma_rgb':.16,'sigma_depth':.1,_k:3.}},_i:{_E:'材质分区归一卷积',_F:'semantic-normalized',_C:{_Q:6.,'palette_classes':8}},'D09':{_E:'低中频与结构置信',_F:'multiscale-confidence',_C:{_A1:2.,_A2:12.,_A3:.65}},'D10':{_E:'对数亮度增益加色差',_F:'log-gain-chroma',_C:{_I:.005,_A4:5.,_A5:8.,_l:6.}},'D11':{_E:'屏蔽泊松平滑',_F:'screened-poisson',_C:{'lambda':2e1,'boundary':'Neumann DCT'}},_P:{_E:'深度加软覆盖融合',_F:'depth-soft-coverage',_C:{_A6:16,_A7:.003,_A8:12.,_m:.25}},_j:{_E:'受限光流加引导传达',_F:'bounded-flow-guided','opt_in':_D,_C:{_A9:720,_n:12.,_o:1.5,_AA:12,_AB:.002}}}
PALETTE=np.array([[128,128,128],[242,170,133],[0,200,220],[208,64,200],[242,207,48],[49,94,234],[245,139,32],[48,48,48]],np.float32)
def reject_input_collisions(inputs,outputs)->_A:
	B={Path(A).resolve()for A in inputs if A is not _A}
	for A in outputs:
		if Path(A).resolve()in B:raise ValueError(f"Output must not overwrite an input file: {A}")
def run_output_paths(out:Path,methods:list[str])->list[Path]:A=out;return[A/B for B in RUN_OUTPUTS.values()]+[A/WORKING_DIRECTORY/B for B in WORKING_OUTPUTS.values()]+[A/B/C for B in methods for C in(*COMPOSE_OUTPUTS.values(),*METHOD_OUTPUTS.values())]
def resize_rgb_float(value:np.ndarray,size:tuple[int,int])->np.ndarray:A=value;return np.stack([common.resize_float(A[:,:,B],size)for B in range(A.shape[2])],axis=2)
def gaussian(value:np.ndarray,sigma:float)->np.ndarray:B=value;A=sigma;return gaussian_filter(B,(A,A,0)if B.ndim==3 else A,mode=_c).astype(np.float32)
def guided(value:np.ndarray,guide:np.ndarray,radius:int,epsilon:float)->np.ndarray:A=guide;B,C=common.guided_coefficients(A.astype(np.float32),value.astype(np.float32),radius,epsilon);return(B*A[:,:,_A]+C).astype(np.float32)
def semantic_labels(rgb:np.ndarray)->np.ndarray:
	B=rgb;C=np.empty(B.shape[:2],np.uint8)
	for A in range(0,B.shape[0],96):D=B[A:A+96].astype(np.float32);C[A:A+96]=np.argmin(np.sum((D[:,:,_A,:]-PALETTE[_A,_A,:,:])**2,axis=3),axis=2)
	return C
def normalized_semantic(value:np.ndarray,labels:np.ndarray,sigma:float)->np.ndarray:
	D=sigma;C=value;A=labels;E=np.zeros_like(C)
	for B in np.unique(A):F=(A==B).astype(np.float32);G=gaussian(F,D);H=gaussian(C*F[:,:,_A],D);I=H/np.maximum(G[:,:,_A],1e-06);E[A==B]=I[A==B]
	return E
def joint_bilateral(value:np.ndarray,rgb:np.ndarray,depth:np.ndarray,*,radius:int=4,stride:int=2,sigma_rgb:float=.16,sigma_depth:float=.1,sigma_space:float=3)->np.ndarray:
	I=stride;H=depth;E=value;B=radius;A=B;O=np.pad(E,((A,A),(A,A),(0,0)),mode=_c);P=np.pad(rgb,((A,A),(A,A),(0,0)),mode=_c);Q=np.pad(H,((A,A),(A,A)),mode=_c);J,K=E.shape[:2];L=np.zeros_like(E);M=np.zeros((J,K),np.float32)
	for C in range(-B,B+1,I):
		for D in range(-B,B+1,I):F=slice(A+C,A+C+J);G=slice(A+D,A+D+K);R=np.mean((P[F,G]-rgb)**2,axis=2);S=(Q[F,G]-H)**2;N=np.exp(-R/(2*sigma_rgb**2)-S/(2*sigma_depth**2)-(D*D+C*C)/(2*sigma_space**2)).astype(np.float32);L+=N[:,:,_A]*O[F,G];M+=N
	return L/np.maximum(M[:,:,_A],1e-06)
def screened_poisson(value:np.ndarray,coefficient:float)->np.ndarray:E='ortho';A=value;B,C=A.shape[:2];F=4*np.sin(np.pi*np.arange(B)/(2*B))[:,_A]**2+4*np.sin(np.pi*np.arange(C)/(2*C))[_A,:]**2;D=dctn(A,axes=(0,1),norm=E);D/=1+coefficient*F[:,:,_A];return idctn(D,axes=(0,1),norm=E).astype(np.float32)
def structural_confidence(source:np.ndarray,relit:np.ndarray)->np.ndarray:A=np.array([.2126,.7152,.0722],np.float32);B=np.einsum(_M,source,A);C=np.einsum(_M,relit,A);D=np.abs(C-gaussian(C,2)-(B-gaussian(B,2)));return np.clip(np.exp(-gaussian(D,1)/.045),.03,1).astype(np.float32)
def align_reference(source_codes:np.ndarray,relit_codes:np.ndarray,mode:str,coverage:np.ndarray|_A=_A)->tuple[np.ndarray,dict[str,Any]]:
	T='matrix_reference_sampling';J=coverage;G=mode;F=source_codes;C=relit_codes;D,E=F.shape[:2];A={'requested':G,_d:_S,T:[[_H,.0,.0],[.0,_H,.0]],_AC:_G,'flow':'none','boundary':'transparent validity; invalid reference pixels replaced by original'}
	if G==_S or np.array_equal(F,C):A[_J]='requested identity'if G==_S else'identical decoded working images';return C.copy(),A
	if G!=_T:raise ValueError('registration must be identity or ecc')
	H=min(_H,640/max(D,E));K=max(16,round(E*H)),max(16,round(D*H))
	def L(codes):D=cv2.resize(codes.astype(np.float32)/255,K,interpolation=cv2.INTER_AREA);A=np.einsum(_M,D,np.array([.2126,.7152,.0722],np.float32));A=cv2.GaussianBlur(A,(0,0),1.2);B=cv2.Sobel(A,cv2.CV_32F,1,0,ksize=3);C=cv2.Sobel(A,cv2.CV_32F,0,1,ksize=3);return np.sqrt(B*B+C*C).astype(np.float32)
	U=L(F);V=L(C);W=np.eye(2,3,dtype=np.float32);M=_A
	if J is not _A:
		N=(cv2.resize(J,K,interpolation=cv2.INTER_LINEAR)<.1).astype(np.uint8)*255
		if np.mean(N>0)>.15:M=N;A['ecc_mask']='background outside optional coverage; alignment only'
	try:
		O,B=cv2.findTransformECC(U,V,W,cv2.MOTION_EUCLIDEAN,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-06),M,3);B[:,2]/=H;P=math.degrees(math.atan2(float(B[1,0]),float(B[0,0])));Q=float(np.linalg.norm(B[:,2]));R=.025*max(D,E);A.update({'ecc_correlation':float(O),'proposed_shift_pixels':Q,'rotation_degrees':P,'maximum_allowed_shift_pixels':R,'maximum_allowed_rotation_degrees':1.5})
		if not np.all(np.isfinite(B))or abs(P)>1.5 or Q>R or O<.25:A[_J]='ECC proposal outside constrained bounds; identity retained';return C.copy(),A
		S=cv2.warpAffine(C,B,(E,D),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0));X=cv2.warpAffine(np.ones((D,E),np.float32),B,(E,D),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0);I=X>.999;S[~I]=F[~I];A.update({_d:'ecc-euclidean',T:B.astype(float).tolist(),'valid_fraction':float(I.mean()),_J:'bounded global proposal accepted'});return S,A
	except cv2.error as Y:A[_J]='ECC did not converge; identity retained';A['error']=str(Y).splitlines()[-1];return C.copy(),A
def bounded_flow_reference(source:np.ndarray,reference:np.ndarray,*,max_edge=720,max_displacement=12.,fb_threshold=1.5)->tuple[np.ndarray,dict]:
	Y='accepted_fraction';R=max_displacement;L=fb_threshold;K=source;B=reference;D,E=K.shape[:2];F=min(_H,max_edge/max(D,E));C=max(16,round(E*F)),max(16,round(D*F));A={_AC:_G,_d:_S,_n:R,_o:L,'flow_size':list(C),'invalid_fallback':'global ECC reference'}
	if np.array_equal(K,B):A[_J]='identical images';A[Y]=_H;return B.copy(),A
	def S(rgb):A=common.linear_to_srgb(rgb);B=cv2.resize(A,C,interpolation=cv2.INTER_AREA);D=cv2.cvtColor(B,cv2.COLOR_RGB2GRAY);return cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8)).apply(D)
	try:T=S(K);U=S(B);V=dict(pyr_scale=.5,levels=4,winsize=21,iterations=4,poly_n=7,poly_sigma=1.5,flags=0);G=cv2.calcOpticalFlowFarneback(T,U,_A,**V);Z=cv2.calcOpticalFlowFarneback(U,T,_A,**V);M,N=np.mgrid[:C[1],:C[0]].astype(np.float32);O=N+G[:,:,0];P=M+G[:,:,1];a=cv2.remap(Z,O,P,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0);H=np.linalg.norm(G+a,axis=2)/F;b=np.linalg.norm(G,axis=2)/F;c=(O>=1)&(P>=1)&(O<C[0]-2)&(P<C[1]-2);Q=c&(H<=L)&(b<=R)&np.isfinite(H);I=np.clip(1-H/L,0,1)*Q;J=cv2.resize(G,(E,D),interpolation=cv2.INTER_LINEAR)/F;I=cv2.resize(I.astype(np.float32),(E,D),interpolation=cv2.INTER_LINEAR);J*=I[:,:,_A];M,N=np.mgrid[:D,:E].astype(np.float32);W=cv2.remap(B,N+J[:,:,0],M+J[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101);X=I==0;W[X]=B[X];A.update({_d:'bounded-forward-backward-flow',Y:float(Q.mean()),'rejected_fraction':float(1-Q.mean()),'actual_max_displacement_working_px':float(np.linalg.norm(J,axis=2).max()),'median_fb_error_working_px':float(np.median(H)),_J:'experimental confidence-weighted local reference sampling'});return W,A
	except cv2.error as d:A[_J]='optical flow failed; globally aligned reference retained';A['error']=str(d).splitlines()[-1];return B.copy(),A
@dataclass
class Pair:native:np.ndarray;source_info:dict;source:np.ndarray;relit:np.ndarray;unaligned:np.ndarray;delta:np.ndarray;guide:np.ndarray;confidence:np.ndarray;depth:np.ndarray|_A;labels:np.ndarray|_A;coverage:np.ndarray|_A;metadata:dict
def prepare_pair(source:str|Path,relit:str|Path,*,depth:str|Path|_A=_A,materials:str|Path|_A=_A,coverage:str|Path|_A=_A,registration:str=_T,max_edge:int=1600)->Pair:
	S='relative_aspect_error';M=max_edge;L=coverage;K=materials;J=depth
	if M<16:raise ValueError('max-edge must be >=16')
	A,N=common.load_source(source);B,T=common.load_source(relit);E=A.shape[1],A.shape[0];C=B.shape[1],B.shape[0];U=common.ratio_check(C,E,'Complete relit reference');O=min(_H,M/max(C));D=max(1,round(C[0]*O)),max(1,round(C[1]*O));F=np.asarray(Image.fromarray(A).resize(D,Image.Resampling.LANCZOS),np.uint8).copy();P=np.asarray(Image.fromarray(B).resize(D,Image.Resampling.LANCZOS),np.uint8).copy();del B;Q={}
	def G(path,mode,label):C=label;A=path;B=common.load_data_image(A,mode);F=B.shape[1],B.shape[0];G=common.ratio_check(F,E,C);Q[C]={'file_name':Path(A).name,_U:common.file_hash(Path(A)),'original_size':list(F),S:G};return np.asarray(Image.fromarray(B).resize(D,Image.Resampling.BILINEAR),np.uint8).copy()
	V=G(J,'L',_Z)/np.float32(255)if J else _A;W=semantic_labels(G(K,'RGB',_AD))if K else _A;R=G(L,'L',_a)/np.float32(255)if L else _A;X,Y=align_reference(F,P,registration,R);H=common.srgb_to_linear(F);I=common.srgb_to_linear(X);Z=common.srgb_to_linear(P);a=np.einsum(_M,F.astype(np.float32)/255,np.array([.2126,.7152,.0722],np.float32));b={_e:VERSION,_L:N,_AE:T,S:U,'working_size':list(D),_AF:list(E),'registration':Y,'maps':Q,'delta_encoding':'signed linear-sRGB R_aligned - O_low; no negative clamp, no V2 whitening or additive hand-painted light',_AG:0,'original_is_warped':_G,_p:'reserved for user'};return Pair(A,N,H,I,Z,I-H,a,structural_confidence(H,I),V,W,R,b)
def filter_method(pair:Pair,method:str)->dict[str,np.ndarray]:
	C=method;B=pair
	if C not in METHODS:raise ValueError(f"Unknown method {C}")
	A=METHODS[C][_C];D=B.delta
	if C=='D00':return{_B:B.unaligned-B.source}
	if C=='D01':return{_B:D.copy()}
	if C in('D02','D03'):return{_B:gaussian(D,A[_Q])}
	if C=='D04':return{_B:cv2.bilateralFilter(D,A[_z],A[_A0],A[_k],borderType=cv2.BORDER_REFLECT_101)}
	if C=='D05':return{_B:guided(D,B.guide,A[_R],A[_I])}
	if C==_g:
		if B.depth is _A:raise ValueError('D06 requires an inferred depth map')
		return{_B:guided(D,B.depth,A[_R],A[_I])}
	if C==_h:
		if B.depth is _A:raise ValueError('D07 requires an inferred depth map')
		return{_B:joint_bilateral(D,B.source,B.depth,**A)}
	if C==_i:
		if B.labels is _A:raise ValueError('D08 requires a semantic material map')
		return{_B:normalized_semantic(D,B.labels,A[_Q])}
	if C=='D09':E=gaussian(D,A[_A2]);H=gaussian(D,A[_A1]);return{_B:E+A[_A3]*B.confidence[:,:,_A]*(H-E)}
	if C=='D10':F=np.array([.2126,.7152,.0722],np.float32);I=np.einsum(_M,B.source,F);J=np.einsum(_M,B.relit,F);G=np.clip(np.log2((J+A[_I])/(I+A[_I])),-A[_l],A[_l]);K=B.relit-B.source*np.exp2(G[:,:,_A]);return{_V:gaussian(G,A[_A4]),_N:gaussian(K,A[_A5])}
	if C=='D11':return{_B:screened_poisson(D,A['lambda'])}
	if C==_P:
		if B.depth is _A or B.coverage is _A:raise ValueError('D12 requires depth and coverage maps')
		L=guided(D,B.depth,A[_A6],A[_A7]);M=gaussian(B.coverage,A[_A8]);N=M*(A[_m]+(1-A[_m])*B.depth);return{_B:L*N[:,:,_A]}
	if C==_j:O,P=bounded_flow_reference(B.source,B.relit,max_edge=A[_A9],max_displacement=A[_n],fb_threshold=A[_o]);B.metadata.setdefault('experimental_alignment_branches',{})[_j]=P;return{_B:guided(O-B.source,B.guide,A[_AA],A[_AB])}
	raise AssertionError(C)
def field_size(field:dict)->tuple[int,int]:A=field;B=A[_B]if _B in A else A[_N];return B.shape[1],B.shape[0]
def effective_low_delta(field:dict,source_low:np.ndarray)->np.ndarray:
	A=field
	if _B in A:return A[_B]
	return source_low*(np.exp2(A[_V][:,:,_A])-1)+A[_N]
def compose_field(native:np.ndarray,field:dict,out:str|Path,*,strength:float=1)->dict:
	c='reconstruction_mean_code_error';b='reconstruction_max_code_error';J=native;G=strength;F=out;E=field
	if not math.isfinite(G)or not 0<=G<=3:raise ValueError(_AH)
	F=Path(F);F.mkdir(parents=_D,exist_ok=_D);A,C=J.shape[:2];H=C,A;common.ratio_check(field_size(E),H,'Filtered delta')
	for d in E.values():
		if not np.all(np.isfinite(d)):raise ValueError('Field must contain finite values')
	if _B in E:K=resize_rgb_float(E[_B],H);L=_A
	else:K=resize_rgb_float(E[_N],H);L=common.resize_float(E[_V],H)
	M=np.empty_like(J);S=np.empty((A,C,4),np.uint8);T=U=V=0;N=0;W=.0;X=0
	for B in range(0,A,128):
		D=min(B+128,A);O=J[B:D];Y=common.srgb_to_linear(O)
		if L is _A:I=G*K[B:D]
		else:I=Y*np.expm1(G*L[B:D,:,_A]*np.float32(math.log(2)))+G*K[B:D]
		P=Y+I;T+=int(np.count_nonzero(P<0));U+=int(np.count_nonzero(P>1));V+=int(np.count_nonzero(I<0));Q=np.all(I==0,axis=2);X+=int(Q.sum());R=common.linear_to_srgb(P);R[Q]=O[Q];M[B:D]=R;e,Z=common.make_overlay(O,R);S[B:D]=e;N=max(N,Z[b]);W+=Z[c]*(D-B)
	Image.fromarray(M,'RGB').save(F/COMPOSE_OUTPUTS[_W],icc_profile=common.SRGB_ICC,compress_level=3);Image.fromarray(S,'RGBA').save(F/COMPOSE_OUTPUTS[_O],icc_profile=common.SRGB_ICC,compress_level=3);a=Image.fromarray(M);a.thumbnail((900,1200),Image.Resampling.LANCZOS);a.save(F/COMPOSE_OUTPUTS[_X],quality=91,icc_profile=common.SRGB_ICC);return{_AF:[C,A],'strength':G,'native_source_grid_unchanged':_D,'clipped_below_zero_component_fraction':T/(A*C*3),'clipped_above_one_component_fraction':U/(A*C*3),'negative_delta_component_fraction':V/(A*C*3),'zero_delta_pixel_fraction':X/(A*C),_O:{'blend':'normal alpha in encoded sRGB on the exact color-managed base, 100% opacity',b:N,c:W/A},'display_mapping':'clip linear RGB to0..1; sRGB encode; no added V2 shoulder, whitening, or beauty processing'}
def save_field_previews(delta:np.ndarray,out:Path)->_A:
	A=delta;B=.25;D=np.clip(np.rint(128+A/B*127),0,255).astype(np.uint8);E=np.clip(np.rint(np.maximum(A,0)/B*255),0,255).astype(np.uint8);F=np.clip(np.rint(np.maximum(-A,0)/B*255),0,255).astype(np.uint8)
	for(G,H)in[(METHOD_OUTPUTS[_r],D),(METHOD_OUTPUTS[_s],E),(METHOD_OUTPUTS[_t],F)]:C=Image.fromarray(H);C.thumbnail((900,1200),Image.Resampling.BILINEAR);C.save(out/G)
def save_working_field(field:dict,path:Path,source_hash:str,relit_hash:str,method:str)->_A:np.savez_compressed(path,**field,source_sha256=np.asarray(source_hash),relit_sha256=np.asarray(relit_hash),method=np.asarray(method),version=np.asarray(VERSION))
def run_lab(source:str|Path,relit:str|Path,out:str|Path,*,depth=_A,materials=_A,coverage=_A,registration=_T,methods=_A,strength=_H,max_edge=1600,save_working=_G)->dict:
	P=methods;O=coverage;N=materials;M=depth;L=relit;J=save_working;I=strength;H=source;E=out;C=list(P)if P else[A for(A,B)in METHODS.items()if not B.get('opt_in')]
	if not C or len(set(C))!=len(C)or any(A not in METHODS for A in C):raise ValueError('Select unique known method IDs D00..D13')
	if not math.isfinite(I)or not 0<=I<=3:raise ValueError(_AH)
	E=Path(E);reject_input_collisions([H,L,M,N,O],run_output_paths(E,C));A=prepare_pair(H,L,depth=M,materials=N,coverage=O,registration=registration,max_edge=max_edge)
	if any(A in C for A in[_g,_h,_P])and A.depth is _A:raise ValueError('Selected methods require depth')
	if _i in C and A.labels is _A:raise ValueError('D08 requires materials')
	if _P in C and A.coverage is _A:raise ValueError('D12 requires coverage')
	D=E/WORKING_DIRECTORY;D.mkdir(parents=_D,exist_ok=_D);common.save_rgb(A.native,E/RUN_OUTPUTS[_L]);common.save_rgb(common.linear_to_srgb(A.source),D/WORKING_OUTPUTS[_L]);common.save_rgb(common.linear_to_srgb(A.unaligned),D/WORKING_OUTPUTS[_u]);common.save_rgb(common.linear_to_srgb(A.relit),D/WORKING_OUTPUTS[_v]);Image.fromarray(np.rint(A.confidence*255).astype(np.uint8)).save(D/WORKING_OUTPUTS[_w])
	if A.depth is not _A:Image.fromarray(np.rint(A.depth*255).astype(np.uint8)).save(D/WORKING_OUTPUTS[_Z])
	if A.coverage is not _A:Image.fromarray(np.rint(gaussian(A.coverage,12)*255).astype(np.uint8)).save(D/WORKING_OUTPUTS[_a])
	(D/WORKING_OUTPUTS[_b]).write_text(json.dumps(A.metadata,ensure_ascii=_G,indent=2),encoding=_f);K=[]
	for B in C:
		F=E/B;F.mkdir(parents=_D,exist_ok=_D);G=filter_method(A,B);Q=compose_field(A.native,G,F,strength=I);R=effective_low_delta(G,A.source);save_field_previews(R,F)
		if J:save_working_field(G,F/METHOD_OUTPUTS[_Y],A.source_info[_U],A.metadata[_AE][_U],B)
		Q.update({_e:VERSION,'method_id':B,**METHODS[B],_b:A.metadata,'coverage_applied_to_delta':B==_P,'field_storage':'working-resolution float32 NPZ'if J else'preview only','source_unchanged':common.file_hash(Path(H))==A.source_info[_U],_p:'user only; no ranking or beauty rejection','limitations':['Filtered residual may retain reference geometry or texture drift.','Inferred depth/material guides are not calibrated or pixel-exact.','Clipping, sRGB conversion and quantization can change local contrast.','Working field previews are visualization encodings; field.npz is the reusable signed data.']});(F/METHOD_OUTPUTS[_K]).write_text(json.dumps(Q,ensure_ascii=_G,indent=2),encoding=_f);K.append({'id':B,_E:METHODS[B][_E],_F:METHODS[B][_F],'folder':B,_W:f"{B}/{COMPOSE_OUTPUTS[_W]}",_O:f"{B}/{COMPOSE_OUTPUTS[_O]}",_X:f"{B}/{COMPOSE_OUTPUTS[_X]}",_Y:f"{B}/{METHOD_OUTPUTS[_Y]}"if J else _A,_K:f"{B}/{METHOD_OUTPUTS[_K]}",_C:METHODS[B][_C]});print(f"{B} complete",flush=_D);del G,R
	S={_e:VERSION,_b:A.metadata,'methods':K,_q:len(K),_AG:0,'aesthetic_selection':'none'};(E/RUN_OUTPUTS[_x]).write_text(json.dumps(S,ensure_ascii=_G,indent=2),encoding=_f);return S
def apply_saved(source:str|Path,field_path:str|Path,out:str|Path,strength:float=_H)->dict:
	H='source_sha256';F=source;D=field_path;A=out;A=Path(A);reject_input_collisions([F,D],[A/B for B in(*COMPOSE_OUTPUTS.values(),METHOD_OUTPUTS[_K])]);I,G=common.load_source(F)
	with np.load(D,allow_pickle=_G)as B:
		if H not in B or str(B[H].item())!=G[_U]:raise ValueError('Working field belongs to a different original source')
		C={A:np.asarray(B[A],np.float32).copy()for A in[_B,_V,_N]if A in B}
		if not(_B in C or _V in C and _N in C):raise ValueError('Saved field lacks signed delta or log-gain/chroma data')
	E=compose_field(I,C,A,strength=strength);E.update({_L:G,'field_sha256':common.file_hash(Path(D)),_e:VERSION,_p:'user'});(A/METHOD_OUTPUTS[_K]).write_text(json.dumps(E,ensure_ascii=_G,indent=2),encoding=_f);return E
def main()->int:
	K='list-methods';J='--strength';I='--out';H='--source';G='run';D=argparse.ArgumentParser(description=__doc__);E=D.add_subparsers(dest='command',required=_D);B=E.add_parser(G,help='Prepare one reference once and export local filter candidates');B.add_argument(H,type=Path,required=_D);B.add_argument('--relit',type=Path,required=_D);B.add_argument(I,type=Path,required=_D)
	for L in[_Z,_AD,_a]:B.add_argument('--'+L,type=Path)
	B.add_argument('--registration',choices=[_T,_S],default=_T);B.add_argument('--methods',nargs='+',choices=list(METHODS));B.add_argument(J,type=float,default=_H);B.add_argument('--max-edge',type=int,default=1600);B.add_argument('--save-working',action='store_true');C=E.add_parser('apply',help='Reapply a cached low-resolution signed field at native size');C.add_argument(H,type=Path,required=_D);C.add_argument('--field',type=Path,required=_D);C.add_argument(I,type=Path,required=_D);C.add_argument(J,type=float,default=_H);E.add_parser(K);A=D.parse_args()
	try:
		if A.command==K:print(json.dumps(METHODS,ensure_ascii=_G,indent=2));return 0
		if A.command==G:F=run_lab(A.source,A.relit,A.out,depth=A.depth,materials=A.materials,coverage=A.coverage,registration=A.registration,methods=A.methods,strength=A.strength,max_edge=A.max_edge,save_working=A.save_working)
		else:F=apply_saved(A.source,A.field,A.out,A.strength)
	except(ValueError,OSError,cv2.error)as M:D.exit(2,f"Error: {M}\n")
	print(json.dumps({'complete':_D,'out':str(A.out.resolve()),_q:F.get(_q,1)},ensure_ascii=_G));return 0
if __name__=='__main__':raise SystemExit(main())
