from __future__ import annotations
_e='composite'
_d='signed'
_c='version'
_b='normal alpha in encoded sRGB; opacity 100%'
_a='alpha_max'
_Z='transparent_fraction'
_Y='display_size'
_X='transparency'
_W='additive_linear'
_V='processing'
_U='encoding'
_T='source_sha256'
_S='.npz'
_R='prepare'
_Q='source'
_P='operation'
_O='reconstruction_mean_code_error'
_N='reconstruction_max_code_error'
_M='relative_aspect_error'
_L='size'
_K='source_unchanged'
_J='native_size'
_I='file_name'
_H=False
_G='RGBA'
_F='add-only'
_E='sha256'
_D='reflect'
_C=True
_B='RGB'
_A=None
import argparse,hashlib,io,json,math
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image,ImageCms,ImageOps
from scipy.ndimage import gaussian_filter,uniform_filter
VERSION='2.2.0'
SRGB_PROFILE=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))
SRGB_ICC=SRGB_PROFILE.tobytes()
RATIO_TOLERANCE=.01
def file_hash(path:Path)->str:
	A=hashlib.sha256()
	with path.open('rb')as B:
		for C in iter(lambda:B.read(1048576),b''):A.update(C)
	return A.hexdigest()
def load_source(path:str|Path)->tuple[np.ndarray,dict[str,Any]]:
	C=path;C=Path(C)
	with Image.open(C)as B:
		B.load();I=B.size;J=B.mode;K=int(B.getexif().get(274,1));D=B.info.get('icc_profile');A=ImageOps.exif_transpose(B)
		if A.mode in(_G,'LA','PA')or _X in A.info:
			if A.convert(_G).getchannel('A').getextrema()!=(255,255):raise ValueError('The source must be an opaque photograph; transparent source pixels are unsupported.')
			A=A.convert(_B)
		elif A.mode=='P':A=A.convert(_B)
		if D:
			try:F=ImageCms.ImageCmsProfile(io.BytesIO(D));G=ImageCms.getProfileDescription(F).strip();A=ImageCms.profileToProfile(A,F,SRGB_PROFILE,outputMode=_B,renderingIntent=0)
			except(OSError,ValueError,ImageCms.PyCMSError)as L:raise ValueError('Embedded ICC profile could not be converted to sRGB; refusing an unlabelled color change.')from L
			H='embedded ICC converted to sRGB using LittleCMS, perceptual rendering intent'
		else:
			if A.mode not in(_B,_G,'L','LA','P'):raise ValueError(f"Unprofiled source mode {A.mode} is not supported; provide a color-managed sRGB image.")
			A=A.convert(_B);G=_A;H='no embedded ICC: decoded RGB assumed sRGB'
		E=np.asarray(A,dtype=np.uint8).copy()
	return E,{_E:file_hash(C),_I:C.name,'stored_size':list(I),_Y:[E.shape[1],E.shape[0]],'exif_orientation':K,'original_mode':J,'embedded_icc':bool(D),'source_profile_name':G,'color_action':H,'working_color':'linear sRGB (float32)','output_encoding':'8-bit sRGB PNG with embedded sRGB profile; no copied EXIF/GPS'}
def load_data_image(path:str|Path,mode:str)->np.ndarray:
	with Image.open(path)as A:
		A=ImageOps.exif_transpose(A)
		if(A.mode in(_G,'LA','PA')or _X in A.info)and A.convert(_G).getchannel('A').getextrema()!=(255,255):raise ValueError('Data maps must be opaque; use a separate coverage mask, not implicit alpha.')
		return np.asarray(A.convert(mode),dtype=np.uint8).copy()
def ratio_check(size:tuple[int,int],reference:tuple[int,int],label:str)->float:
	B=reference;A=abs(size[0]/size[1]/(B[0]/B[1])-1)
	if A>RATIO_TOLERANCE:raise ValueError(f"{label} aspect ratio differs by {A:.2%}; expected the same complete FOV (no automatic crop/warp).")
	return A
def resize_float(array:np.ndarray,size:tuple[int,int])->np.ndarray:
	A=array
	if(A.shape[1],A.shape[0])==size:return A.astype(np.float32,copy=_C)
	return np.asarray(Image.fromarray(A.astype(np.float32),mode='F').resize(size,Image.Resampling.BILINEAR),dtype=np.float32).copy()
def srgb_to_linear(array:np.ndarray)->np.ndarray:A=array;A=A.astype(np.float32)/np.float32(255);return np.where(A<=.04045,A/12.92,((A+.055)/1.055)**2.4).astype(np.float32)
def linear_to_srgb(array:np.ndarray)->np.ndarray:A=array;A=np.clip(A,0,1);B=np.where(A<=.0031308,A*12.92,1.055*np.power(A,1/2.4)-.055);return np.clip(np.rint(B*255),0,255).astype(np.uint8)
def luminance_srgb(pixels:np.ndarray)->np.ndarray:return np.einsum('ijk,k->ij',pixels.astype(np.float32)/255,np.array([.2126,.7152,.0722],dtype=np.float32))
def guided_coefficients(guide:np.ndarray,field:np.ndarray,radius:int,epsilon:float)->tuple[np.ndarray,np.ndarray]:
	D=field;B=guide;A=2*radius+1;C=uniform_filter(B,size=A,mode=_D);K=uniform_filter(B*B,size=A,mode=_D)-C*C;F=np.empty_like(D,dtype=np.float32);G=np.empty_like(D,dtype=np.float32)
	for E in range(3):H=D[:,:,E];I=uniform_filter(H,size=A,mode=_D);L=uniform_filter(B*H,size=A,mode=_D)-C*I;J=L/(np.maximum(K,0)+epsilon);M=I-J*C;F[:,:,E]=uniform_filter(J,size=A,mode=_D);G[:,:,E]=uniform_filter(M,size=A,mode=_D)
	return F,G
def soft_rolloff(original:np.ndarray,target:np.ndarray,knee:float=.8)->np.ndarray:F=original;G=target-F;L=np.minimum(G,0);H=np.maximum(G,0);C=np.maximum(F+L,0);D=np.max(C,axis=2);M=np.max(C+H,axis=2);A=M-D;I=np.maximum(knee-D,0);E=np.maximum(1-np.maximum(knee,D),0);B=np.maximum(A-I,0);J=np.zeros_like(B);np.divide(E*B,E+B,out=J,where=E+B>0);N=np.minimum(A,I+J);K=np.ones_like(A);np.divide(N,A,out=K,where=A>1e-08);return np.clip(C+H*K[:,:,_A],0,1)
def make_overlay(original:np.ndarray,result:np.ndarray)->tuple[np.ndarray,dict[str,Any]]:F=result;C=original;A=C.astype(np.float32)/255;G=F.astype(np.float32)/255;D=G-A;H=np.zeros_like(A);np.divide(D,1-A,out=H,where=D>0);I=np.zeros_like(A);np.divide(-D,A,out=I,where=D<0);M=np.maximum(H,I).max(axis=2);E=np.clip(np.ceil(M*255),0,255).astype(np.uint8);B=E.astype(np.float32)/255;J=np.zeros_like(A);N=G-A*(1-B[:,:,_A]);np.divide(N,B[:,:,_A],out=J,where=B[:,:,_A]>0);K=np.clip(np.rint(J*255),0,255).astype(np.uint8);O=np.dstack([K,E]);P=np.clip(np.rint(K.astype(np.float32)*B[:,:,_A]+C*(1-B[:,:,_A])),0,255).astype(np.uint8);L=np.abs(P.astype(np.int16)-F.astype(np.int16));return O,{'blend':_b,_J:[C.shape[1],C.shape[0]],_N:int(L.max()),_O:float(L.mean()),_Z:float(np.mean(E==0)),_a:int(E.max())}
def neutral_specular_shoulder(adjusted:np.ndarray,target:np.ndarray,addition:np.ndarray)->np.ndarray:C=addition;A=adjusted;D=np.max(C,axis=2);B=np.min(C,axis=2);E=np.zeros_like(B);np.divide(B,D,out=E,where=D>1e-08);F=np.clip((E-.8)/.2,0,1);G=np.clip((np.max(target,axis=2)-.8)/.6,0,1);H=F*np.clip(B/.4,0,1)*G;I=np.max(A,axis=2);return A+H[:,:,_A]*(I[:,:,_A]-A)
def save_rgb(pixels:np.ndarray,path:Path)->_A:Image.fromarray(pixels,mode=_B).save(path,icc_profile=SRGB_ICC)
def preview_size(size:tuple[int,int],maximum:int=1600)->tuple[int,int]:A=size;B=min(1,maximum/max(A));return max(1,round(A[0]*B)),max(1,round(A[1]*B))
def prepare(source:str|Path,out:str|Path,max_edge:int=1600)->dict[str,Any]:
	H='prepared.png';C=max_edge;B=source;A=out
	if C<16:raise ValueError('max-edge must be at least 16 pixels')
	I,D=load_source(B);A=Path(A);A.mkdir(parents=_C,exist_ok=_C)
	if Path(B).resolve()==(A/H).resolve():raise ValueError('The reference output must not overwrite the source file')
	E=Image.fromarray(I,mode=_B);F=preview_size(E.size,C);E.resize(F,Image.Resampling.LANCZOS).save(A/H,icc_profile=SRGB_ICC);G={_c:VERSION,_P:_R,_Q:D,'reference_size':list(F),'crop':'none',_K:file_hash(Path(B))==D[_E]};(A/'prepare.json').write_text(json.dumps(G,ensure_ascii=_H,indent=2),encoding='utf-8');return G
def load_ev_field(path:str|Path,original:np.ndarray,source_hash:str,*,ev_range:float,smooth:float,edge_radius:int,epsilon:float,mode:str)->tuple[np.ndarray,dict[str,Any]]:
	P=edge_radius;O=original;K=smooth;J=ev_range;B=path;B=Path(B);E,F=O.shape[:2];G=F,E;H={_I:B.name,_E:file_hash(B)}
	if B.suffix.lower()==_S:
		with np.load(B,allow_pickle=_H)as I:
			if'ev'not in I:raise ValueError("Reusable NPZ field must contain the float32 'ev' array")
			A=np.asarray(I['ev'],dtype=np.float32).copy()
			if A.shape!=(E,F,3):raise ValueError("Saved NPZ field must match this photograph's exact native display dimensions")
			if not np.all(np.isfinite(A))or np.max(np.abs(A))>32:raise ValueError('Saved NPZ EV values must be finite and in the supported -32..32 range')
			L=str(I[_T].item())if _T in I else _A
			if L and L!=source_hash:raise ValueError('Saved NPZ belongs to a different original source; refusing to reuse its lighting field')
		if mode==_F:np.maximum(A,0,out=A)
		H.update({_L:list(G),_M:0,_U:'native float32 EV from NPZ; already includes its saved coverage/strength, before highlight rolloff',_V:'no repeated smoothing or guided filtering','source_hash_verified':bool(L)});return A,H
	Q=load_data_image(B,_B);R,S=Q.shape[:2];M=S,R;V=ratio_check(M,G,'Lighting field');C=(Q.astype(np.float32)-128)/127*J
	if K:C=gaussian_filter(C,sigma=(K,K,0),mode=_D)
	D=luminance_srgb(O);D=gaussian_filter(D,sigma=1.25*max(F/S,E/R),mode=_D);W=resize_float(D,M)
	if P:T,U=guided_coefficients(W,C,P,epsilon)
	else:T=np.zeros_like(C);U=C;D.fill(0)
	A=np.empty((E,F,3),dtype=np.float32)
	for N in range(3):X=resize_float(T[:,:,N],G);Y=resize_float(U[:,:,N],G);A[:,:,N]=X*D+Y
	Z=0 if mode==_F else-128/127*J;np.clip(A,Z,J,out=A);H.update({_L:list(M),_M:V,_U:'EV[channel] = (uint8_code[channel] - 128) / 127 * ev_range; ICC ignored for data maps',_V:'smooth EV and original-aware guided enlargement'});return A,H
def load_saved_additive(path:str|Path,native_size:tuple[int,int])->np.ndarray|_A:
	B=native_size
	if Path(path).suffix.lower()!=_S:return
	with np.load(path,allow_pickle=_H)as C:
		if _W not in C:return
		A=np.asarray(C[_W],dtype=np.float32).copy()
	if A.shape!=(B[1],B[0],3):raise ValueError('Saved NPZ additive_linear must match the native display dimensions')
	if not np.all(np.isfinite(A))or np.any(A<0):raise ValueError('Saved NPZ additive_linear must be finite and nonnegative')
	return A
def load_additive_field(path:str|Path,native_size:tuple[int,int],*,smooth:float)->tuple[np.ndarray,dict[str,Any]]:
	E=native_size;B=smooth;A=path;A=Path(A)
	if A.suffix.lower()==_S:raise ValueError('Use --field to reuse a combined NPZ; --additive-field expects a black-zero RGB image')
	C=load_data_image(A,_B);F=C.shape[1],C.shape[0];G=ratio_check(F,E,'Additive lighting field');D=C.astype(np.float32)/255
	if B:D=gaussian_filter(D,sigma=(B,B,0),mode=_D)
	H=np.stack([resize_float(D[:,:,A],E)for A in range(3)],axis=2);I={_I:A.name,_E:file_hash(A),_L:list(F),_M:G,_U:'black-zero linear RGB data: code / 255 times additive_scale; ICC ignored',_V:'independent light-map smoothing then bilinear enlargement; no diffuse guided filtering'};return H,I
def composite(source:str|Path,field_path:str|Path|list[str|Path]|tuple[str|Path,...]|_A,out:str|Path,*,mask_path:str|Path|_A=_A,strength:float=1,ev_range:float=2,smooth:float=1.5,edge_radius:int=8,epsilon:float=.01,mode:str=_F,save_arrays:bool=_H,field_strengths:list[float]|tuple[float,...]|_A=_A,additive_paths:list[str|Path]|tuple[str|Path,...]|_A=_A,additive_strengths:list[float]|tuple[float,...]|_A=_A,additive_scale:float=.2,additive_smooth:float=.8,additive_texture:float=0)->dict[str,Any]:
	AK='additive_preview.png';AJ='report.json';AI='coverage_preview.png';AH='field_preview.png';AG='effect_overlay.png';AF='final.png';AE='linear_contribution_weight';A1=additive_strengths;A0=field_strengths;z='relight_arrays.npz';o=save_arrays;n=edge_radius;m=source;b=additive_smooth;a=mode;Z=epsilon;Y=smooth;X=field_path;S=additive_scale;R=ev_range;Q=mask_path;L=strength;K=additive_texture;G=additive_paths;E=out;AL=[L,R,Y,Z,S,b,K]
	if not all(math.isfinite(A)for A in AL):raise ValueError('All numerical parameters must be finite')
	if not 0<=L<=2 or not 0<R<=8 or not 0<=Y<=64 or not 0<=n<=128 or Z<=0:raise ValueError('Expected strength 0..2, EV range (0,8], smooth 0..64, edge radius 0..128, epsilon > 0')
	if not 0<=S<=4 or not 0<=b<=64:raise ValueError('Expected additive-scale 0..4 and additive-smooth 0..64')
	if not 0<=K<=1:raise ValueError('Expected additive-texture in 0..1')
	if a not in(_F,_d):raise ValueError('mode must be add-only or signed')
	M=list(X)if isinstance(X,(list,tuple))else[X]if X is not _A else[];G=list(G)if G is not _A else[]
	if not M and not G:raise ValueError('At least one EV field or additive lighting field is required')
	T=list(A0)if A0 is not _A else[1.]*len(M)
	if len(T)!=len(M)or any(not math.isfinite(A)or not 0<=A<=4 for A in T):raise ValueError('Provide one field-strength in 0..4 for each lighting field (or omit all for 1.0)')
	c=list(A1)if A1 is not _A else[1.]*len(G)
	if len(c)!=len(G)or any(not math.isfinite(A)or not 0<=A<=4 for A in c):raise ValueError('Provide one additive-strength in 0..4 for each additive field (or omit all for 1.0)')
	F,d=load_source(m);D,U=F.shape[:2];N=U,D;A2=_A
	if Q:p=load_data_image(Q,'L');A3=p.shape[1],p.shape[0];AM=ratio_check(A3,N,'Coverage mask');H=resize_float(p.astype(np.float32)/255,N);np.clip(H,0,1,out=H);A2={_I:Path(Q).name,_E:file_hash(Path(Q)),_L:list(A3),_M:AM}
	else:H=np.ones((D,U),dtype=np.float32)
	e=[];A4=[];A=_A;q=len(M)==1 and T[0]==1;r=_A if q else np.zeros((D,U,3),dtype=np.float32)
	for(f,O)in zip(M,T):
		g,I=load_ev_field(f,F,d[_E],ev_range=R,smooth=Y,edge_radius=n,epsilon=Z,mode=a);g*=H[:,:,_A]*L;I[AE]=O;V=load_saved_additive(f,N);I['includes_saved_additive_linear']=V is not _A
		if V is not _A:
			V*=H[:,:,_A]*L*O
			if A is _A:A=V
			else:A+=V
		e.append(I)
		if q:J=g
		else:
			for B in range(0,D,192):C=min(B+192,D);r[B:C]+=O*np.expm1(g[B:C]*np.float32(math.log(2)))
			del g
	if not q:J=np.log2(np.maximum(1+r,np.float32(1e-08))).astype(np.float32);del r
	for(f,O)in zip(G,c):
		h,I=load_additive_field(f,N,smooth=b)
		if K:s=luminance_srgb(F);A5=gaussian_filter(s,sigma=max(U,D)/250,mode=_D);A6=np.clip(((s+.01)/(A5+.01))**2,.1,2.5);h*=(1-K+K*A6)[:,:,_A];del s,A5,A6
		I['source_texture_modulation']=K;h*=H[:,:,_A]*L*O*S;I[AE]=O;I['scale_linear']=S;A4.append(I)
		if A is _A:A=h
		else:A+=h
	P=np.empty_like(F)
	if A is not _A and not np.all(np.isfinite(A)):raise ValueError('Combined additive light exceeds finite float32 storage')
	i=np.empty_like(J)if o else _A
	for B in range(0,D,192):
		C=min(B+192,D);A7=F[B:C];A8=J[B:C];t=srgb_to_linear(A7);u=t*np.exp2(A8)
		if A is not _A:u+=A[B:C]
		j=soft_rolloff(t,u)
		if A is not _A:j=neutral_specular_shoulder(j,u,A[B:C])
		A9=linear_to_srgb(j);k=np.all(A8==0,axis=2)
		if A is not _A:k&=np.all(A[B:C]==0,axis=2)
		A9[k]=A7[k];P[B:C]=A9
		if i is not _A:i[B:C]=j-t;i[B:C][k]=0
	E=Path(E);E.mkdir(parents=_C,exist_ok=_C);v=[AF,AG,AH,AI,AJ,z]
	if A is not _A:v.append(AK)
	AN=[Path(A).resolve()for A in[m,*M,*G,Q]if A is not _A]
	if any((E/A).resolve()in AN for A in v):raise ValueError('Output files must not overwrite source, lighting field, or mask inputs')
	save_rgb(P,E/AF);l=np.empty((D,U,4),dtype=np.uint8);w=0;AA=.0
	for B in range(0,D,192):C=min(B+192,D);AO,AB=make_overlay(F[B:C],P[B:C]);l[B:C]=AO;w=max(w,AB[_N]);AA+=AB[_O]*(C-B)
	Image.fromarray(l,mode=_G).save(E/AG,icc_profile=SRGB_ICC);x=preview_size(N);AP=np.stack([resize_float(J[:,:,A],x)for A in range(3)],axis=2);AQ=np.clip(np.rint(128+127*AP/R),0,255).astype(np.uint8);Image.fromarray(AQ,mode=_B).save(E/AH);AR=np.clip(np.rint(resize_float(H,x)*255),0,255).astype(np.uint8);Image.fromarray(AR,mode='L').save(E/AI)
	if A is not _A:AS=np.stack([resize_float(A[:,:,B],x)for B in range(3)],axis=2);AT=np.clip(np.rint(AS/.2*255),0,255).astype(np.uint8);Image.fromarray(AT,mode=_B).save(E/AK)
	if o:
		AC={'ev':J,'delta_linear':i,_T:np.asarray(d[_E]),'field_semantics':np.asarray('ev: diffuse log2 gain; optional additive_linear: absolute positive linear RGB addition; both pre-rolloff, already include saved coverage, strengths and weights')}
		if A is not _A:AC[_W]=A
		np.savez_compressed(E/z,**AC)
	W=np.all(J==0,axis=2)
	if A is not _A:W&=np.all(A==0,axis=2)
	y=H==0;AU=bool(np.all(P>=F))if a==_F else _A;AD={_c:VERSION,_P:_e,_Q:d,'field':e[0]if len(e)==1 else _A,'fields':e,'additive_fields':A4,'mask':A2,'parameters':{'strength':L,'strength_semantics':'EV multiplier for diffuse; linear multiplier for additive radiance','field_strengths':T,'field_strength_semantics':'linear weight of each added gain-1 contribution and any saved absolute addition from that NPZ','ev_range':R,'smooth_sigma_map_pixels':Y,'edge_radius_map_pixels':n,'guide_preblur_sigma_map_pixels':1.25,'guided_epsilon':Z,'mode':a,'highlight_knee_linear':.8,'additive_strengths':c,'additive_scale_linear':S,'additive_smooth_sigma_map_pixels':b,'additive_texture':K},'composition':'diffuse_gain = 1 + sum(field_strength_i * (exp2(EV_i * strength * coverage) - 1)); target = original_linear * max(diffuse_gain, 1e-8) + sum(absolute_additive_light); apply one highlight rolloff after all sources; no geometric warp, crop, denoise, or generated RGB texture substitution',_J:list(N),'applied_ev_min':float(J.min()),'applied_ev_max':float(J.max()),'additive_linear_max':float(A.max())if A is not _A else .0,'unchanged_pixel_fraction':float(np.mean(W)),'unchanged_pixel_count':int(np.count_nonzero(W)),'zero_coverage_pixel_count':int(np.count_nonzero(y)),'zero_EV_pixels_exact':bool(np.array_equal(F[W],P[W])),'zero_EV_pixels_exact_scope':'pixels with zero diffuse EV AND zero absolute additive contribution','mask_zero_pixels_exact':bool(np.array_equal(F[y],P[y])),'add_only_preserves_each_original_channel':AU,_K:file_hash(Path(m))==d[_E],'overlay':{'blend':_b,_N:w,_O:AA/D,_Z:float(np.mean(l[:,:,3]==0)),_a:int(l[:,:,3].max())},'files':[A for A in v if A!=z or o],'limitations':['Inference maps may contain misplaced light or false edge structure; inspect before compositing.','Native pixel dimensions and photo geometry are preserved; lighting and quantization change affected pixel values.','No metric depth, measured light transport, physical calibration, or recovery of clipped/missing source detail.','Final and overlay are 8-bit sRGB; color-managed source decoding may differ from raw stored RGB codes.','The normal overlay is specific to this exact source and sRGB blending, not a source-independent light asset.','Combined NPZ adjusts the saved combined effect; retain separate source fields for independent lamp control. Saved EV and additive_linear already include coverage/strength; do not accidentally apply the old mask twice.','Absolute additive maps are artist-directed positive light data, not measured specular radiance; placement and reflection geometry need visual review.','Optional additive texture modulation uses bounded original luminance contrast, not measured reflectance; saved NPZ already includes it and is not modulated again.','Near-neutral absolute specular peaks enter an artistic display-white shoulder; this is not measured sensor clipping or a new surface texture.']};(E/AJ).write_text(json.dumps(AD,ensure_ascii=_H,indent=2),encoding='utf-8');return AD
def main()->int:
	I='--out';H='--source';D='append';E=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);G=E.add_subparsers(dest='command',required=_C);F=G.add_parser(_R,help='Make an oriented, color-managed reference without cropping');F.add_argument(H,required=_C,type=Path);F.add_argument(I,required=_C,type=Path);F.add_argument('--max-edge',type=int,default=1600);B=G.add_parser(_e,help='Apply an RGB EV field to the native source');B.add_argument(H,required=_C,type=Path);B.add_argument('--field',type=Path,action=D,help='Repeat for independent lamps; PNG RGB code field or reusable native EV/additive NPZ');B.add_argument('--field-strength',type=float,action=D,help='Repeat once per field: linear added-light weight in 0..4; omitted means all 1');B.add_argument('--additive-field',type=Path,action=D,help='Black-zero opaque RGB linear-light data image; repeat for separate highlights or rims');B.add_argument('--additive-strength',type=float,action=D,help='Repeat once per additive field: linear added-radiance weight in 0..4; omitted means all 1');B.add_argument('--additive-scale',type=float,default=.2,help='Absolute linear-sRGB radiance represented by code 255, in 0..4');B.add_argument('--additive-smooth',type=float,default=.8,help='Independent additive-map smoothing sigma, in map pixels');B.add_argument('--additive-texture',type=float,default=0,help='Optional original-luminance detail modulation in 0..1; applies only to new additive images, not saved NPZ');B.add_argument(I,required=_C,type=Path);B.add_argument('--mask',type=Path);B.add_argument('--strength',type=float,default=1);B.add_argument('--ev-range',type=float,default=2);B.add_argument('--smooth',type=float,default=1.5);B.add_argument('--edge-radius',type=int,default=8);B.add_argument('--epsilon',type=float,default=.01);B.add_argument('--mode',choices=(_F,_d),default=_F);B.add_argument('--save-arrays',action='store_true');A=E.parse_args()
	try:
		if A.command==_R:C=prepare(A.source,A.out,A.max_edge)
		else:C=composite(A.source,A.field,A.out,mask_path=A.mask,strength=A.strength,ev_range=A.ev_range,smooth=A.smooth,edge_radius=A.edge_radius,epsilon=A.epsilon,mode=A.mode,save_arrays=A.save_arrays,field_strengths=A.field_strength,additive_paths=A.additive_field,additive_strengths=A.additive_strength,additive_scale=A.additive_scale,additive_smooth=A.additive_smooth,additive_texture=A.additive_texture)
	except(ValueError,OSError)as J:E.exit(2,f"Error: {J}\n")
	print(json.dumps({_P:A.command,'output_directory':str(A.out.resolve()),_J:C.get(_J,C.get(_Q,{}).get(_Y)),_K:C[_K]},ensure_ascii=_H));return 0
if __name__=='__main__':raise SystemExit(main())
