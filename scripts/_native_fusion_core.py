_P='confidence'
_O='fortran_order'
_N='source'
_M='recursive_iterations'
_L='F01'
_K='shape'
_J='cols'
_I='rows'
_H='features'
_G='recursive_range_EV'
_F='F02'
_E='recursive_sigma_anchor_px'
_D=False
_C=1.
_B=True
_A=None
from pathlib import Path
import hashlib,io,json,math,sys,zipfile,cv2,numpy as np
from PIL import Image,ImageCms,ImageOps
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from _native_image_io import load_high_bit_rgb
EPS=.001
LUMA=np.array([.2126,.7152,.0722],np.float32)
SRGB_PROFILE=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB'))
SRGB_ICC=SRGB_PROFILE.tobytes()
def file_hash(path):
	A=hashlib.sha256()
	with Path(path).open('rb')as B:
		for C in iter(lambda:B.read(1048576),b''):A.update(C)
	return A.hexdigest()
def write_json(path,value):Path(path).parent.mkdir(parents=_B,exist_ok=_B);Path(path).write_text(json.dumps(value,ensure_ascii=_D,indent=2)+'\n',encoding='utf-8')
old=sys.modules[__name__]
POLICY={'version':'8.0-detail-separation-six-experiments','anchor_stride':2,'native_neighbors':9,'space_scale_work_px':4.,'color_scale_encoded_RGB':.075,'epsilon_linear':.001,'max_abs_EV':3.,'energy_sigma_work_px':8.,'multi_energy_sigma_work_px':[4.,8.,16.],'guide_sigma_work_px':3.,_E:4.,_G:.25,_M:3,'structure_derivative_sigma_work_px':_C,'structure_statistics_sigma_work_px':3.,'structure_confidence_NCC_low':.25,'structure_confidence_NCC_high':.65,'anti_texture_band_sigma_anchor_px':_C,'anti_texture_statistics_sigma_anchor_px':4.,'negative_projection_bound':-.8,'anti_texture_min_correlation':.15,'trusted_fine_gain_bound_EV':.25,'per_image_manual_parameters':_D,'output':'native linear source times exp2(estimated gain); no RGB blur/warp/resize/sharpen','guide_maps_used':[],'image_generation_upload_download_calls':0}
def load_source(path):
	M='RGB';I='A';D=path
	with Image.open(D)as A:
		F=A.size;J=A.format;G=int(A.getexif().get(274,1));K=load_high_bit_rgb(D,A,G)
		if K is _A:
			A.load();F=A.size;G=int(A.getexif().get(274,1));L=A.info.get('icc_profile');B=ImageOps.exif_transpose(A)
			if I in B.getbands():E=B.getchannel(I)
			elif'transparency'in B.info:E=B.convert('RGBA').getchannel(I)
			else:E=_A
			if E is not _A and E.getextrema()!=(255,255):raise ValueError('Photographic input must be opaque')
			if L:B=ImageCms.profileToProfile(B,ImageCms.ImageCmsProfile(io.BytesIO(L)),SRGB_PROFILE,outputMode=M);H='ICC converted to sRGB'
			else:B=B.convert(M);H='unprofiled RGB assumed sRGB'
			C=np.asarray(B,np.uint8).copy()
		else:
			C,H=K
			if J=='TIFF':F=int(A.tag_v2[256]),int(A.tag_v2[257])
	return C,{'path':str(Path(D).resolve()),'sha256':file_hash(D),'stored_size':list(F),'native_size':[C.shape[1],C.shape[0]],'exif_orientation':G,'format':J,'bit_depth':np.iinfo(C.dtype).bits,'color':H}
def srgb_to_linear(codes):B=codes;A=np.asarray(B,np.float32)/np.float32(np.iinfo(B.dtype).max);return np.where(A<=.04045,A/12.92,((A+.055)/1.055)**2.4).astype(np.float32)
def linear_to_float(x):x=np.clip(x,0,1);return np.where(x<=.0031308,x*12.92,1.055*np.power(x,1/2.4)-.055).astype(np.float32)
def linear_to_srgb(x,dtype=np.uint8):A=dtype;B=np.iinfo(A).max;return np.clip(np.rint(linear_to_float(x)*B),0,B).astype(A)
def area_weights(source_length,target_length):
	B=target_length;A=source_length
	if not 0<B<=A:raise ValueError('Exact area integration is only used for downsampling')
	C=A/B;F,G,H=[],[],[]
	for D in range(B):
		I,J=D*C,(D+1)*C
		for E in range(int(math.floor(I)),min(A,int(math.ceil(J)))):
			K=max(.0,min(J,E+_C)-max(I,E))
			if K:F.append(D);G.append(E);H.append(K/C)
	return csr_matrix((np.asarray(H,np.float32),(F,G)),shape=(B,A),dtype=np.float32)
def median(x,axis):A=axis;B=(x.shape[A]-1)//2;return np.take(np.partition(x,B,axis=A),B,axis=A)
def make_anchors(low,ref,base):F,G=low.shape[:2];H,I=np.mgrid[0:F:2,0:G:2];A=H.ravel();B=I.ravel();C=low[A,B];D=ref[A,B];J=np.column_stack((B/4.,A/4.,base.linear_to_float(C)/.075)).astype(np.float32);K=np.clip(np.log2((D+EPS)/(C+EPS)),-3,3).astype(np.float32);E=C@LUMA;L=D@LUMA;return{_H:J,_I:A,_J:B,_N:C,'target':D,'q':K,'luma_q':np.clip(np.log2((L+EPS)/(E+EPS)),-3,3).astype(np.float32),'source_log_luma':np.log2(E+EPS).astype(np.float32)}
def model_neighbors(a):
	I=cKDTree(a[_H],compact_nodes=_B,balanced_tree=_B);A=len(a[_N]);B=min(25,A);G=np.empty((A,B),np.uint32);H=np.empty((A,B),np.float32)
	for C in range(0,A,8192):
		D=min(A,C+8192);E,F=I.query(a[_H][C:D],k=B,workers=2)
		if B==1:E=E[:,_A];F=F[:,_A]
		G[C:D]=F;H[C:D]=E
	return G,H
def fit_nuisance(a,ids,dist,low):
	K=np.log2(low+EPS).astype(np.float32);T=cv2.Sobel(K,cv2.CV_32F,1,0,ksize=3,scale=.125);U=cv2.Sobel(K,cv2.CV_32F,0,1,ksize=3,scale=.125);L=T[a[_I],a[_J]];M=U[a[_I],a[_J]];E=len(ids);N=np.empty((E,3),np.float32);O=np.empty((E,2),np.float32)
	for D in range(0,E,2048):
		F=min(E,D+2048);C=ids[D:F];I,G=C.shape;A=np.zeros((I,G,3,5),np.float32)
		for B in range(3):A[:,:,B,B]=1
		A[:,:,:,3]=L[C];A[:,:,:,4]=M[C];A=A.reshape(I,G*3,5);P=a['q'][C].reshape(I,G*3);H=np.maximum(np.exp(-.5*np.minimum(dist[D:F]**2,16)),.001).astype(np.float32);H=np.repeat(H,3,axis=1);J=H.copy();V=median(a['q'][C[:,:min(9,G)]],1)
		for Z in range(3):Q=np.einsum('bki,bk,bkj->bij',A,J,A);Q[:,np.arange(5),np.arange(5)]+=np.array([.002,.002,.002,.15,.15],np.float32);R=np.einsum('bki,bk,bk->bi',A,J,P);R[:,:3]+=.002*V;B=np.linalg.solve(Q,R[...,_A])[...,0].astype(np.float32);W=np.maximum(np.linalg.norm(B[:,3:],axis=1)/3.,_C);B[:,3:]/=W[:,_A];S=np.abs(P-np.einsum('bki,bi->bk',A,B));X=np.maximum(median(S,1)*1.4826,.04);J=H*np.minimum(_C,1.5*X[:,_A]/np.maximum(S,1e-08))
		Y=a['q'][C]-L[C]*B[:,_A,3,_A]-M[C]*B[:,_A,4,_A];N[D:F]=np.clip(median(Y,1),-3,3);O[D:F]=B[:,3:]
	return N,O
def save_npz(path,arrays):
	B=path;B=Path(B);D=B.with_name(B.stem+'.building.npz')
	with zipfile.ZipFile(D,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=_B)as F:
		for(G,A)in arrays.items():
			A=np.asarray(A)
			with F.open(G+'.npy','w',force_zip64=_B)as C:
				np.lib.format.write_array_header_2_0(C,{'descr':np.lib.format.dtype_to_descr(A.dtype),_O:_D,_K:A.shape})
				if A.ndim==0:C.write(A.tobytes())
				else:
					for E in range(0,len(A),8):C.write(np.ascontiguousarray(A[E:E+8]).tobytes())
	D.replace(B)
def export_result(folder,final,source,base):
	R='<f4';Q='inf';J=source;F=folder;C=base;B=final;G,K=J.shape[:2];L=F/'delta_linear.npz';M=F/'delta_linear.building.npz';D=[float(Q),-float(Q)];H=0
	with zipfile.ZipFile(M,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=_B)as S:
		with S.open('delta_linear.npy','w',force_zip64=_B)as N:
			np.lib.format.write_array_header_2_0(N,{'descr':R,_O:_D,_K:(G,K,3)})
			for A in range(0,G,8):
				O=C.srgb_to_linear(J[A:A+8]);E=C.srgb_to_linear(B[A:A+8])-O
				if not np.all(np.isfinite(E)):raise ValueError('Non-finite Delta')
				D[0]=min(D[0],float(E.min()));D[1]=max(D[1],float(E.max()));T=C.linear_to_srgb(O+E,B.dtype).astype(np.int32);U=np.max(np.abs(T-B[A:A+8].astype(np.int32)));H=max(H,int(U));N.write(E.astype(R,copy=_D).tobytes())
	if H:raise ValueError('Delta reconstruction failed')
	M.replace(L);I=max(1,math.ceil(max(G,K)/900));V=C.srgb_to_linear(B[::I,::I])-C.srgb_to_linear(J[::I,::I]);Image.fromarray(np.clip(np.rint(128+127*V),0,255).astype(np.uint8)).save(F/'delta-preview.png');P={'file':L.name,'key':'delta_linear',_K:[G,K,3],'dtype':'float32','space':'linear sRGB','definition':'decode(delivered final)-decode(original sRGB)','rgb_bit_depth':np.iinfo(B.dtype).bits,'range':D,'max_reconstruction_code_error':H,'lossless_compression':_B,'preview':'128 neutral; round(128+127*delta); integer stride; not an alpha layer'};write_json(F/'delta.json',P);return P
def blur(a,sigma):return cv2.GaussianBlur(a,(0,0),sigma,borderType=cv2.BORDER_REFLECT_101)
def recursive_regularize(field,guide):
	D=guide;A=np.asarray(field,np.float32).copy();D=np.asarray(D,np.float32);I=1+POLICY[_E]/POLICY[_G]*np.abs(np.diff(D,axis=1));J=1+POLICY[_E]/POLICY[_G]*np.abs(np.diff(D,axis=0));E=POLICY[_M]
	for K in range(E):
		F=POLICY[_E]*math.sqrt(3)*2**(E-K-1)/math.sqrt(4**E-1);G=np.exp(-math.sqrt(2)/F*I).astype(np.float32);H=np.exp(-math.sqrt(2)/F*J).astype(np.float32)
		for B in range(1,A.shape[1]):A[:,B]+=G[:,B-1,_A]*(A[:,B-1]-A[:,B])
		for B in range(A.shape[1]-2,-1,-1):A[:,B]+=G[:,B,_A]*(A[:,B+1]-A[:,B])
		for C in range(1,A.shape[0]):A[C]+=H[C-1,:,_A]*(A[C-1]-A[C])
		for C in range(A.shape[0]-2,-1,-1):A[C]+=H[C,:,_A]*(A[C+1]-A[C])
	return A
def energy_ratio(low,ref,sigma):A=sigma;return np.clip(np.log2((blur(ref,A)+.001)/(blur(low,A)+.001)),-3,3).astype(np.float32)
def structure_confidence(low,ref):A=np.log2(low@old.LUMA+.001).astype(np.float32);B=np.log2(ref@old.LUMA+.001).astype(np.float32);E=blur(A,_C);F=blur(B,_C);C=cv2.Sobel(E,cv2.CV_32F,1,0,ksize=3,scale=.125);A=cv2.Sobel(E,cv2.CV_32F,0,1,ksize=3,scale=.125);D=cv2.Sobel(F,cv2.CV_32F,1,0,ksize=3,scale=.125);B=cv2.Sobel(F,cv2.CV_32F,0,1,ksize=3,scale=.125);G=blur(C*C+A*A,3.);H=blur(D*D+B*B,3.);I=blur(C*D+A*B,3.)/np.maximum(np.sqrt(G*H),1e-06);J=np.clip((I-.25)/.4,0,1);J*=np.clip(np.minimum(G,H)/.002,0,1);return J.astype(np.float32),I.astype(np.float32)
def make_models(low,ref,light):F=ref;B=low;N,O=B.shape[:2];P=math.ceil(N/2),math.ceil(O/2),3;A=light.reshape(P);G=blur(np.log2(B@old.LUMA+.001).astype(np.float32),3.)[::2,::2];J=recursive_regularize(A,G);Q=energy_ratio(B,F,8.)[::2,::2];C,R=structure_confidence(B,F);C=C[::2,::2];K=np.log2(B[::2,::2]+.001);D=K-blur(K,_C);H=A-blur(A,_C);L=blur(np.mean(D*D,axis=2),4.);S=blur(np.mean(H*H,axis=2),4.);M=blur(np.mean(D*H,axis=2),4.);T=M/np.maximum(np.sqrt(L*S),1e-06);U=np.clip(M/np.maximum(L,1e-05),-.8,.0);E=np.clip((-T-.15)/.5,0,1);V=np.clip(A-(E*U)[:,:,_A]*D,-3,3);I=old.median(np.stack([energy_ratio(B,F,A)[::2,::2]for A in(4.,8.,16.)]),0);I=recursive_regularize(I,G);W=np.clip(A-J,-.25,.25);X=np.clip(I+C[:,:,_A]*W,-3,3);Y={'R08':A.reshape(-1,3),_L:A.reshape(-1,3),_F:Q.reshape(-1,3),'F03':V.reshape(-1,3),'F05':J.reshape(-1,3),'F06':X.reshape(-1,3),_P:C.ravel()};Z={'mean_structure_confidence':float(C.mean()),'fraction_confidence_above_half':float(np.mean(C>.5)),'negative_texture_correction_mean_weight':float(E.mean()),'fraction_negative_texture_correction_active':float(np.mean(E>0)),'source_reference_NCC':R,'guide':G,'anti_correction_weight':E};return Y,Z
def query_pixels(codes,a,rh,rw,y,stop,color_tree,space_tree):C=codes;A=stop;E,B=C.shape[:2];F=np.tile((np.arange(B,dtype=np.float32)+.5)*rw/B-.5,A-y);G=np.repeat((np.arange(y,A,dtype=np.float32)+.5)*rh/E-.5,B);D=np.column_stack((F/4.,G/4.,C[y:A].reshape(-1,3).astype(np.float32)/19.125));H,I=color_tree.query(D,k=9,workers=2);H,J=space_tree.query(D[:,:2],k=9,workers=2);return I,J
def evaluate_gain(method,fields,color,space):
	E=color;C=space;B=method;A=fields
	if B==_L:D=old.median(A[_L][C],1)
	elif B==_F:D=old.median(A[_F][C],1)
	elif B=='F04':F=old.median(A[_P][C],1)[:,_A];D=F*old.median(A['R08'][E],1)+(1-F)*old.median(A[_F][C],1)
	else:D=old.median(A[B][E],1)
	return np.clip(D,-3,3)
