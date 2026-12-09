z='store_true'
y='场景记录.json'
x='image'
w=range
k='id'
j='深度预览.png'
i='深度16.png'
h='法线.png'
g=False
c=int
f=dict
a=enumerate
b='打光台.html'
Y=ValueError
X=round
T=min
H=len
N=float
K='utf8'
J=print
G=max
F=None
D=True
import argparse as A0,base64,hashlib,io,json as W,math as I,os
from pathlib import Path as S
from uuid import uuid4
import shutil,numpy as A,sys
sys.path.insert(0,str(S(__file__).resolve().parent))
from research_models import network as l,provider as s
from PIL import Image as C,ImageOps as A4,ImageCms as t
d=S(__file__).resolve().parents[1]
e=W.loads((d/'scripts/lights.json').read_text(encoding=K))
from contextlib import contextmanager as m
import ctypes as L
from ctypes import wintypes as O
@m
def A5(parent):
	A=parent/('.light-work-'+uuid4().hex);A.mkdir()
	try:yield A
	finally:shutil.rmtree(A)
@m
def A6():
	A=L.WinDLL('kernel32',use_last_error=D);A.CreateMutexW.argtypes=[L.c_void_p,O.BOOL,O.LPCWSTR];A.CreateMutexW.restype=O.HANDLE;A.WaitForSingleObject.argtypes=[O.HANDLE,O.DWORD];A.ReleaseMutex.argtypes=A.CloseHandle.argtypes=[O.HANDLE];B=A.CreateMutexW(F,g,'PhotoLightStudioInferenceSlot')
	if not B:raise L.WinError(L.get_last_error())
	try:
		if A.WaitForSingleObject(B,4294967295)not in(0,128):raise L.WinError(L.get_last_error())
		try:yield
		finally:A.ReleaseMutex(B)
	finally:A.CloseHandle(B)
def n(rgb):B=A.asarray(rgb,A.float32)/255;B=(B-A.array([.485,.456,.406],A.float32))/A.array([.229,.224,.225],A.float32);return A.ascontiguousarray(B.transpose(2,0,1)[F])
def A7(im,focal,threads,max_side):
	E,L=im.size;Q=T(1,max_side/G(E,L),I.sqrt(6000000/(E*L)));H,J=G(1,X(E*Q)),G(1,X(L*Q));M=A.asarray(im.resize((H,J),C.Resampling.LANCZOS));V=A.pad(M,((0,-J%32),(0,-H%32),(0,0)),mode='edge');O=l('depth-pro-2-s',threads).run(F,{x:n(V)})[0][0,0,:J,:H];K=A.isfinite(O)&(O>0)
	if not K.any():raise Y('Depth Pro returned no positive depth')
	D=A.log(focal/E/O[K]);R,P=N(D.min()),N(D.max());B=A.zeros((J,H),A.uint16);B[K]=1+A.rint(65534*((P-D)/G(1e-08,P-R)).clip(0,1)).astype(A.uint16);M,S=A.percentile(D,[2,98]);U=A.zeros(B.shape,A.uint8);U[K]=12+A.rint(243*((S-D)/G(1e-08,S-M)).clip(0,1)).astype(A.uint8);W=A.stack((B>>8,B&255,A.zeros_like(B)),axis=-1).astype(A.uint8);return C.fromarray(W),C.fromarray(U),C.fromarray(B),[R,P]
def o(length,tile):
	B=length;A=tile
	if B<=A:return[0]
	C=I.ceil((B-A)/(A-T(512,A//3)))+1;return[X((B-A)*D/(C-1))for D in w(C)]
def p(n,offsets,i):
	C=offsets;D=A.ones(n,A.float32)
	if i:B=C[i-1]+n-C[i];D[:B]*=A.sin((A.arange(B)+.5)*I.pi/(2*B))**2
	if i+1<H(C):B=C[i]+n-C[i+1];D[-B:]*=A.cos((A.arange(B)+.5)*I.pi/(2*B))**2
	return D
def A8(im,focal,threads,temp,tile):
	b='normal.f32';U=focal;J,E=im.size;G,I=T(tile,J),T(tile,E);N,O=o(J,G),o(E,I);P=A.memmap(temp/b,mode='w+',shape=(E,J,3),dtype=A.float32);c=l('dsine',threads)
	for(d,B)in a(O):
		e=p(I,O,d)
		for(f,K)in a(N):
			V,W=-G%32,-I%32;L,M=V//2,W//2;Q=A.asarray(im.crop((K,B,K+G,B+I)));Q=A.pad(Q,((M,W-M),(L,V-L),(0,0)));g=A.array([[[U,0,(J-1)/2-K+L],[0,U,(E-1)/2-B+M],[0,0,1]]],A.float32);X=c.run(F,{x:n(Q),'intrinsics':g})[0][0,:,M:M+I,L:L+G].transpose(1,2,0);R=A.linalg.norm(X,axis=2,keepdims=D)
			if not A.isfinite(R).all()or R.min()<.5:raise Y('DSINE returned invalid normals')
			P[B:B+I,K:K+G]+=X/R*e[:,F,F]*p(G,N,f)[F,:,F]
	Z=A.empty((E,J,3),A.uint8)
	for B in w(0,E,160):S=P[B:B+160];Z[B:B+160]=A.rint((A.clip(S/A.maximum(A.linalg.norm(S,axis=-1,keepdims=D),1e-08),-1,1)+1)*127.5)
	del S,P;(temp/b).unlink();return C.fromarray(Z),[H(N),H(O)]
def M(im):A=io.BytesIO();im.save(A,'PNG',compress_level=2);return'data:image/png;base64,'+base64.b64encode(A.getvalue()).decode('ascii')
def A9(root,key):
	E='depth_size'
	for B in root.rglob(y):
		try:
			A=W.loads(B.read_text(encoding=K))
			if A.get('provider')!=s()or A.get('geometry_schema')!=1 or tuple(A.get(B)for B in('sha256','focal_px','depth_side','normal_tile_size'))!=key:continue
			for(F,G)in[(h,A['original_size']),(i,A[E]),(j,A[E])]:
				with C.open(B.parent/F)as D:
					if list(D.size)!=G:raise Y('geometry dimensions')
					D.verify()
			return B.parent,A
		except(OSError,Y,KeyError):continue
def A1(args):
	A3='-补光.png';B=args;H=B.photo.resolve();U=(B.out or H.with_name(H.stem+'-打光台')).resolve()
	with C.open(H)as l:u=l.getexif();m=u.get_ifd(34665).get(41989)or u.get(41989);v=l.info.get('icc_profile');L=A4.exif_transpose(l).convert('RGB')
	if v:L=t.profileToProfile(L,io.BytesIO(v),t.createProfile('sRGB'))
	O,P=L.size;Q=B.focal_px or(N(m)*I.hypot(O,P)/I.hypot(36,24)if m and N(m)>0 else G(O,P)/(2*I.tan(I.pi/6)));U.parent.mkdir(parents=D,exist_ok=D)
	with A5(U.parent)as AA:
		E=S(AA);w=hashlib.sha256(H.read_bytes()).hexdigest();AB=w,Q,B.depth_side,B.tile;n=A9(B.reuse_geometry,AB)if B.reuse_geometry else F
		if n:
			o,x=n
			with C.open(o/h)as Z:V=Z.copy()
			with C.open(o/i)as Z:a=Z.copy()
			with C.open(o/j)as Z:p=Z.copy()
			q=A.asarray(a,dtype=A.uint16);r=C.fromarray(A.stack((q>>8,q&255,A.zeros_like(q)),axis=-1).astype(A.uint8));c=x['depth_log_bounds'];z=x['normal_tiles'];J('复用这张原片的深度和法线',flush=D)
		else:
			J('等待模型运行位置',flush=D)
			with A6():J('1/3  Depth Pro 2-S',flush=D);r,p,a,c=A7(L,Q,B.threads,B.depth_side);J('2/3  DSINE',flush=D);V,z=A8(L,Q,B.threads,E,B.tile)
		R=F;J('3/3  原尺寸资源和三维打光台',flush=D)
		if B.png:from direct_png import render;AC=next(A for A in e if A[k]==B.preset);J('正在合成原尺寸 PNG',flush=D);render(L,V,a,c,Q,B.aim,AC['lights'],E/(H.stem+A3))
		else:A0=T(1,1200/G(O,P));R=G(1,X(O*A0)),G(1,X(P*A0));AD=f(format='flash-photo-studio-1',title=H.stem,wh=list(R),K=[[Q/O,0,.5],[0,Q/P,.5],[0,0,1]],bounds=c,aim=B.aim,preset=[A[k]for A in e].index(B.preset),nativeSize=[O,P],photo=M(L.resize(R,C.Resampling.LANCZOS)),normal=M(V.resize(R,C.Resampling.NEAREST)),depth=M(r.resize(R,C.Resampling.NEAREST)),display=M(p.resize(R,C.Resampling.LANCZOS)));AE=f(photo=M(L),normal=M(V),depth=M(r));(E/'native.js').write_text('window.nativeLightSources='+W.dumps(AE,separators=(',',':'))+';',encoding=K);AF=(d/b).read_text(encoding=K);AG=W.dumps(AD,ensure_ascii=g,separators=(',',':')).replace('<','\\u003c');(E/b).write_text(AF.replace('id="photo-scene">null</script>','id="photo-scene">'+AG+'</script>',1),encoding=K)
		V.save(E/h);a.save(E/i);p.save(E/j);AH=f(source=H.name,sha256=w,geometry_schema=1,focal_px=Q,depth_log_bounds=c,depth_side=B.depth_side,normal_tile_size=B.tile,geometry_reused=bool(n),original_size=[O,P],preview_size=R,depth_size=a.size,normal_size=V.size,normal_tiles=z,depth='Depth Pro 2-S',normal='DSINE',provider=s(),preset=B.preset,aim=B.aim);(E/y).write_text(W.dumps(AH,ensure_ascii=g,indent=2),encoding=K)
		if any(A.resolve()==H for A in(U/A.name for A in E.iterdir())):raise Y('Choose a different output folder')
		U.mkdir(exist_ok=D)
		for A1 in E.iterdir():os.replace(A1,U/A1.name)
	A2=U/(H.stem+A3 if B.png else b);J(A2,flush=D);return A2
if __name__=='__main__':
	B=A0.ArgumentParser(description='Flash Photo Studio');B.add_argument('photo',type=S,nargs='+');B.add_argument('--out',type=S);B.add_argument('--preset',choices=[A[k]for A in e],default='cyan-hard');B.add_argument('--aim',type=N,nargs=2,default=[.5,.5],metavar=('X','Y'));B.add_argument('--threads',type=c,default=T(6,os.cpu_count()or 1));B.add_argument('--focal-px',type=N);B.add_argument('--open',action=z);B.add_argument('--png',action=z,help='deliver a native-size PNG directly');B.add_argument('--depth-side',type=c,default=1536,help='maximum depth input long edge');B.add_argument('--tile',type=c,default=1024,help='native normal tile side');B.add_argument('--reuse-geometry',type=S,help='directory with matching completed scene records');E=B.parse_args()
	if E.depth_side<32 or E.tile<64:B.error('Image and tile sizes must be positive and usable.')
	if E.threads<1 or not all(0<=A<=1 for A in E.aim)or E.focal_px is not F and not 0<E.focal_px<N('inf'):B.error('Invalid camera or threading parameters')
	import copy,html;from urllib.parse import quote;P=E.photo
	if H({A.stem.casefold()for A in P})!=H(P):B.error('Use photos with distinct names.')
	Q=E.out or P[0].parent/'打光结果';R=[]
	for U in P:Z=copy.copy(E);Z.photo=U;Z.out=Q/U.stem if H(P)>1 else Q;R.append(A1(Z))
	V=R[0]
	if not E.png and H(R)>1:
		q=[];r=[]
		for(u,(A2,U))in a(zip(R,P)):v=html.escape(U.stem,quote=D);A3=quote(A2.relative_to(Q.resolve()).as_posix());AA=''if u==0 else' hidden';q.append(f'<option value="{u}">{v}</option>');r.append(f'<iframe src="{A3}"{AA} title="{v} 打光台"></iframe>')
		AB=(d/'scripts/album.template.html').read_text(encoding=K);V=Q/b;V.write_text(AB.replace('<option value="_initial_"></option>',''.join(q)).replace('<template id="album-pages"></template>',''.join(r)),encoding=K);J(V,flush=D)
	if E.open:os.startfile(V)
