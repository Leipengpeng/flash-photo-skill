_C='PNG'
_B=False
_A=None
from pathlib import Path
import struct,tempfile,zlib,cv2,numpy as np
from PIL import Image,ImageCms
_PNG_MAGIC=b'\x89PNG\r\n\x1a\n'
_SRGB_CHROMATICITY=.3127,.329,.64,.33,.3,.6,.15,.06
_SRGB_CICP=b'\x01\r\x00\x01'
_SRGB_ICC=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
def _icc_tags(profile):
	A=profile
	if len(A)<132 or A[16:24]!=b'RGB XYZ 'or A[36:40]!=b'acsp':raise ValueError('Expected an RGB-to-XYZ ICC profile')
	F,=struct.unpack_from('>I',A,128);C=132+F*12
	if C>len(A):raise ValueError('Invalid ICC tag table')
	D={}
	for(G,B,E)in struct.iter_unpack('>4sII',A[132:C]):
		if B<C or B+E>len(A):raise ValueError('Invalid ICC tag bounds')
		D[G]=A[B:B+E]
	return D
def _canonical_srgb(profile):
	try:A=_icc_tags(profile);C=_icc_tags(_SRGB_ICC);B=b'rXYZ',b'gXYZ',b'bXYZ',b'rTRC',b'gTRC',b'bTRC';return all(A[B]==C[B]for B in B)and not any(A[:3]in(b'A2B',b'B2A',b'D2B',b'B2D')for A in A)
	except(KeyError,ValueError,struct.error):return _B
def _convert_icc(pixels,profile):
	H='rgb';B=profile;A=pixels
	if _canonical_srgb(B):return A,'16-bit sRGB ICC; native codes retained'
	E=B[16:20]
	if E==b'RGB ':F,G=A,H
	elif E==b'GRAY'and np.array_equal(A[:,:,0],A[:,:,1])and np.array_equal(A[:,:,0],A[:,:,2]):F,G=np.ascontiguousarray(A[:,:,0]),'gray'
	else:raise ValueError('Export the 16-bit image as RGB with an sRGB ICC profile')
	try:from imagecodecs import CMS,cms_transform as I
	except ImportError as C:raise ValueError('16-bit ICC conversion needs imagecodecs; install it or export 16-bit sRGB')from C
	try:D=I(F,B,_SRGB_ICC,colorspace=G,outcolorspace=H,outdtype='uint16',intent=CMS.INTENT.RELATIVE_COLORIMETRIC)
	except(RuntimeError,TypeError,ValueError)as C:raise ValueError('Unable to convert the embedded ICC profile at 16 bits; export 16-bit sRGB')from C
	if D.dtype!=np.uint16 or D.shape!=A.shape:raise ValueError('ICC conversion did not preserve 16-bit RGB')
	return D,'ICC converted to sRGB at 16 bits'
def _png_header(path):
	with path.open('rb')as B:A=B.read(29)
	if len(A)!=29 or A[:8]!=_PNG_MAGIC or A[12:16]!=b'IHDR':raise ValueError('Invalid PNG header')
	return A[24],A[25]
def _png_cicp(path):
	with path.open('rb')as A:
		A.seek(8)
		while(B:=A.read(8)):
			if len(B)!=8:break
			C,D=struct.unpack('>I4s',B)
			if D in(b'IDAT',b'IEND'):break
			if D==b'cICP':
				if C!=4:raise ValueError('Invalid PNG cICP chunk')
				return A.read(4)
			A.seek(C+4,1)
def _orient(pixels,orientation):
	B=orientation;A=pixels
	if B==2:A=A[:,::-1]
	elif B==3:A=A[::-1,::-1]
	elif B==4:A=A[::-1]
	elif B==5:A=A.swapaxes(0,1)
	elif B==6:A=np.rot90(A,k=3,axes=(0,1))
	elif B==7:A=A.swapaxes(0,1)[::-1,::-1]
	elif B==8:A=np.rot90(A,axes=(0,1))
	return np.ascontiguousarray(A,dtype=np.uint16)
def _png_pixels(path,image,color_type):
	C=color_type;B=image
	if getattr(B,'n_frames',1)!=1:raise ValueError('Use a single-frame 16-bit PNG for native fusion')
	if'transparency'in B.info:raise ValueError('16-bit PNG uses a transparency key; flatten it before native fusion')
	A=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
	if A is _A or A.dtype!=np.uint16:raise ValueError('Failed to read the 16-bit PNG at native precision')
	if C in(4,6):
		if A.ndim!=3 or A.shape[2]!=4 or np.any(A[:,:,3]!=65535):raise ValueError('Native fusion requires an opaque 16-bit PNG')
		A=A[:,:,:3]
	if A.ndim==3 and A.shape[2]==3:return A[:,:,::-1]
	if A.ndim==2 and C==0:return np.repeat(A[:,:,_A],3,axis=2)
	raise ValueError('Unsupported 16-bit PNG channels')
def _tiff_pixels(path):
	G='MINISWHITE';F='RGB'
	try:import tifffile as H
	except ImportError as D:raise ValueError('16-bit TIFF decoding requires tifffile; install requirements-native.txt')from D
	with H.TiffFile(path)as E:
		if len(E.pages)!=1:raise ValueError('Use a single-page 16-bit TIFF for native fusion')
		B=E.pages[0]
		if B.dtype!=np.uint16 or B.bitspersample!=16:raise ValueError('Native fusion supports unsigned 16-bit TIFF samples')
		if B.photometric.name not in(F,'MINISBLACK',G):raise ValueError('Export the 16-bit TIFF as sRGB RGB or grayscale')
		try:A=B.asarray()
		except(ValueError,NotImplementedError)as D:raise ValueError('This 16-bit TIFF encoding could not be decoded; install imagecodecs or save as 16-bit sRGB PNG or uncompressed TIFF')from D
		if B.axes=='SYX':A=np.moveaxis(A,0,-1)
		elif B.axes not in('YX','YXS'):raise ValueError('Unsupported 16-bit TIFF channel layout')
		C=3 if B.photometric.name==F else 1
		if A.ndim==2:A=A[:,:,_A]
		if A.shape[2]==C+1:
			if tuple(B.extrasamples)not in((1,),(2,))or np.any(A[:,:,-1]!=65535):raise ValueError('Native fusion requires an opaque 16-bit TIFF')
			A=A[:,:,:C]
		if A.shape[2]!=C:raise ValueError('Unsupported 16-bit TIFF channels')
		if C==1:
			if B.photometric.name==G:A=65535-A
			A=np.repeat(A,3,axis=2)
		return A
def _normalize_color(path,image,pixels):
	H='Convert this 16-bit PNG to sRGB at 16 bits before native fusion';C=pixels;A=image;B=A.info.get('icc_profile')
	if A.format==_C:
		D=_png_cicp(path)
		if D is not _A and D!=_SRGB_CICP:raise ValueError(H)
		E='srgb'in A.info or D==_SRGB_CICP
		if not B and not E:
			F=A.info.get('gamma');G=A.info.get('chromaticity')
			if F is not _A and abs(F-.45455)>5e-05 or G is not _A and not np.allclose(G,_SRGB_CHROMATICITY,atol=5e-05,rtol=0):raise ValueError(H)
	else:
		E=_B
		if not B and any(B in A.tag_v2 for B in(301,318,319)):raise ValueError('Export this TIFF with an embedded sRGB profile at 16 bits')
	if B:return _convert_icc(C,B)
	if E:return C,'16-bit PNG declared sRGB'
	return C,'16-bit unprofiled RGB assumed sRGB'
def load_high_bit_rgb(path,image,orientation):
	F='TIFF';B=path;A=image;B=Path(B)
	if A.format==_C:
		C,G=_png_header(B)
		if C<16:return
		D=_png_pixels(B,A,G)
	elif A.format==F:
		C=A.tag_v2.get(258,(8,))
		if max((C,)if isinstance(C,int)else C)<=8:return
		D=_tiff_pixels(B)
	elif A.mode in('I','F')or A.mode.startswith('I;16'):raise ValueError('Export high-bit inputs as unsigned 16-bit sRGB PNG or TIFF')
	else:return
	E=A.height,A.width
	if A.format==F:E=A.tag_v2.get(257,A.height),A.tag_v2.get(256,A.width)
	if D.shape[:2]!=E:raise ValueError('Decoded 16-bit dimensions differ from the image header')
	return _normalize_color(B,A,_orient(D,orientation))
def _png_chunk(kind,payload):A=payload;B=zlib.crc32(A,zlib.crc32(kind));return struct.pack('>I',len(A))+kind+A+struct.pack('>I',B)
def save_rgb_png(path,codes,srgb_icc):
	G='.png';F=srgb_icc;B=path;A=codes
	if A.dtype==np.uint8:Image.fromarray(A).save(B,format=_C,icc_profile=F,compress_level=3);return
	if A.dtype!=np.uint16 or A.ndim!=3 or A.shape[2]!=3:raise ValueError('Expected an 8- or 16-bit RGB image')
	H,D=cv2.imencode(G,A[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
	if not H or tuple(D[24:26])!=(16,2):raise ValueError('Failed to encode a 16-bit RGB PNG')
	I=_png_chunk(b'iCCP',b'sRGB\x00\x00'+zlib.compress(F));B=Path(B)
	with tempfile.NamedTemporaryFile(dir=B.parent,suffix=G,delete=_B)as C:E=Path(C.name)
	try:
		with E.open('wb')as C:C.write(memoryview(D)[:33]);C.write(I);C.write(memoryview(D)[33:])
		E.replace(B)
	finally:E.unlink(missing_ok=True)
