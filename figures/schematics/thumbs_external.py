import numpy as np, sys
from PIL import Image
d=sys.argv[1]; out=sys.argv[2]
E=np.load(d+'/ext_dup_pairs_img.npy')
def bodycrop(a,thr=40,pad=4):
    m=a>thr; ys,xs=np.where(m)
    y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
    s=max(y1-y0,x1-x0)+2*pad; cy,cx=(y0+y1)//2,(x0+x1)//2
    return Image.fromarray(a).crop((cx-s//2,cy-s//2,cx+s//2,cy+s//2))
for j in range(2): bodycrop(E[0,j]).convert('RGB').resize((600,600),Image.LANCZOS).save(f'{out}/ext0_{j}.png')
