import numpy as np, sys
from PIL import Image, ImageDraw
d=sys.argv[1]; out=sys.argv[2]
D=np.load(d+'/dup_pairs_img.npy')
def bodycrop(a,thr=40,pad=4):
    m=a>thr; ys,xs=np.where(m)
    y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
    s=max(y1-y0,x1-x0)+2*pad; cy,cx=(y0+y1)//2,(x0+x1)//2
    return Image.fromarray(a).crop((cx-s//2,cy-s//2,cx+s//2,cy+s//2))
for j in range(2): bodycrop(D[0,j]).convert('RGB').resize((600,600),Image.LANCZOS).save(f'{out}/dup0_{j}.png')
# slice stack
fs=[f'{out}/ct_stone_{i}.png' for i in (3,0,1)]
W=600; off=60; c=Image.new('RGBA',(W+2*off+12,W+2*off+12),(0,0,0,0))
for k,f in enumerate(fs):
    im=Image.open(f).convert('RGB'); fr=Image.new('RGB',(W+12,W+12),(255,255,255)); fr.paste(im,(6,6))
    c.paste(fr,(2*off-k*off,k*off))
c.save(f'{out}/ct_stack.png')
