import numpy as np, sys, csv
from PIL import Image, ImageDraw
d=sys.argv[1]; out=sys.argv[2]
B=np.load(d+'/gradcam_base.npy').astype(np.float32); Sal=np.load(d+'/gradcam_sal.npy').astype(np.float32)
S=np.load(d+'/samples_img.npy'); D=np.load(d+'/dup_pairs_img.npy')
def g(a): return Image.fromarray(a.astype(np.uint8)).convert('RGB')
def bodycrop(a,thr=40,pad=6):
    m=a>thr; ys,xs=np.where(m)
    y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max()
    s=max(y1-y0,x1-x0)+2*pad; cy,cx=(y0+y1)//2,(x0+x1)//2
    im=Image.fromarray(a); return im.crop((cx-s//2,cy-s//2,cx+s//2,cy+s//2))
SZ=600
for i in range(4): g(B[i]*255).resize((SZ,SZ),Image.LANCZOS).save(f'{out}/ct_stone_{i}.png')
for i in [4,5,6,7]: bodycrop(S[i]).convert('RGB').resize((SZ,SZ),Image.LANCZOS).save(f'{out}/ct_normal_{i}.png')
# heat overlay
def heat(v):
    v=np.clip(v,0,1)
    r=np.clip(1.5-np.abs(4*v-3),0,1); gg=np.clip(1.5-np.abs(4*v-2),0,1); b=np.clip(1.5-np.abs(4*v-1),0,1)
    return np.stack([r,gg,b],-1)
boxes=list(csv.DictReader(open(d+'/gradcam_boxes.csv')))
for i in range(4):
    base=np.repeat(B[i][...,None],3,-1); s=Sal[i]
    a=(np.clip((s-0.25)/0.75,0,1)*0.6)[...,None]
    im=Image.fromarray(((base*(1-a)+heat(s)*a)*255).astype(np.uint8)).resize((SZ,SZ),Image.LANCZOS)
    dr=ImageDraw.Draw(im); k=SZ/384
    for bx in boxes:
        if int(bx['panel'])==i:
            x0,y0,x1,y1=[float(bx[c])*k for c in ('x0','y0','x1','y1')]
            dr.rectangle([x0-4,y0-4,x1+4,y1+4],outline=(0,255,120),width=4)
    im.save(f'{out}/ct_gradcam_{i}.png')
for j in range(2): g(D[0,j]).resize((SZ,SZ),Image.LANCZOS).save(f'{out}/dup0_{j}.png')
