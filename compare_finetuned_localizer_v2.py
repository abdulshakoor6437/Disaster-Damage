import json,re,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from building_detector import XView2Localizer
records=json.loads(Path('outputs/val_split.json').read_text(encoding='utf-8')); by_event={}
for r in records: by_event.setdefault(r['event'],[]).append(r)
chosen=[items[0] for _,items in sorted(by_event.items())]
model=XView2Localizer('detector_weights/xview2_localization_finetuned_v2.npz','detector_weights/xview2_mean.npy')
def pts(w):
 g=re.findall(r'\(([^()]*)\)',w); s=g[0] if g else w
 return [(float(x),float(y)) for x,y in re.findall(r'(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)',s)]
def mk(p,size):
 m=np.zeros((size[1],size[0]),np.uint8); q=np.rint(p).astype(np.int32).reshape((-1,1,2));
 if len(q)>=3: cv2.fillPoly(m,[q],1)
 return m
def bb(p):
 x=[z[0] for z in p];y=[z[1] for z in p];return min(x),min(y),max(x),max(y)
npred=ngt=nmatch=0; match_iou=[]; seconds=0; per=[]
for rec in chosen:
 scene=rec['id']; postlabel=Path(rec['label']); prelabel=postlabel.with_name(scene+'_pre_disaster.json')
 ann=json.loads(prelabel.read_text(encoding='utf-8')); gt=[pts(f['wkt']) for f in ann['features']['xy'] if isinstance(f.get('wkt'),str)]
 image=np.asarray(Image.open(rec['pre']).convert('RGB')); t=time.perf_counter(); pred=model.detect(image); dt=time.perf_counter()-t; seconds+=dt
 pm=[mk(p,image.shape[1::-1]) for p in pred]; gm=[mk(p,image.shape[1::-1]) for p in gt]; pb=[bb(p) for p in pred]; gb=[bb(p) for p in gt]
 ious=np.zeros((len(pred),len(gt)),np.float32)
 for i,(a,ma) in enumerate(zip(pb,pm)):
  for j,(b,mb) in enumerate(zip(gb,gm)):
   if min(a[2],b[2])<=max(a[0],b[0]) or min(a[3],b[3])<=max(a[1],b[1]): continue
   inter=np.count_nonzero((ma!=0)&(mb!=0))
   if inter:
    union=np.count_nonzero((ma!=0)|(mb!=0)); ious[i,j]=inter/union if union else 0
 if ious.size:
  rr,cc=linear_sum_assignment(-ious); good=[float(ious[i,j]) for i,j in zip(rr,cc) if ious[i,j]>=.5]
 else: good=[]
 npred+=len(pred); ngt+=len(gt); nmatch+=len(good); match_iou.extend(good); per.append((scene,len(gt),len(pred),len(good),round(dt,2)))
 print(scene,'gt',len(gt),'pred',len(pred),'match',len(good),'seconds',round(dt,2),flush=True)
p=nmatch/npred if npred else 0;r=nmatch/ngt if ngt else 0
summary={'checkpoint':'xview2_localization_finetuned_v2.npz','scenes':per,'threshold_iou':.5,'ground_truth':ngt,'predicted':npred,'matched':nmatch,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0,'mean_matched_iou':float(np.mean(match_iou)) if match_iou else 0,'total_seconds':round(seconds,2)}
Path('detector_weights/xview2_localization_finetune_v2_validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2),flush=True)

