"""Accuracy evaluation of the full-INT8 yolo26n 640x480 against the teacher labels.

Runs every mosaic crop through the model (NCHW letterbox), parses the raw-anchor
output with production's class/size gates and per-class host NMS (IoU 0.45),
and reports recall/precision per class group against teacher_yolo26x.json.
Also writes e17_int8_detections.jsonl for downstream FP analysis.
Usage: python -I tools/yolo/eval_int8.py
"""
import json, os, sys, time
import numpy as np
import cv2
from ai_edge_litert.interpreter import Interpreter

ROOT='/Users/usuario/Proyectos/BYD/overdrive'
sys.path.insert(0, ROOT+'/worktrees/yolo-input-size/tools/yolo')
import detector as d
import compare as c

CROPS=ROOT+'/data/yolo/crops'
TRUTH=ROOT+'/data/yolo/reports/teacher_yolo26x.json'
MODEL=ROOT+'/data/yolo/export/yolo26n_int8.tflite'  # full-INT8 640x480 NCHW
CONF=0.25; MIN_REL_H=0.08; IOU_NMS=0.45; IOU_MATCH=0.5

interp=Interpreter(model_path=MODEL); interp.allocate_tensors()
inp=interp.get_input_details()[0]; out=interp.get_output_details()[0]
print('input', inp['shape'], 'output', out['shape'], flush=True)
IN_H, IN_W = int(inp['shape'][2]), int(inp['shape'][3])

def nms(boxes, iou_thr):
    # boxes: list of [x,y,w,h,conf,cls]; per-class NMS like production host NMS
    keep=[]
    for cls in sorted({int(b[5]) for b in boxes}):
        group=sorted([b for b in boxes if int(b[5])==cls], key=lambda b:-b[4])
        for b in group:
            x,y,w,h=b[:4]
            ok=True
            for k in keep:
                if int(k[5])!=cls: continue
                ix1=max(x,k[0]); iy1=max(y,k[1]); ix2=min(x+w,k[0]+k[2]); iy2=min(y+h,k[1]+k[3])
                inter=max(0,ix2-ix1)*max(0,iy2-iy1)
                union=w*h+k[2]*k[3]-inter
                if union>0 and inter/union>iou_thr:
                    ok=False; break
            if ok: keep.append(b)
    return keep

def detect(rgb, quadrant):
    dew = d.dewarp_for_detector(rgb, quadrant)
    img = rgb if dew is None else dew
    h,w = img.shape[:2]
    geom = d.letterbox_geometry(w,h,IN_W,IN_H)
    canvas = np.full((IN_H,IN_W,3), d.LETTERBOX_PAD, dtype=np.uint8)
    resized = d._bilinear(img, geom.content_w, geom.content_h)
    px,py=int(geom.pad_x),int(geom.pad_y)
    canvas[py:py+geom.content_h, px:px+geom.content_w]=resized
    x = canvas.astype(np.float32)/255.0
    x = np.transpose(x,(2,0,1))[None]  # NCHW
    interp.set_tensor(inp['index'], x)
    interp.invoke()
    outv = interp.get_tensor(out['index'])[0]  # [84,N]
    n = outv.shape[1]
    boxes=[]
    for i in range(n):
        cls_scores = outv[4:,i]
        cls = int(np.argmax(cls_scores)); conf = float(cls_scores[cls])
        if conf < CONF: continue
        if cls not in (0,1,2,3,5,7): continue
        cx,cy,bw,bh = outv[:4,i]
        cxp,cyp,bwp,bhp = cx*IN_W, cy*IN_H, bw*IN_W, bh*IN_H
        # map to crop pixels (zero-pad geometry -> scale only)
        sx = w/geom.content_w; sy = h/geom.content_h
        x1 = max(0.0,(cxp-bwp/2-geom.pad_x)*sx); y1=max(0.0,(cyp-bhp/2-geom.pad_y)*sy)
        x2 = min(float(w),(cxp+bwp/2-geom.pad_x)*sx); y2=min(float(h),(cyp+bhp/2-geom.pad_y)*sy)
        bw2 = max(0.0,x2-x1); bh2=max(0.0,y2-y1)
        if not d.passes_size_gate(cls, bw2, bh2, w, h, MIN_REL_H): continue
        boxes.append([x1,y1,bw2,bh2,conf,cls])
    kept = nms(boxes, IOU_NMS)
    kept = sorted(kept, key=lambda b:-b[4])[:50]
    return [d.Detection(int(b[5]), float(b[4]), int(b[0]), int(b[1]), int(round(b[2])), int(round(b[3]))) for b in kept]

with open(CROPS+'/index.json') as f: rows=json.load(f)['crops']
truth_boxes=json.load(open(TRUTH))['boxes']
gates = d.GateConfig(conf_threshold=CONF, min_relative_height=MIN_REL_H,
                     detect_person=True, detect_car=True, detect_bike=True, detect_animal=False)
wanted = d.wanted_class_mask(gates)
tally = {g: c.Tally() for g in ('person','vehicle','bike')}
started=time.time()
out_dump=open('/Users/usuario/Proyectos/BYD/overdrive/data/yolo/reports/e17_int8_detections.jsonl','w')
for idx,row in enumerate(rows,1):
    bgr=cv2.imread(os.path.join(CROPS,row['crop']), cv2.IMREAD_COLOR)
    rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    dets=detect(rgb,row['quadrant'])
    out_dump.write(json.dumps({'crop':row['crop'],'dets':[[x.class_id,x.confidence,x.x,x.y,x.w,x.h] for x in dets]})+'\n')
    truth=[d.Detection(cl,conf,x,y,wd,ht) for cl,conf,x,y,wd,ht in truth_boxes[row['crop']]
           if cl in wanted and d.passes_size_gate(cl,wd,ht,320,240,MIN_REL_H)]
    for group in ('person','vehicle','bike'):
        ref=[t for t in truth if d.class_group(t.class_id)==group]
        cand=[x for x in dets if d.class_group(x.class_id)==group]
        t=tally[group]
        t.ref+=len(ref); t.cand+=len(cand)
        pairs=c.match(ref,cand,IOU_MATCH)
        t.matched_ref+=len(pairs); t.matched_cand+=len(pairs); t.matched_both+=len(pairs)
        t.ious.extend(p[2] for p in pairs)
    if idx%500==0: print(f'{idx}/{len(rows)} ({time.time()-started:.0f}s)',flush=True)
print('done in',time.time()-started,'s')
for group,t in tally.items():
    print(group, t.summary())
