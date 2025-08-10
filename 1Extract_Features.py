import numpy as np, pandas as pd, cv2
from glob import glob
from pathlib import Path
from ultralytics import YOLO
from config import (VIDEO_DIRS, OUT, YOLO_POSE_WEIGHTS, FRAME_INTERVAL_SEC,
                    DET_CONF_THR, IOU_TRACK_THR)

csv_out = OUT / "tracks_raw_norm.csv"
model = YOLO(YOLO_POSE_WEIGHTS)

def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    if inter<=0: return 0.0
    areaA=(a[2]-a[0])*(a[3]-a[1]); areaB=(b[2]-b[0])*(b[3]-b[1])
    return inter/(areaA+areaB-inter+1e-6)

def iou_tracker(prev, boxes, thr=0.3):
    assigned, used, new = {}, set(), {}
    for tid, last in prev.items():
        best_j, best = -1, 0.0
        for j,b in enumerate(boxes):
            if j in used: continue
            v=iou(last,b)
            if v>best: best, best_j=v, j
        if best>=thr and best_j!=-1:
            new[tid]=boxes[best_j]; assigned[best_j]=tid; used.add(best_j)
    next_tid = (max(prev.keys())+1) if prev else 0
    for j,b in enumerate(boxes):
        if j not in assigned:
            new[next_tid]=b; assigned[j]=next_tid; next_tid+=1
    return new, assigned

def norm_kpts_by_box(kxy, box):
    x1,y1,x2,y2 = box
    w=max(1.0,x2-x1); h=max(1.0,y2-y1)
    cx=(x1+x2)/2.0; cy=(y1+y2)/2.0
    k=kxy.astype(np.float32).copy()
    k[:,0]=(k[:,0]-cx)/w; k[:,1]=(k[:,1]-cy)/h
    return k  # (17,2)

rows=[]
for subset, vdir in VIDEO_DIRS.items():
    label = 1 if subset=="fight" else 0
    videos = sorted(glob(str(vdir / "*.mp4")))
    print(f"[{subset}] {len(videos)} videos in {vdir}")
    for vp in videos:
        vp=Path(vp); name=vp.stem
        cap=cv2.VideoCapture(str(vp))
        step_ms=int(FRAME_INTERVAL_SEC*1000)
        cur_ms=0; frame_idx=0; tracks={}
        print(" ->", name)
        while cap.isOpened():
            cap.set(cv2.CAP_PROP_POS_MSEC, cur_ms)
            ok, frame = cap.read()
            if not ok: break

            results = model(frame, verbose=False)
            frame_boxes, frame_kxy, frame_kc = [], [], []

            for r in results:
                if r.boxes is None or r.keypoints is None: continue
                conf = r.boxes.conf.cpu().numpy()
                xyxy = r.boxes.xyxy.cpu().numpy()
                kxy  = r.keypoints.xy.cpu().numpy()   # (N,17,2)
                kc   = r.keypoints.conf.cpu().numpy() # (N,17)
                for i in range(len(conf)):
                    if conf[i] < DET_CONF_THR: continue
                    frame_boxes.append(xyxy[i].tolist())
                    frame_kxy.append(kxy[i])
                    frame_kc.append(kc[i])

            tracks, assign = iou_tracker(tracks, frame_boxes, IOU_TRACK_THR)
            for j, box in enumerate(frame_boxes):
                tid = assign[j]
                k_norm = norm_kpts_by_box(frame_kxy[j], box)  # (17,2)
                c_vec  = frame_kc[j].astype(np.float32)       # (17,)

                row = {"subset":subset,"video":name,"label":label,"frame":frame_idx,"track_id":tid}
                for i,(x,y) in enumerate(k_norm):
                    row[f"kx_{i}"]=float(x); row[f"ky_{i}"]=float(y); row[f"kc_{i}"]=float(c_vec[i])
                rows.append(row)

            frame_idx+=1; cur_ms+=step_ms
        cap.release()

df = pd.DataFrame(rows)
if df.empty: raise SystemExit("No rows extracted. Check paths.")
df.sort_values(["video","track_id","frame"], inplace=True, kind="mergesort")
df.to_csv(csv_out, index=False)
print("Saved:", csv_out, "| rows:", len(df), "| videos:", df['video'].nunique())
