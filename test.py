# 05_infer_unified.py
# One script for webcam OR video using OpenCV VideoCapture.
# Set SOURCE below, then:  python 05_infer_unified.py

import time, collections
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

from config import (
    OUT, YOLO_POSE_WEIGHTS, FRAME_INTERVAL_SEC, DET_CONF_THR,
    IOU_TRACK_THR, SEQ_LEN, JOINT_CONF_THR, L_SH, R_SH, L_HIP, R_HIP
)

# ────────────── SELECT YOUR SOURCE HERE ──────────────
# Webcam (e.g., 0) OR absolute file path (string)
SOURCE = 0
# SOURCE = 0
# ─────────────────────────────────────────────────────

SHOW_WINDOW = True
SAVE_OUTPUT = True
SMOOTH_WIN = 10          # moving average window for displayed probability
DECISION_THR = 0.50      # threshold for FIGHT vs NORMAL

# ───── open source robustly (avoid silent fallback to webcam) ─────
def open_source(SOURCE):
    """
    Return (cap, is_webcam). For files, try FFMPEG/GStreamer so OpenCV
    doesn't silently open the default camera when it can't open the file.
    """
    if isinstance(SOURCE, (str, Path)):
        p = Path(SOURCE)
        if not p.exists():
            raise SystemExit(f"❌ File not found: {p}")
        for api in (cv2.CAP_FFMPEG, cv2.CAP_GSTREAMER, cv2.CAP_ANY):
            cap = cv2.VideoCapture(str(p), api)
            if cap.isOpened():
                print(f"✅ Opened file with backend: {api}")
                return cap, False
        raise SystemExit("❌ Could not open video file with any backend (FFMPEG/GStreamer).")
    # webcam
    try:
        cam_idx = int(SOURCE)
    except Exception:
        raise SystemExit(f"❌ Invalid SOURCE: {SOURCE}. Use int for webcam or str path for video.")
    for api in (cv2.CAP_V4L2, cv2.CAP_ANY):
        cap = cv2.VideoCapture(cam_idx, api)
        if cap.isOpened():
            print(f"✅ Opened webcam {cam_idx} with backend: {api}")
            return cap, True
    raise SystemExit(f"❌ Could not open webcam index {cam_idx}.")

# ───── helpers (must align with training features: 80 dims) ─────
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

def angle_3pts(a,b,c):
    bax=a[0]-b[0]; bay=a[1]-b[1]
    bcx=c[0]-b[0]; bcy=c[1]-b[1]
    nb=(np.hypot(bax,bay)*np.hypot(bcx,bcy))+1e-6
    cosv=(bax*bcx+bay*bcy)/nb
    cosv=np.clip(cosv,-1.0,1.0)
    return np.arccos(cosv).astype(np.float32)

KP={"LS":5,"RS":6,"LE":7,"RE":8,"LW":9,"RW":10,"LH":11,"RH":12,"LK":13,"RK":14,"LA":15,"RA":16}
def ang_feats(k):  # k: (17,2)
    a0=angle_3pts(k[KP["LS"]],k[KP["LE"]],k[KP["LW"]])  # L elbow
    a1=angle_3pts(k[KP["RS"]],k[KP["RE"]],k[KP["RW"]])  # R elbow
    a2=angle_3pts(k[KP["LH"]],k[KP["LS"]],k[KP["LW"]])  # L shoulder proxy
    a3=angle_3pts(k[KP["RH"]],k[KP["RS"]],k[KP["RW"]])  # R shoulder proxy
    a4=angle_3pts(k[KP["LH"]],k[KP["LK"]],k[KP["LA"]])  # L knee
    a5=angle_3pts(k[KP["RH"]],k[KP["RK"]],k[KP["RA"]])  # R knee
    return np.array([a0,a1,a2,a3,a4,a5],dtype=np.float32)

def build_feats_from_buffers(k_seq):  # list of (17,2), len=SEQ_LEN
    Kseq=np.stack(k_seq)                       # (T,17,2)
    P=Kseq.reshape(len(k_seq), -1)             # (T,34)
    Vpos=np.zeros_like(P); Vpos[1:]=P[1:]-P[:-1]
    A=np.stack([ang_feats(Kseq[t]) for t in range(len(k_seq))])  # (T,6)
    Vang=np.zeros_like(A); Vang[1:]=A[1:]-A[:-1]
    F=np.concatenate([P,Vpos,A,Vang],axis=1).astype(np.float32)  # (T,80)
    return F

# ───── main loop ─────
def main():
    print("SOURCE =", repr(SOURCE), type(SOURCE))
    pose = YOLO(YOLO_POSE_WEIGHTS)
    model_path = OUT / "model_bilstm.keras"
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}. Train with 03_train_bilstm.py first.")
    clf = tf.keras.models.load_model(model_path)

    cap, is_webcam = open_source(SOURCE)

    writer = None
    out_path = OUT / ("live_annotated.mp4" if is_webcam else f"{Path(str(SOURCE)).stem}_annotated.mp4")
    print("💾 Output will be saved to:", out_path) if SAVE_OUTPUT else None

    tracks = {}
    buffers = collections.defaultdict(lambda: collections.deque(maxlen=SEQ_LEN))
    probs_hist = collections.defaultdict(lambda: collections.deque(maxlen=SMOOTH_WIN))
    last_t = 0.0

    print("🎥 Webcam" if is_webcam else f"🎥 File: {SOURCE}")
    print("Press 'q' to quit." if SHOW_WINDOW else "Running...")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.time()
            if (now - last_t) < FRAME_INTERVAL_SEC:
                if SHOW_WINDOW:
                    cv2.imshow("Violence Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break
                if writer is not None:
                    writer.write(frame)
                continue
            last_t = now

            results = pose(frame, verbose=False)
            boxes, kpts, kconfs = [], [], []
            for r in results:
                if r.boxes is None or r.keypoints is None: continue
                conf = r.boxes.conf.cpu().numpy()
                xyxy = r.boxes.xyxy.cpu().numpy()
                kxy  = r.keypoints.xy.cpu().numpy()
                kc   = r.keypoints.conf.cpu().numpy()
                for i in range(len(conf)):
                    if conf[i] < DET_CONF_THR: 
                        continue
                    boxes.append(xyxy[i].tolist())
                    kpts.append(kxy[i])
                    kconfs.append(kc[i])

            tracks, assignment = iou_tracker(tracks, boxes, IOU_TRACK_THR)

            for j, box in enumerate(boxes):
                tid = assignment[j]
                k_norm = norm_kpts_by_box(kpts[j], box)
                c = kconfs[j]
                anchors_ok = (c[L_SH] >= JOINT_CONF_THR and c[R_SH] >= JOINT_CONF_THR and
                              c[L_HIP] >= JOINT_CONF_THR and c[R_HIP] >= JOINT_CONF_THR)
                if not anchors_ok and len(buffers[tid]):
                    k_norm = 0.9 * buffers[tid][-1] + 0.1 * k_norm
                buffers[tid].append(k_norm)

            overlay = frame.copy()
            for j, box in enumerate(boxes):
                tid = assignment[j]
                x1,y1,x2,y2 = [int(v) for v in box]
                color=(0,255,255); text="…"
                if len(buffers[tid]) >= SEQ_LEN:
                    F = build_feats_from_buffers(list(buffers[tid]))
                    X = F[np.newaxis, ...]
                    p = float(clf.predict(X, verbose=0).ravel()[0])
                    probs_hist[tid].append(p)
                    pm = float(np.mean(probs_hist[tid]))
                    label = "FIGHT" if pm >= DECISION_THR else "NORMAL"
                    color = (0,0,255) if label=="FIGHT" else (0,255,0)
                    text = f"ID {tid} {label} {pm:.2f}"
                cv2.rectangle(overlay, (x1,y1), (x2,y2), color, 2)
                cv2.putText(overlay, text, (x1, max(20, y1-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

            frame = cv2.addWeighted(overlay, 0.95, frame, 0.05, 0)

            # lazy-init writer after we know frame size
            if SAVE_OUTPUT and writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                h, w = frame.shape[:2]
                fps = (30.0 if is_webcam else (cap.get(cv2.CAP_PROP_FPS) or 25.0))
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
                print("💾 Saving annotated video to:", out_path)

            if SHOW_WINDOW:
                cv2.imshow("Violence Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if writer is not None:
                writer.write(frame)

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
