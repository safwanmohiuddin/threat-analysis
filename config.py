from pathlib import Path

# ---- Paths (no need to delete old outputs) ----
ROOT = Path("/home/safwanmohiuddin/Desktop/New Folder")
VIDEO_DIRS = {
    "fight":   ROOT / "fight",     # *.mp4
    "noFight": ROOT / "noFight",   # *.mp4
}
OUT = ROOT / "out_v2"              # NEW output folder
OUT.mkdir(parents=True, exist_ok=True)

# ---- Pose model ----
YOLO_POSE_WEIGHTS = "yolo11s-pose.pt"

# ---- Extraction ----
FRAME_INTERVAL_SEC = 0.10          # 10 Hz
DET_CONF_THR      = 0.75           # bbox conf
IOU_TRACK_THR     = 0.30           # IoU tracking threshold

# ---- Sequence/windowing ----
SEQ_LEN  = 5                        # ≈0.5 s windows (paper-inspired)
STRIDE   = 1                        # slide 1 frame
VAL_TEST_SPLIT = (0.15, 0.15)       # (val, test) by video
RANDOM_SEED = 42

# ---- Visibility/angles (used later) ----
JOINT_CONF_THR = 0.40               # per-kp confidence gate (for imputation decisions)

# YOLOv8 keypoint indices (17 points)
# 0 nose,1 l_eye,2 r_eye,3 l_ear,4 r_ear,5 l_sh,6 r_sh,7 l_el,8 r_el,
# 9 l_wr,10 r_wr,11 l_hip,12 r_hip,13 l_knee,14 r_knee,15 l_ank,16 r_ank
L_SH, R_SH = 5, 6
L_HIP, R_HIP = 11, 12
