import math, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from config import (OUT, SEQ_LEN, STRIDE, VAL_TEST_SPLIT, RANDOM_SEED,
                    JOINT_CONF_THR, L_SH, R_SH, L_HIP, R_HIP)

csv_in = OUT / "tracks_raw_norm.csv"
df = pd.read_csv(csv_in)
if df.empty: raise SystemExit("Empty CSV. Run 01_extract_tracks.py first.")

K = 17  # YOLOv8 keypoints

# --- helpers ---
def angle_3pts(a, b, c):
    bax=a[0]-b[0]; bay=a[1]-b[1]
    bcx=c[0]-b[0]; bcy=c[1]-b[1]
    nb = (math.hypot(bax,bay)*math.hypot(bcx,bcy))+1e-6
    cosv = (bax*bcx + bay*bcy)/nb
    cosv = max(-1.0, min(1.0, cosv))
    return math.acos(cosv)

KP = {"LS":5,"RS":6,"LE":7,"RE":8,"LW":9,"RW":10,"LH":11,"RH":12,"LK":13,"RK":14,"LA":15,"RA":16}

def compute_angle_feats(k):  # k: (17,2)
    feats = []
    feats.append(angle_3pts(k[KP["LS"]], k[KP["LE"]], k[KP["LW"]]))  # L elbow
    feats.append(angle_3pts(k[KP["RS"]], k[KP["RE"]], k[KP["RW"]]))  # R elbow
    feats.append(angle_3pts(k[KP["LH"]], k[KP["LS"]], k[KP["LW"]]))  # L shoulder proxy
    feats.append(angle_3pts(k[KP["RH"]], k[KP["RS"]], k[KP["RW"]]))  # R shoulder proxy
    feats.append(angle_3pts(k[KP["LH"]], k[KP["LK"]], k[KP["LA"]]))  # L knee
    feats.append(angle_3pts(k[KP["RH"]], k[KP["RK"]], k[KP["RA"]]))  # R knee
    return np.array(feats, dtype=np.float32)  # (6,)

def neck_thigh(k):
    neck  = 0.5*(k[L_SH] + k[R_SH])   # midpoint shoulders
    thigh = 0.5*(k[L_HIP] + k[R_HIP]) # midpoint hips
    return neck, thigh

def get_frame_arrays(row):
    k = np.zeros((K,2), np.float32)
    c = np.zeros((K,),  np.float32)
    for i in range(K):
        k[i,0] = row[f"kx_{i}"]; k[i,1] = row[f"ky_{i}"]
        c[i]   = row[f"kc_{i}"]
    return k, c

def clean_and_stack_group(g):
    g = g.sort_values("frame")
    Ks, Cs = [], []
    for _, row in g.iterrows():
        k, c = get_frame_arrays(row)
        Ks.append(k); Cs.append(c)
    Ks = np.stack(Ks)  # (T,17,2)
    Cs = np.stack(Cs)  # (T,17)

    # impute missing joints using previous frame's offset from neck
    T = Ks.shape[0]
    valid_frames = []
    last_k = None
    for t in range(T):
        k = Ks[t].copy()
        c = Cs[t]
        # anchors
        has_sh = (c[L_SH] >= JOINT_CONF_THR) and (c[R_SH] >= JOINT_CONF_THR)
        has_hip= (c[L_HIP]>= JOINT_CONF_THR) and (c[R_HIP]>= JOINT_CONF_THR)
        if not (has_sh and has_hip):
            # if previous exists, carry forward with small decay
            if last_k is None:
                continue  # drop first frames with no anchors
            k = 0.9*last_k + 0.1*k
        # impute low-conf joints
        n_prev = None
        if last_k is not None:
            n_prev, _ = neck_thigh(last_k)
        n_curr, _ = neck_thigh(k)
        for j in range(K):
            if c[j] < JOINT_CONF_THR:
                if last_k is not None and n_prev is not None:
                    # keep previous offset relative to neck
                    k[j] = last_k[j] + (n_curr - n_prev)
                else:
                    # fallback: keep current (already normalized), mild damp
                    k[j] = 0.98 * k[j]
        valid_frames.append(k)
        last_k = k

    if len(valid_frames) < SEQ_LEN:
        return None  # too short after cleaning

    Kseq = np.stack(valid_frames)          # (T2,17,2)
    P    = Kseq.reshape(len(valid_frames), -1)  # (T2,34)
    # position velocity
    Vpos = np.zeros_like(P, dtype=np.float32)
    Vpos[1:] = P[1:] - P[:-1]
    # angles + angular velocity
    A = np.stack([compute_angle_feats(Kseq[t]) for t in range(len(valid_frames))])  # (T2,6)
    Vang = np.zeros_like(A, dtype=np.float32)
    Vang[1:] = A[1:] - A[:-1]
    # features per frame
    F = np.concatenate([P, Vpos, A, Vang], axis=1).astype(np.float32)  # (T2, 80)
    return F

# --- Split by video ---
videos = sorted(df["video"].unique().tolist())
val_p, test_p = VAL_TEST_SPLIT
train_v, temp_v = train_test_split(videos, test_size=(val_p+test_p),
                                   random_state=RANDOM_SEED, shuffle=True)
rel = 0 if (val_p+test_p)==0 else val_p/(val_p+test_p)
val_v, test_v = train_test_split(temp_v, test_size=(0 if (val_p+test_p)==0 else 1-rel),
                                 random_state=RANDOM_SEED, shuffle=True)
print(f"Train videos: {len(train_v)}, Val: {len(val_v)}, Test: {len(test_v)}")

def make_split(vids):
    X, y = [], []
    sub = df[df.video.isin(vids)]
    for (video, tid), g in sub.groupby(["video","track_id"]):
        lab = int(g["label"].iloc[0])
        F = clean_and_stack_group(g)
        if F is None: 
            continue
        T2 = F.shape[0]
        for s in range(0, T2 - SEQ_LEN + 1, STRIDE):
            X.append(F[s:s+SEQ_LEN])
            y.append(lab)
    if not X:
        return (np.empty((0, SEQ_LEN, 80), np.float32),
                np.empty((0,), np.int64))
    return np.stack(X), np.array(y, dtype=np.int64)

Xtr, ytr = make_split(train_v)
Xv,  yv  = make_split(val_v)
Xte, yte = make_split(test_v)

# Balance training (downsample majority)
def balance(X,y):
    if len(y)==0: return X,y
    i0=np.where(y==0)[0]; i1=np.where(y==1)[0]
    if len(i0)==0 or len(i1)==0: return X,y
    n=min(len(i0),len(i1))
    keep=np.concatenate([np.random.choice(i0,n,replace=False),
                         np.random.choice(i1,n,replace=False)])
    np.random.shuffle(keep)
    return X[keep], y[keep]

Xtr, ytr = balance(Xtr, ytr)

np.save(OUT/"X_train.npy", Xtr); np.save(OUT/"y_train.npy", ytr)
np.save(OUT/"X_val.npy",   Xv);  np.save(OUT/"y_val.npy",  yv)
np.save(OUT/"X_test.npy",  Xte); np.save(OUT/"y_test.npy", yte)

print("Saved arrays to:", OUT)
print("Shapes -> Xtr",Xtr.shape,"ytr",ytr.shape,"| Xv",Xv.shape,"yv",yv.shape,"| Xte",Xte.shape,"yte",yte.shape)
print("Per-frame feature dim D = 80, sequence length T =", SEQ_LEN)
