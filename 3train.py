import json, numpy as np
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from config import OUT, SEQ_LEN

Xtr = np.load(OUT/"X_train.npy"); ytr = np.load(OUT/"y_train.npy")
Xv  = np.load(OUT/"X_val.npy");   yv  = np.load(OUT/"y_val.npy")
Xte = np.load(OUT/"X_test.npy");  yte = np.load(OUT/"y_test.npy")

if Xtr.size == 0: raise SystemExit("Training set is empty.")

T, D = Xtr.shape[1], Xtr.shape[2]
assert T == SEQ_LEN, f"SEQ_LEN mismatch {T} vs {SEQ_LEN}"
print(f"Train {Xtr.shape}, Val {Xv.shape}, Test {Xte.shape}, D={D}, T={T}")

class_weights = None
if len(np.unique(ytr))>1:
    classes=np.array([0,1])
    weights=compute_class_weight(class_weight="balanced", classes=classes, y=ytr)
    class_weights={int(c):float(w) for c,w in zip(classes,weights)}
    print("Class weights:", class_weights)

def build_model(T,D):
    inp = layers.Input(shape=(T,D))
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    return model

model = build_model(T,D)
ckpt = OUT/"model_bilstm.keras"
cbs = [
    callbacks.ModelCheckpoint(str(ckpt), monitor="val_auc", mode="max", save_best_only=True, verbose=1),
    callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=10, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1)
]

hist = model.fit(Xtr, ytr, validation_data=(Xv,yv) if Xv.size else None,
                 epochs=100, batch_size=64, class_weight=class_weights, callbacks=cbs, verbose=1)

with open(OUT/"train_history.json","w") as f:
    json.dump({k:[float(v) for v in vals] for k,vals in hist.history.items()}, f, indent=2)

print("Best model saved to:", ckpt)

if Xte.size:
    yprob = model.predict(Xte).ravel()
    ypred = (yprob>=0.5).astype(int)
    print("\nTest accuracy:", accuracy_score(yte, ypred))
    print("Confusion matrix:\n", confusion_matrix(yte, ypred))
    print("Classification report:\n", classification_report(yte, ypred, digits=3))
else:
    print("Empty test set; skipping eval.")
