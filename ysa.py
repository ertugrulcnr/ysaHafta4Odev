"""Sadece numpy ile sinir agi: Banknot dogrulama siniflandirma.
Mimari: 4 -> 16 (sigmoid) -> 8 (sigmoid) -> 1 (sigmoid), kayip: MSE, tam batch"""
import os
import numpy as np
import matplotlib.pyplot as plt   # sadece grafik cizmek icin

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # veri.csv ag.py ile ayni klasorde aranir

# ---- secilen hiperparametreler
GIZLI, LR, EPOCH, SEED = [16, 8], 2.0, 2000, 42

# ---- veri: rastgele %80 egitim / %20 test (sinif oranlari korunur)
ham = np.loadtxt("data/veri.csv", delimiter=",", skiprows=1)
X, y = ham[:, :-1], ham[:, -1].astype(int)
rng = np.random.default_rng(SEED)
tr, te = [], []
for c in np.unique(y):
    idx = rng.permutation(np.where(y == c)[0])
    n_te = int(round(len(idx) * 0.2))
    te += list(idx[:n_te]); tr += list(idx[n_te:])
tr, te = rng.permutation(tr), rng.permutation(te)
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
mu, sd = Xtr.mean(0), Xtr.std(0)             # sadece egitim istatistigi
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
Ytr = ytr.reshape(-1, 1).astype(float)

# ---- ag
sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
boyut = [X.shape[1]] + GIZLI + [1]
r1 = np.random.default_rng(SEED)
W, b = [], []
for n_in, n_out in zip(boyut[:-1], boyut[1:]):
    W.append(r1.uniform(-0.5, 0.5, (n_in, n_out))); b.append(r1.uniform(-0.5, 0.5, (1, n_out)))   # [-0.5, 0.5]

def ileri(X):
    a = [X]
    for Wi, bi in zip(W, b):
        a.append(sigmoid(a[-1] @ Wi + bi))
    return a

# ---- egitim (tam batch gradient descent, MSE)
loss_gecmis, acc_gecmis = [], []
for ep in range(EPOCH):
    a = ileri(Xtr)
    delta = (a[-1] - Ytr) * a[-1] * (1 - a[-1]) / len(Xtr)       # cikis hata terimi
    for l in reversed(range(len(W))):
        dW, db = a[l].T @ delta, delta.sum(0, keepdims=True)
        if l > 0:
            delta = (delta @ W[l].T) * a[l] * (1 - a[l])           # geri yayilim
        W[l] -= LR * dW; b[l] -= LR * db
    p = ileri(Xtr)[-1]
    loss_gecmis.append(float(0.5 * np.mean((p - Ytr) ** 2)))
    acc_gecmis.append(float(np.mean((p >= 0.5) == (Ytr == 1))))

# ---- test ve metrikler
tahmin = (ileri(Xte)[-1] >= 0.5).astype(int).ravel()
cm = np.zeros((2, 2), dtype=int)               # satir: gercek, sutun: tahmin
for g, t in zip(yte, tahmin):
    cm[g, t] += 1
tp = np.diag(cm).astype(float)
fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
precision, recall, jaccard = tp / (tp + fp), tp / (tp + fn), tp / (tp + fp + fn)
po = tp.sum() / cm.sum()
pe = (cm.sum(0) * cm.sum(1)).sum() / cm.sum() ** 2
kappa = (po - pe) / (1 - pe)

print("Karmasiklik matrisi:\n", cm)
print(f"Accuracy {po:.4f} | Kappa {kappa:.4f}")
print("Precision", precision.round(4), "macro", precision.mean().round(4))
print("Recall   ", recall.round(4), "macro", recall.mean().round(4))
print("Jaccard  ", jaccard.round(4), "macro", jaccard.mean().round(4))

# ---- hata grafigi
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(loss_gecmis); ax[0].set_title("Eğitim hatası (MSE)")
ax[1].plot(acc_gecmis, color="green"); ax[1].set_title("Eğitim doğruluğu")
for a_ in ax: a_.set_xlabel("Epoch"); a_.grid(alpha=.3)
plt.tight_layout(); plt.show()
