"""Utilitaires communs aux TD de Sécurité de l'IA (CY Tech, ING2 GSI).

Tout fonctionne hors-ligne et sur CPU : on utilise le jeu de données `digits`
de scikit-learn (1797 images 8x8, 10 classes) à la place de MNIST.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DEVICE = "cpu"


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(seed=0, test_size=0.3):
    """Renvoie Xtr, ytr, Xte, yte (tenseurs, images (N,1,8,8) dans [0,1])."""
    d = load_digits()
    X = (d.images / 16.0).astype("float32")[:, None]
    y = d.target.astype("int64")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    return tuple(torch.from_numpy(a) for a in (Xtr, ytr, Xte, yte))


class SmallCNN(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.c1 = nn.Conv2d(1, width, 3, padding=1)
        self.c2 = nn.Conv2d(width, 2 * width, 3, padding=1)
        self.fc1 = nn.Linear(2 * width * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 10)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)  # 4x4
        x = F.max_pool2d(F.relu(self.c2(x)), 2)  # 2x2
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.features(x))


class MLP(nn.Module):
    """Architecture différente du CNN : sert de modèle « substitut »."""

    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 10))

    def forward(self, x):
        return self.net(x)


def train(model, X, y, epochs=30, lr=3e-3, bs=64, weight_decay=0.0, attack=None, verbose=False):
    """Entraînement standard ; si `attack(model, xb, yb)` est donné, on entraîne
    sur les exemples qu'il produit (adversarial training)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = X[idx], y[idx]
            if attack is not None:
                model.eval()
                xb = attack(model, xb, yb)
                model.train()
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if verbose:
            print(f"epoch {ep + 1:02d}  loss={tot / n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def accuracy(model, X, y):
    model.eval()
    return (model(X).argmax(1) == y).float().mean().item()


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(X).argmax(1)


class BlackBox:
    """Modèle exposé comme une API : l'attaquant ne voit que les sorties et
    chaque requête est comptée (threat model black-box)."""

    def __init__(self, model, output="scores"):
        assert output in ("scores", "label")
        self.model, self.output, self.queries = model, output, 0

    @torch.no_grad()
    def __call__(self, X):
        self.queries += len(X)
        logits = self.model(X)
        if self.output == "label":
            return logits.argmax(1)
        return F.softmax(logits, 1)


def show_digits(images, titles=None, ncols=8, scale=1.2, cmap="gray_r", vmin=0, vmax=1):
    import matplotlib.pyplot as plt
    images = [np.asarray(im).reshape(8, 8) for im in images]
    n = len(images)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * scale, nrows * (scale + 0.3)))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for k, im in enumerate(images):
        ax = np.atleast_1d(axes).ravel()[k]
        ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
        if titles is not None:
            ax.set_title(str(titles[k]), fontsize=8)
    plt.tight_layout()
    plt.show()
