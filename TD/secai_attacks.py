"""Attaques de référence (corrigé du TD2), réutilisées par les TD3 à TD6.

À n'ouvrir qu'après avoir écrit vos propres `fgsm` et `pgd` au TD2 !
"""
import torch
import torch.nn.functional as F


def margin_loss(logits, y):
    """max_{j != y} z_j - z_y  (positif <=> l'exemple est mal classé)."""
    onehot = F.one_hot(y, logits.shape[1]).bool()
    return logits.masked_fill(onehot, -1e9).max(1).values - logits[onehot]


def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, alpha=None, steps=20, rand_start=True, loss="ce"):
    """PGD L-infini (Madry et al.). loss = "ce" (entropie croisée) ou "margin"."""
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    xa = x + (torch.empty_like(x).uniform_(-eps, eps) if rand_start else 0)
    xa = xa.clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        z = model(xa)
        l = F.cross_entropy(z, y, reduction="sum") if loss == "ce" else margin_loss(z, y).sum()
        grad, = torch.autograd.grad(l, xa)
        xa = xa.detach() + alpha * grad.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()
