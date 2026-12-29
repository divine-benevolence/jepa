"""tinyjepa: every moving part of a JEPA world model, small enough to read in one sitting.

    observation x_t --Encoder--> z_t --Predictor(z_t, a_t)--> z_hat_{t+1}
                                                                  |  compare in LATENT space
    observation x_{t+1} --Encoder--> z_{t+1} ---------------------+

The world is a 32x32 image containing a blurry dot. The action moves the dot.
Nothing here needs a GPU.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 32          # image side, pixels
MAX_STEP = 0.12    # largest move per action, in units of image width
DOOR = (0.38, 0.62)  # opening in the optional wall


# --------------------------------------------------------------------------- world
def blob(pos, sigma=0.055):
    """Render a Gaussian dot at pos (N,2) in [0,1]^2 -> images (N,SIZE,SIZE)."""
    g = (torch.arange(SIZE, dtype=torch.float32) + 0.5) / SIZE
    dx = (g[None, None, :] - pos[:, 0, None, None]) ** 2
    dy = (g[None, :, None] - pos[:, 1, None, None]) ** 2
    return torch.exp(-(dx + dy) / (2 * sigma**2))


def wall_image():
    g = (torch.arange(SIZE, dtype=torch.float32) + 0.5) / SIZE
    col = ((g - 0.5).abs() < 0.03).float()[None, :]
    solid = ((g < DOOR[0]) | (g > DOOR[1])).float()[:, None]
    return 0.6 * col * solid


def step(pos, action, wall=False):
    """True physics. The model never sees this function, only images and actions."""
    new = (pos + action).clamp(0.05, 0.95)
    if wall:
        crossing = (pos[:, 0] - 0.5) * (new[:, 0] - 0.5) < 0
        t = (0.5 - pos[:, 0]) / (new[:, 0] - pos[:, 0] + 1e-9)
        y = pos[:, 1] + t * (new[:, 1] - pos[:, 1])
        blocked = crossing & ((y < DOOR[0]) | (y > DOOR[1]))
        new = torch.where(blocked[:, None], pos, new)
    return new


def render(pos, wall=False, extra=None):
    img = blob(pos)
    if wall:
        img = img + wall_image()
    if extra is not None:
        img = img + extra
    return img[:, None]


def random_actions(n, gen=None):
    return (torch.rand(n, 2, generator=gen) * 2 - 1) * MAX_STEP


# --------------------------------------------------------------------------- model
class Encoder(nn.Module):
    """Image -> one vector. Real JEPAs use a ViT here; a small CNN is enough for a dot."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 16, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, dim),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    """(latent now, action) -> latent next. Predicts the change, so 'no change' is easy."""

    def __init__(self, dim, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a / MAX_STEP], -1))


class Decoder(nn.Module):
    """Latent -> pixels. Used ONLY by the pixel baselines. A JEPA has no decoder."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 32 * 16), nn.ReLU(),
            nn.Unflatten(1, (32, 4, 4)),
            nn.ConvTranspose2d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
        )

    def forward(self, z):
        return self.net(z)


# --------------------------------------------------------------------------- anti-collapse
def sigreg(z, n_dirs=64, knots=17):
    """Sketched Isotropic Gaussian Regularisation (LeJEPA, arXiv:2511.08544).

    Project the batch on random directions; on each 1-D shadow, compare the empirical
    characteristic function with that of N(0,1) (the Epps-Pulley normality test).
    A collapsed batch has a constant shadow, which is as non-Gaussian as it gets.
    """
    d = F.normalize(torch.randn(z.shape[1], n_dirs), dim=0)
    t = torch.linspace(0.2, 4.0, knots)
    xt = (z @ d)[..., None] * t                       # batch x dirs x knots
    target = torch.exp(-t**2 / 2)
    err = (xt.cos().mean(0) - target) ** 2 + xt.sin().mean(0) ** 2
    return torch.trapezoid(err * target, t, dim=-1).mean() * z.shape[0]


def vicreg(z):
    """VICReg variance + covariance terms (arXiv:2105.04906)."""
    z = z - z.mean(0)
    var = F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()
    cov = (z.T @ z) / (len(z) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, off.pow(2).sum() / z.shape[1]


def loss_fn(method, enc, pred, target_enc, x0, a, x1):
    """The whole difference between JEPA recipes lives in this function."""
    z0 = enc(x0)
    if method == "ema":                               # I-JEPA / V-JEPA recipe
        with torch.no_grad():                         #   stop-gradient on the target...
            z1 = target_enc(x1)                       #   ...made by a slow-moving copy
        p = F.mse_loss(pred(z0, a), z1)
        return p, p, z0
    z1 = enc(x1)
    p = F.mse_loss(pred(z0, a), z1)
    if method == "none":                              # prediction only: will collapse
        return p, p, z0
    if method == "vicreg":                            # PLDM-style
        v0, c0 = vicreg(z0)
        v1, c1 = vicreg(z1)
        return 25 * p + 12.5 * (v0 + v1) + 0.5 * (c0 + c1), p, z0
    if method == "sigreg":                            # LeJEPA / LeWorldModel recipe
        return p + 0.05 * (sigreg(z0) + sigreg(z1)) / 2, p, z0
    raise ValueError(method)


@torch.no_grad()
def ema_update(target, online, m):
    for t, o in zip(target.state_dict().values(), online.state_dict().values()):
        if t.dtype.is_floating_point:
            t.mul_(m).add_(o, alpha=1 - m)
        else:
            t.copy_(o)


# --------------------------------------------------------------------------- measurement
def effective_rank(z):
    """How many directions of the latent space are really in use (RankMe-style)."""
    s = torch.linalg.svdvals(z - z.mean(0))
    if s.sum() < 1e-6 * math.sqrt(len(z)):
        return 1.0
    p = s / s.sum()
    return float(torch.exp(-(p * (p + 1e-12).log()).sum()))


def ridge_r2(z_tr, y_tr, z_te, y_te, lam=1e-3):
    """Linear probe: can a straight-line readout recover y from z? 1 = perfectly, 0 = no."""
    mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-5
    A = torch.cat([(z_tr - mu) / sd, torch.ones(len(z_tr), 1)], 1).double()
    B = torch.cat([(z_te - mu) / sd, torch.ones(len(z_te), 1)], 1).double()
    W = torch.linalg.solve(A.T @ A + lam * len(A) * torch.eye(A.shape[1]).double(), A.T @ y_tr.double())
    res = ((B @ W - y_te) ** 2).sum(0)
    return float((1 - res / ((y_te - y_te.mean(0)) ** 2).sum(0)).mean())


def knn_r2(z_tr, y_tr, z_te, y_te, k=5):
    """Nearest-neighbour probe: is y in there at all, even if stored in a curved way?"""
    near = torch.cdist(z_te, z_tr).topk(k, largest=False).indices
    res = ((y_tr[near].mean(1) - y_te) ** 2).sum(0)
    return float((1 - res / ((y_te - y_te.mean(0)) ** 2).sum(0)).mean())


def make_models(dim):
    enc, pred = Encoder(dim), Predictor(dim)
    return enc, pred, copy.deepcopy(enc).requires_grad_(False)
