"""Whitened coordinates: every kernel is learned where all directions of its input are equally easy to learn. The network has the same layers, the
same number of trained weights and, after `plain`, the same inference graph.

Why. A kernel w reads patches x with covariance S (eigenvalues e_1 >= e_2 >= ...). A small target gives the patches a mean shift s, and the best
linear detector of s is w = S^-1 s (Neyman-Pearson). Its energy along direction i is s_i^2 / e_i^2: large where the background varies LITTLE.
Gradient descent does the opposite. The gradient is a sum of patches, so AdamW moves w most along the directions in which the background varies MOST.
Written as energy ~ e^-b over the directions of the input, measured on networks trained from scratch (DUT, TIB-Net, Det-Fly; backbone, held-in images):
    b of the learned change of the kernels   -0.62  -0.59  -0.59      the same after 200 epochs: -0.61
    b that the detector of the target needs  +0.54  +0.85  +0.59
The remedy is the coordinate system. With
    W = c P V P',   P = (S_channels + eps)^-1/2,   P' = (S_places + eps)^-1/2
the optimiser sees V, whose input has nearly the same variance in all directions, and an even step of V is a step of W with b = +0.57 at eps = 0.1.
eps is the only constant and it is the same for all data sets.

Linear layers of the decoder: W = V P and y = W (x - m) + b with the running mean m of the input. Behind a convolution BatchNorm takes the mean out of the
gradient; no BatchNorm follows a linear layer, and the mean input of the box heads holds up to 15 times the energy of all that varies, so a raw layer
moves mostly along m, where it can only repeat the bias (LeCun et al., Efficient BackProp, 1998).

S is taken as separable (channels x places of the 3 x 3 patch) and is a running average like the statistics of BatchNorm; training and inference use
the stored matrices. A kernel that several stages or pyramid levels share is one V: every place of use has its own matrices, so the shared weights
meet inputs of the same shape everywhere. c is the constant of the balanced convolution (BalanceConv_Suite), which is the case P = P' = 1.

Related: Natural Neural Networks (Desjardins et al., 2015), Decorrelated Batch Normalization (Huang et al., 2018), Network Deconvolution (Ye et al.,
2020), K-FAC (Martens and Grosse, 2015).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from BalanceConv_Suite.core import BalancedConv2d, balance_

SCOPES = (None, "backbone", "network")
BACKBONE = range(8)
PYRAMID = range(8, 26)
EPS = 0.1  # damping relative to the mean variance
MOMENTUM = 0.01  # of the running covariances
REFRESH = 100  # steps between two inverse roots
GRID = 11  # places per axis and image that enter the covariance of a convolution
TOKENS = 968  # tokens per call that enter the covariance of a linear layer, 8 x 11 x 11
SMALLEST = 64  # linear layers with fewer inputs stay as they are


class _Kernel(torch.autograd.Function):
    """c P V P'. The matrices are symmetric, so the gradient takes the same way back; it keeps the memory layout of V (fused AdamW asks for it)."""

    @staticmethod
    def turn(v, mix, place, c):
        return (torch.einsum("oik,ij->ojk", v.flatten(2), mix) @ place).view(v.shape) * c

    @staticmethod
    def forward(ctx, v, mix, place, c):
        ctx.save_for_backward(v)
        ctx.rest = mix.clone(), place.clone(), c  # the buffers may change before the backward pass
        return _Kernel.turn(v, mix, place, c)

    @staticmethod
    def backward(ctx, g):
        return torch.empty_like(ctx.saved_tensors[0]).copy_(_Kernel.turn(g, *ctx.rest)), None, None, None


class _Rows(torch.autograd.Function):
    """V P for a linear layer."""

    @staticmethod
    def forward(ctx, v, mix):
        ctx.mix = mix.clone()
        return v @ mix

    @staticmethod
    def backward(ctx, g):
        return g @ ctx.mix, None


def inverse_root(s):
    e, u = torch.linalg.eigh(s.double())
    return ((u * ((1 + EPS) / (e.clamp_min(0) + EPS)).sqrt()) @ u.T).to(s.dtype)


def unit(a):
    """Mean variance 1."""
    return a * (len(a) / a.trace().clamp_min(1e-12))


class _Running:
    """Step counter and moving average shared by both layers. `seen` survives a restart; `count` mirrors it without waiting for the GPU."""

    def _tick(self):
        if self.count is None:
            self.count = int(self.seen)
        self.count += 1
        self.seen += 1
        return self.count, max(MOMENTUM, 1 / (self.count + 1))

    @staticmethod
    def _due(t):
        return t & (t - 1) == 0 or t % REFRESH == 0

    def _track(self, names, values, momentum):
        ok = torch.stack([torch.isfinite(v).all() for v in values]).all()  # a batch with inf or nan changes nothing
        for n, v in zip(names, values):
            old = getattr(self, n)
            old.lerp_(torch.where(ok, v, old), momentum)


class WhitenedConv2d(_Running, BalancedConv2d):
    """Convolution with weight c P V P'."""

    @property
    def weight(self):
        with torch.autocast(self.latent.device.type, enabled=False):
            return _Kernel.apply(self.latent, self.mix, self.place, self.scale)

    def forward(self, x):
        if self.training:
            self._watch(x)
        return self._conv_forward(x, self.weight, self.bias)

    @torch.no_grad()
    def _watch(self, x):
        """Patches on a grid that moves from step to step; each factor is measured behind the whitening of the other one."""
        t, momentum = self._tick()
        c, (h, w), r = x.shape[1], x.shape[2:], self.kernel_size[0] // 2
        sy, sx = max((h - 2 * r) // GRID, 1), max((w - 2 * r) // GRID, 1)
        oy, ox = r + 7 * t % sy, r + 13 * t % sx
        with torch.autocast(x.device.type, enabled=False):
            p = torch.stack([x[:, :, oy + i:h - r + i:sy, ox + j:w - r + j:sx] for i in range(-r, r + 1) for j in range(-r, r + 1)], -1)
            p = p.float().transpose(0, 1).flatten(1, 3)  # channels x patches x places
            p = p - p.mean((1, 2), keepdim=True)
            y = (p @ self.place).flatten(1)
            z = (self.mix @ p.flatten(1)).view(-1, p.shape[-1])
            self._track(("chan", "near"), (unit(y @ y.T), unit(z.T @ z)), momentum)
            if self._due(t):
                self.mix.copy_(inverse_root(self.chan))
                self.place.copy_(inverse_root(self.near))


class WhitenedLinear(_Running, nn.Linear):
    """Linear layer V P (x - m) + b for tokens; the calls of a layer that is applied several times are pooled."""

    @property
    def weight(self):
        with torch.autocast(self.latent.device.type, enabled=False):
            return _Rows.apply(self.latent, self.mix)

    def forward(self, x):
        if self.training:
            self._watch(x)
        return F.linear(x - self.shift, self.weight, self.bias)

    @torch.no_grad()
    def _watch(self, x):
        t, momentum = self._tick()
        with torch.autocast(x.device.type, enabled=False):
            p = x.reshape(-1, self.in_features)
            mean = p.float().mean(0)
            ok = torch.isfinite(mean).all()
            self.mean.lerp_(torch.where(ok, mean, self.mean), momentum if t > 1 else 1.0)
            k = max(len(p) // TOKENS, 1)
            p = p[13 * t % k::k].float() - self.mean
            self._track(("chan",), (torch.where(ok, unit(p.T @ p), torch.nan),), momentum)
            if self._due(t):
                self.mix.copy_(inverse_root(self.chan))
                self.shift.copy_(self.mean)

    def merged(self):
        m = nn.Linear(self.in_features, self.out_features, device="meta").to_empty(device=self.latent.device)
        w = self.weight.detach()
        m.weight = nn.Parameter(w.clone(), requires_grad=self.latent.requires_grad)
        m.bias = nn.Parameter(self.bias.detach() - w @ self.shift, requires_grad=self.bias.requires_grad)
        return m.train(self.training)


def _buffers(m, sizes):
    device = m.latent.device
    for name, n in sizes.items():
        m.register_buffer(name, torch.eye(n, device=device))
    m.register_buffer("seen", torch.zeros((), dtype=torch.long, device=device))  # whole number: half precision ends at 65504
    m.count = None


def whiten_conv_(m):
    """A balanced convolution becomes a whitened one in place; until the first training step both are the same function."""
    if type(m) is not BalancedConv2d or m.groups != 1 or m.gain or m.kernel_size not in ((1, 1), (3, 3)):
        raise TypeError("Expected a balanced convolution without gain")
    n = m.kernel_size[0] ** 2
    _buffers(m, dict(chan=m.in_channels, near=n, mix=m.in_channels, place=n))
    m.__class__ = WhitenedConv2d
    return m


def whiten_linear_(m):
    if type(m) is not nn.Linear or m.bias is None:
        raise TypeError("Expected a plain linear layer with bias")
    m.latent = nn.Parameter(m._parameters.pop("weight").detach())
    _buffers(m, dict(chan=m.in_features, mix=m.in_features))
    for name in ("mean", "shift"):  # running value and the one in use
        m.register_buffer(name, torch.zeros(m.in_features, device=m.latent.device))
    m.__class__ = WhitenedLinear
    return m


def _of(modules, kind):
    return [m for m in dict.fromkeys(m for root in modules for m in root.modules()) if type(m) is kind]


def attach_whiten(model, scope):
    """Last step of the construction, after everything that shares weights."""
    layers = model.model
    convs = _of([layers[i] for i in BACKBONE], BalancedConv2d)
    if scope not in SCOPES[1:] or not convs:
        raise ValueError(f"coordinates: one of {SCOPES}, and only with the balanced backbone")
    for m in convs:
        whiten_conv_(m)
    if scope == "network":
        plain_convs = _of([*(layers[i] for i in PYRAMID), layers[-1].input_proj], nn.Conv2d)
        kernels = [m.weight for m in plain_convs]  # keeps the ids below alive
        shared = {}
        for m, w in zip(plain_convs, kernels):
            balance_(m)  # c = 1: the pyramid keeps the start of its kernels
            m.latent = shared.setdefault(id(w), m.latent)
            whiten_conv_(m)
        for m in _of([layers[-1]], nn.Linear):
            if m.in_features >= SMALLEST:
                whiten_linear_(m)


def plain(model):
    """The inference form: every whitened layer is replaced by the plain weights it stands for."""
    new = {}
    for m in list(model.modules()):
        for n, c in list(m._modules.items()):  # named_children() would leave out the second name of a shared head
            if type(c) in (WhitenedConv2d, WhitenedLinear):
                if c not in new:
                    new[c] = c.merged()
                m._modules[n] = new[c]
    return model
