"""Detail normalisation: the first layer sees every image with the same balance between its two finest octaves. Part of the network, the same
computation in training and at inference, no random numbers, no learned parameters.

Why: the affine augmentation interpolates a training image a second time, so training images are blurrier than evaluation frames. Measured on
DUT-Anti-UAV as r = log(rms of the first octave / rms of the second octave), x and y axis: training -0.21 / -0.34, validation 0.00 / -0.21.
The network gets no error signal for this difference.

What: along each axis, with the binomial filter B = [1 2 1]/4 and its dilated version B2,
      D x = x - B x  (first octave),   S x = B x - B2 B x  (second octave),   r(x) = log rms(D x) - log rms(S x)  on the luma,
      x <- x + k D x   with the k that gives r(x + k D x) = target.
Both energies are quadratic in k, so k is the root of a quadratic equation. The simpler k = exp(target - r) - 1 forgets that the gain also raises
the second octave and closes only 40 % of the gap between training and validation images.
Target +0.024 (arm FSN) needs no data: it lies halfway between r of an ideal scale-free image (+0.142) and of the same image after one more bilinear
interpolation (-0.094). With the upper limit e^1.5 it closes the gap between training and evaluation images to 0.03 on DUT, TIB-Net and Det-Fly.
A change of contrast leaves k alone. BatchNorm cannot do this: its statistics belong to a batch in training and to the training set at inference.

Cost: the energies are read from every 5th row (x axis) and every 5th column (y axis), and the two gains become one 3x3 kernel per image.

Two forms with the same weights:
  DetailNormLayer  the image is filtered, then the first convolution reads it
  NormConvLayer    (arms FSNC, A1C) the image stays as it is, the first convolution makes its own kernel for every image:
                   y = x * W(x),   W(x) = W conv K(x),   K(x) = T0 + kx T1 + ky T2 + kx ky T3
                   W is the trained 3x3 kernel, W(x) is 5x5, the four T are fixed. W(x) is linear in W, so W is trained like in any convolution.
Inside the image both give the same numbers (convolution is associative); the outermost ring of cells differs, where the padding of the image enters.
"""

import functools
import math

import torch
import torch.nn.functional as F

from ultralytics.nn.modules.block import ConvNormLayer

TARGET = -0.2
LUMA = (0.299, 0.587, 0.114)
LOW, HIGH = math.exp(-1) - 1, math.exp(1) - 1  # the first octave is multiplied by 0.37 .. 2.72
STEP = 5  # no common factor with 2, 4, 8: the rows of an enlarged image and of JPEG blocks are met in every phase


def _taps():
    """Kernels of D, S, D D and S D, 9 taps each."""

    def mul(p, q):
        out = [0.0] * (len(p) + len(q) - 1)
        for i, u in enumerate(p):
            for j, v in enumerate(q):
                out[i + j] += u * v
        return out

    def centre(p):
        return [0.0] * ((9 - len(p)) // 2) + p + [0.0] * ((9 - len(p)) // 2)

    d = [-0.25, 0.5, -0.25]
    s = mul([0.25, 0.5, 0.25], [-0.25, 0.0, 0.5, 0.0, -0.25])
    return [centre(p) for p in (d, s, mul(d, d), mul(s, d))]


TAPS = _taps()


@functools.lru_cache(maxsize=16)
def _filters(axis, device, dtype):
    """RGB in 0 .. 1 -> the four responses of the luma (grey levels of 255) along `axis`; for y twice: of the image and of its D x."""
    with torch.inference_mode(False):
        taps, rgb = torch.tensor(TAPS, dtype=torch.float64), 255 * torch.tensor(LUMA, dtype=torch.float64).view(1, 3, 1, 1)
        if axis == 3:
            k = taps.view(4, 1, 1, 9) * rgb
        else:
            side = torch.tensor([[0.0, 1.0, 0.0], [-0.25, 0.5, -0.25]], dtype=torch.float64)
            k = (side.view(2, 1, 1, 3) * taps.view(1, 4, 9, 1)).view(8, 1, 9, 3) * rgb
        return k.to(device, dtype)


def solve(f, target, high=HIGH):
    """The k of every image that brings r to the target, at most `high`. f: (B, 4, n) responses of D, S, D D and S D."""
    g = f @ f.transpose(1, 2) / f.shape[2]  # energies and products
    t = math.exp(2 * target)
    a, b, c = g[:, 2, 2] - t * g[:, 3, 3], g[:, 0, 2] - t * g[:, 1, 3], g[:, 0, 0] - t * g[:, 1, 1]
    # a k^2 + 2 b k + c = 0; without a root or for a flat image the limits decide, where D x is small anyway
    return (-c / (b + (b * b - a * c).clamp_min(0).sqrt()).clamp_min(1e-6)).clamp(LOW, high)


def gains(x, target, high=HIGH):
    """k of every image, (B, 2) for the x and the y axis."""
    x = x if x.dtype == torch.float64 else x.float()  # the squares need FP32 also in an FP16 model
    kx = solve(F.conv2d(x[:, :, 1::STEP], _filters(3, x.device, x.dtype)).flatten(2), target[0], high)
    f = F.conv2d(x, _filters(2, x.device, x.dtype), stride=(1, STEP)).flatten(2)
    return torch.stack([kx, solve(f[:, :4] + kx.view(-1, 1, 1) * f[:, 4:], target[1], high)], 1)  # y axis after the gain along x


def normalise(x, target=(TARGET, TARGET), high=HIGH):
    b, c, h, w = x.shape
    with torch.autocast(x.device.type, enabled=False):
        with torch.no_grad():
            k = gains(x, target, high)
            line = torch.stack([-k / 4, 1 + k / 2, -k / 4], 2)
            kernel = line[:, 1, :, None] * line[:, 0, None, :]
        y = x.float() if x.device.type == "cpu" else x
        y = F.pad(y, (1, 1, 1, 1), mode="replicate").reshape(1, b * c, h + 2, w + 2)
        y = F.conv2d(y, kernel.to(y.dtype).repeat_interleave(c, 0)[:, None], groups=b * c)
        return y.view(b, c, h, w).to(x.dtype)


class DetailNormLayer(ConvNormLayer):
    """The first ConvNormLayer with the normalisation in front of its convolution; it stays when BatchNorm is fused into the kernel."""

    high = HIGH  # of layers saved before it could be set

    def forward(self, x):
        return super().forward(normalise(x, self.target, self.high))

    def forward_fuse(self, x):
        return super().forward_fuse(normalise(x, self.target, self.high))


@functools.lru_cache(maxsize=16)
def _spread(device, dtype):
    """(4, 9, 25): the 5x5 kernel that each of the nine places of a 3x3 kernel turns into under T0 .. T3."""
    with torch.inference_mode(False):
        one, fine = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), torch.tensor([-0.25, 0.5, -0.25], dtype=torch.float64)
        out = torch.zeros(4, 9, 5, 5, dtype=torch.float64)
        for t, (y, x) in enumerate(((one, one), (one, fine), (fine, one), (fine, fine))):
            for p in range(9):
                out[t, p, p // 3 : p // 3 + 3, p % 3 : p % 3 + 3] = y[:, None] * x[None]
        return out.flatten(2).to(device, dtype)


class NormConvLayer(ConvNormLayer):
    """The first ConvNormLayer with the normalisation inside its convolution; it stays when BatchNorm is fused into the kernel."""

    def kernels(self, x):
        """W(x), (B, filters, 3, 25)"""
        w = self.conv.weight
        w = w.float() if w.dtype == torch.float16 else w
        with torch.no_grad():
            kx, ky = gains(x, self.target, self.high).to(w.dtype).unbind(1)
            spread = torch.einsum("bt,tpq->bpq", torch.stack([torch.ones_like(kx), kx, ky, kx * ky], 1), _spread(w.device, w.dtype))
        return w.flatten(2)[None] @ spread[:, None]

    def respond(self, x):
        b, c, h, w = x.shape
        with torch.autocast(x.device.type, enabled=False):
            k = self.kernels(x).reshape(-1, c, 5, 5)
        y = F.conv2d(x.reshape(1, b * c, h, w), k.to(x.dtype), stride=2, padding=2, groups=b)
        return y.view(b, -1, *y.shape[2:])

    def forward(self, x):
        return self.act(self.norm(self.respond(x)))

    def forward_fuse(self, x):
        y = self.respond(x)
        return self.act(y + self.conv.bias.to(y.dtype).view(1, -1, 1, 1))


def attach_detail_norm(model, target, reach=1.0, inside=False):
    """reach: the first octave is multiplied by e^reach at most. inside: the normalisation is done by the first convolution itself."""
    first = model.model[0]
    if type(first) is not ConvNormLayer or first.conv.in_channels != 3:
        raise TypeError("Expected the native first layer")
    if inside and (first.conv.kernel_size, first.conv.stride, first.conv.padding, first.conv.bias) != ((3, 3), (2, 2), (1, 1), None):
        raise TypeError("Expected a first convolution of 3x3 with stride 2")
    first.__class__, first.target, first.high = NormConvLayer if inside else DetailNormLayer, tuple(target), math.exp(reach) - 1
