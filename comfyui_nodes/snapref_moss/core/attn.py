"""Attention pieces of the TA read (PyTorch's own scaled_dot_product_attention only) and the RoPE rotation of the
cached reference keys.

Shapes: q (B, H, Lq, D), k and v (B, H, Lk, D).

RoPE layout of MOSS-Image (split-half): rotation pair j of a head is its elements j and j + D/2; the pairs run axis by
axis over (r, f, h, w), each axis with axes_dim[a] / 2 frequencies theta ** (-2 i / axes_dim[a])."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

F = torch.nn.functional


def heads_split(t: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, N, H*D) -> (B, H, N, D) (a view)."""
    B, N, _ = t.shape
    return t.view(B, N, heads, -1).transpose(1, 2)


def heads_merge(t: torch.Tensor) -> torch.Tensor:
    """(B, H, N, D) -> (B, N, H*D)."""
    B, H, N, D = t.shape
    return t.transpose(1, 2).reshape(B, N, H * D)


def read_additive(q_t, k_r, v_r, lam: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """TA: one softmax over the reference keys alone (they never compete with the image's own keys), scaled per head
    by lam (H,). lam = 0 gives exact zeros.

    bias: None (the trained read), or a log bias per reference key (R,) added to the logits. It moves the softmax's
    mass between the references and leaves the total read at lam. Every entry is finite: a reference with weight 0 is
    dropped before it is encoded, so no -inf ever reaches the mask (MPS returns NaN for -inf in an additive mask)."""
    if bias is None:
        r = F.scaled_dot_product_attention(q_t, k_r, v_r)
    else:
        m = bias.to(device=q_t.device, dtype=q_t.dtype).reshape(1, 1, 1, -1)
        r = F.scaled_dot_product_attention(q_t, k_r, v_r, attn_mask=m)
    return r * lam.reshape(1, -1, 1, 1).to(r.dtype)


def read_rows(q_t, k_r, v_r, scale: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """read_additive for several reading rows that share one set of reference keys and values.

    q_t (n, H, L, D); k_r, v_r (1, H, R, D), views are fine. The rows are folded into the query length, (1, H, n*L, D):
    every query attends on its own, so this is the same softmax, and the reference K/V (R can be tens of thousands of
    tokens) is never copied once per row. scale (n, H) or (1, H): lam per head, times the row's share. bias: None or
    the log bias per reference key, already shaped (1, 1, 1, R) in q's dtype and device (see read_additive)."""
    n, H, L, D = q_t.shape
    if k_r.shape[0] != 1 or v_r.shape[0] != 1:
        raise ValueError("read_rows: the reference keys and values must be one shared set (batch 1)")
    q = q_t if n == 1 else q_t.transpose(0, 1).reshape(1, H, n * L, D)
    r = F.scaled_dot_product_attention(q, k_r, v_r, attn_mask=bias)
    if n > 1:
        r = r.reshape(H, n, L, D).transpose(0, 1)
    return r * scale.reshape(scale.shape[0], H, 1, 1).to(r.dtype)


def pair_frequencies(axes_dim: Sequence[int], theta: float = 10000.0):
    """(omega, axis) per rotation pair of a head, omega in float64 (CPU)."""
    omegas, axis = [], []
    for a, d in enumerate(axes_dim):
        i = torch.arange(d // 2, dtype=torch.float64)
        omegas.append(float(theta) ** (-2.0 * i / d))
        axis.append(torch.full((d // 2,), a, dtype=torch.long))
    return torch.cat(omegas), torch.cat(axis)


def axis_pairs(axes_dim: Sequence[int], axis: int) -> slice:
    """the rotation pairs of one RoPE axis, as a slice of the pairs of a head"""
    start = sum(d // 2 for d in axes_dim[:axis])
    return slice(start, start + axes_dim[axis] // 2)


def rotation(shift: float, omega: torch.Tensor, device, work: torch.dtype):
    """(cos, sin) of shift * omega: the angle in float64 on the CPU, the result in work on the device"""
    ang = float(shift) * omega
    return torch.cos(ang).to(device=device, dtype=work), torch.sin(ang).to(device=device, dtype=work)


def rotate_pairs(a: torch.Tensor, b: torch.Tensor, shift: float, omega: torch.Tensor, cs=None):
    """Rotate the pair halves a, b (..., n) by shift * omega (omega: (n,) float64 on the CPU). The angle is computed
    in float64 on the CPU, the rotation in float32 on the tensors' device (float64 arithmetic is missing on MPS and
    Intel XPU, and the model's keys are never float64 there); float64 halves (the CPU tests) rotate in float64.
    Returns the working dtype. RoPE composes: R(p + s) = R(s) R(p). cs: (cos, sin) from rotation() for the same shift,
    device and working dtype, when many tensors rotate by one shift (one copy to the device instead of one each)."""
    work = torch.float64 if a.dtype == torch.float64 else torch.float32
    c, s = cs if cs is not None else rotation(shift, omega, a.device, work)
    a, b = a.to(work), b.to(work)
    return a * c - b * s, a * s + b * c
