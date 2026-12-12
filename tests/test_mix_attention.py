"""Mix: the target's read of the cached reference K/V against a float64 softmax over every key (mix_attention.py).

The kernels are passed in as the node passes ComfyUI's and its own: `plain` is the model's attention with its output
projection, `lse` a fused kernel that also returns its log-sum-exp, `masked` the additive-mask fallback."""
import unittest

import torch

from test_model_reload import load_snapref

attention = load_snapref()._mix_attention
Group, RowClass = attention.Group, attention.RowClass

B, S, H, D = 4, 24, 3, 8
SIZES = (10, 14)   # two pictures
F64 = dict(dtype=torch.float64)


def tensors():
    g = torch.Generator().manual_seed(7)
    r = lambda *shape: torch.randn(*shape, generator=g, **F64)   # noqa: E731
    return {"q": r(B, S, H, D), "k": r(B, S, H, D), "v": r(B, S, H, D),
            "kr": r(1, sum(SIZES), H, D), "vr": r(1, sum(SIZES), H, D)}


def brute(t, per_row):
    """softmax over [picture keys; target keys]; per_row {row: {picture: bias}}, anything else is not read."""
    bias = torch.full((B, sum(SIZES)), float("-inf"), **F64)
    for row, pictures in per_row.items():
        for i, b in pictures.items():
            a = sum(SIZES[:i])
            bias[row, a:a + SIZES[i]] = b
    q, k, v = (t[n].transpose(1, 2) for n in ("q", "k", "v"))
    kr, vr = (t[n].expand(B, -1, -1, -1).transpose(1, 2) for n in ("kr", "vr"))
    logits = q @ torch.cat([kr, k], 2).transpose(-1, -2) * D ** -0.5
    full = torch.cat([bias, torch.zeros(B, S, **F64)], 1)[:, None, None, :]
    return (torch.softmax(logits + full, -1) @ torch.cat([vr, v], 2)).transpose(1, 2).reshape(B, S, H * D)


def plain(q, k, v):
    out = torch.softmax(q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) * D ** -0.5, -1) @ v.transpose(1, 2)
    return out.transpose(1, 2).reshape(q.shape[0], S, H * D)


def lse(q, k, v):
    """As _lse_attention: q, k, v [n, H, S, D] -> out [n, H, S, D], log-sum-exp [n, H, S, 1]."""
    logits = q @ k.transpose(-1, -2) * D ** -0.5
    return torch.softmax(logits, -1) @ v, torch.logsumexp(logits, -1, keepdim=True)


def no_lse(q, k, v):
    raise RuntimeError("no fused kernel")


def masked(q, k_t, v_t, kv_ref, sizes, biases):
    """As _masked_attention: the reference keys of the given sizes with one bias each, then the target keys."""
    k = torch.cat([kv_ref[0].expand(q.shape[0], -1, -1, -1), k_t], 1).transpose(1, 2)
    v = torch.cat([kv_ref[1].expand(q.shape[0], -1, -1, -1), v_t], 1).transpose(1, 2)
    mask = torch.zeros(k.shape[2], **F64)
    start = 0
    for size, bias in zip(sizes, biases):
        mask[start:start + size] = bias
        start += size
    out = torch.softmax(q.transpose(1, 2) @ k.transpose(-1, -2) * D ** -0.5 + mask, -1) @ v
    return out.transpose(1, 2).reshape(q.shape[0], S, H * D)


def forbidden(*a, **k):
    raise AssertionError("this kernel must not run here")


def group(index, bias=0.0, first=0):
    a = sum(SIZES[:index])
    return Group(index=index, a=a, b=a + SIZES[index], bias=bias, first=first)


def rows(*r):
    return torch.tensor(r)


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.t = tensors()

    def read(self, classes, block=12, **kernels):
        kw = {"plain": plain, "project": lambda x: x, "lse": lse, "masked": masked, **kernels}
        return attention.read(self.t["q"], self.t["k"], self.t["v"], (self.t["kr"], self.t["vr"]), classes, block, **kw)

    def close(self, out, per_row, scale=1.0):
        torch.testing.assert_close(out, brute(self.t, per_row) * scale, rtol=0, atol=1e-12)

    def test_positive_rows_read_every_picture_and_the_other_rows_only_the_target(self):
        out = self.read([RowClass(rows(0, 1), [group(0), group(1)]), RowClass(rows(2, 3), [])])
        self.close(out, {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}})

    def test_pictures_at_strength_one_need_no_fused_kernel(self):
        out = self.read([RowClass(rows(0, 1), [group(0), group(1)]), RowClass(rows(2, 3), [])], lse=forbidden, masked=forbidden)
        self.close(out, {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}})

    def test_a_picture_at_another_strength_gets_its_log_bias(self):
        out = self.read([RowClass(rows(0, 1), [group(0), group(1, bias=-0.1625)]), RowClass(rows(2, 3), [])])
        self.close(out, {0: {0: 0, 1: -0.1625}, 1: {0: 0, 1: -0.1625}})

    def test_negative_rows_can_read_the_pictures_with_their_own_bias(self):
        out = self.read([RowClass(rows(0, 1), [group(0), group(1)]), RowClass(rows(2, 3), [group(0, -0.7), group(1, -0.7)])])
        self.close(out, {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}, 2: {0: -0.7, 1: -0.7}, 3: {0: -0.7, 1: -0.7}})

    def test_one_class_for_every_row_needs_no_row_selection(self):
        out = self.read([RowClass(None, [group(0, bias=0.4)])])
        self.close(out, {r: {0: 0.4} for r in range(B)})

    def test_a_style_picture_is_not_read_before_its_first_block(self):
        classes = [RowClass(rows(0, 1), [group(0), group(1, first=10)]), RowClass(rows(2, 3), [])]
        self.close(self.read(classes, block=9), {0: {0: 0}, 1: {0: 0}})
        self.close(self.read(classes, block=10), {0: {0: 0, 1: 0}, 1: {0: 0, 1: 0}})

    def test_strengths_work_without_a_fused_kernel(self):
        out = self.read([RowClass(rows(0, 1), [group(0, 0.5), group(1, -0.3)]), RowClass(rows(2, 3), [])], lse=no_lse)
        self.close(out, {0: {0: 0.5, 1: -0.3}, 1: {0: 0.5, 1: -0.3}})

    def test_a_class_computed_on_its_own_rows_tells_the_caller_whether_it_reads(self):
        from contextlib import contextmanager
        seen = []

        @contextmanager
        def scope(reading):
            seen.append(("in", reading))
            yield
            seen.append(("out", reading))

        self.read([RowClass(rows(0, 1), [group(0, bias=0.0)]), RowClass(rows(2, 3), [])], scope=scope)
        self.assertEqual(seen, [("in", True), ("out", True), ("in", False), ("out", False)])
        seen.clear()
        self.read([RowClass(None, [group(0, bias=0.0)])], scope=scope)   # one class for the whole batch: nothing to switch
        self.assertEqual(seen, [])

    def test_the_result_goes_through_the_output_projection_once(self):
        classes = [RowClass(rows(0, 1), [group(0, bias=0.5)]), RowClass(rows(2, 3), [])]
        out = self.read(classes, plain=lambda q, k, v: plain(q, k, v) * 2.0, project=lambda x: x * 2.0)
        self.close(out, {0: {0: 0.5}, 1: {0: 0.5}}, scale=2.0)


class RealKernelTests(unittest.TestCase):
    """The same read with the node's own kernels. Without CUDA _lse_attention reports no fused kernel, so strengths
    go through _masked_attention: the path Mac and CPU users run."""

    def test_strengths_match_through_the_nodes_own_kernels(self):
        snapref = load_snapref()
        t = {name: value.float() for name, value in tensors().items()}
        classes = [RowClass(rows(0, 1), [group(0, 0.5), group(1, -0.3)]), RowClass(rows(2, 3), [group(0, -0.7)])]
        out = attention.read(t["q"], t["k"], t["v"], (t["kr"], t["vr"]), classes, 12, plain=plain, project=lambda x: x,
                             lse=snapref._lse_attention, masked=snapref._masked_attention)
        want = brute(tensors(), {0: {0: 0.5, 1: -0.3}, 1: {0: 0.5, 1: -0.3}, 2: {0: -0.7}, 3: {0: -0.7}})
        torch.testing.assert_close(out.double(), want, rtol=0, atol=1e-5)


class ClassTests(unittest.TestCase):
    def test_classes_carry_the_key_span_and_first_block_of_every_picture(self):
        pos, neg = attention.make_classes([([0], [(0, 0.0), (1, -0.5)]), ([1], [])], spans=[(0, 10), (10, 24)],
                                          firsts=[0, 10], batch=2, device="cpu")
        self.assertEqual(pos.rows.tolist(), [0])
        self.assertEqual(neg.rows.tolist(), [1])
        self.assertEqual(neg.groups, [])
        self.assertEqual([(g.index, g.a, g.b, g.bias, g.first) for g in pos.groups], [(0, 0, 10, 0.0, 0), (1, 10, 24, -0.5, 10)])

    def test_a_class_that_covers_the_batch_selects_no_rows(self):
        (only,) = attention.make_classes([([0, 1], [(0, 0.0)])], spans=[(0, 10)], firsts=[0], batch=2, device="cpu")
        self.assertIsNone(only.rows)


if __name__ == "__main__":
    unittest.main()
