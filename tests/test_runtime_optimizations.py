"""Tests for SnapRef v3 runtime memory and per-block optimizations."""
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_branches import BranchModel, write_adapter
from test_model_reload import load_snapref

snapref = load_snapref()


def _exact_softmax(q, k_t, v_t, kr, vr, sizes, biases, rows=None, row_biases=None):
    """Float64 exact reference for _weighted_attention / _rows_attention."""
    B, S, H, D = q.shape
    R = kr.shape[1]
    q64, kt64, vt64 = q.double().transpose(1, 2), k_t.double().transpose(1, 2), v_t.double().transpose(1, 2)
    kr64 = kr.double().expand(B, -1, -1, -1).transpose(1, 2)
    vr64 = vr.double().expand(B, -1, -1, -1).transpose(1, 2)
    k = torch.cat([kr64, kt64], dim=2)
    v = torch.cat([vr64, vt64], dim=2)
    mask = torch.zeros(B, 1, 1, R + S, dtype=torch.float64)
    start = 0
    for sz, b in zip(sizes, biases):
        mask[:, :, :, start:start + sz] = b
        start += sz
    if rows is not None:
        sel = set(rows)
        for r in range(B):
            if r not in sel:
                mask[r, :, :, :R] = float("-inf")
        if row_biases is not None:
            for r, rb in zip(rows, row_biases):
                mask[r, :, :, :R] += rb
    logits = q64 @ k.transpose(-1, -2) * (D ** -0.5) + mask
    out = torch.softmax(logits, dim=-1) @ v
    return out.transpose(1, 2).reshape(B, S, H * D)


class ReleaseRefCastTests(unittest.TestCase):
    def tearDown(self):
        snapref._STATE.update(snapref._IDLE)
        snapref._REF_ROWS_CACHE.clear()

    def test_release_ref_cast_drops_only_ref_stream_and_ref_branches(self):
        with tempfile.TemporaryDirectory() as d:
            ad = snapref._Adapter(write_adapter(d))
            model = BranchModel()
            ad.install(model)
            x = torch.ones(1, 2)
            snapref._STATE.update(snapref._IDLE, adapter=ad, stream="ref", branches=("style", "style_tgt"))
            model.blocks[0].self_attn.q_proj(x)
            model.blocks[0].mlp(x)
            snapref._STATE.update(snapref._IDLE, adapter=ad, stream="tgt", branches=("style", "style_tgt"), reads_ref=True)
            model.blocks[0].self_attn.q_proj(x)
            model.blocks[0].mlp(x)
            snapref._STATE.update(snapref._IDLE)

            self.assertTrue(any(k[1] == "ref" for k in ad._cast))
            self.assertTrue(any(k[1] == "branch" and k[2] == "style" for k in ad._cast))
            self.assertTrue(any(k[1] == "tgt" for k in ad._cast))
            self.assertTrue(any(k[1] == "branch" and k[2] == "style_tgt" for k in ad._cast))

            ad.release_ref_cast()

            self.assertFalse(any(k[1] == "ref" for k in ad._cast))
            self.assertFalse(any(k[1] == "branch" and k[2] == "style" for k in ad._cast))
            self.assertTrue(any(k[1] == "tgt" for k in ad._cast))
            self.assertTrue(any(k[1] == "branch" and k[2] == "style_tgt" for k in ad._cast))


class TargetBranchSlicingTests(unittest.TestCase):
    def tearDown(self):
        snapref._STATE.update(snapref._IDLE)
        snapref._REF_ROWS_CACHE.clear()

    def test_target_branch_slices_only_ref_rows_all_rows_and_checks_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            ad = snapref._Adapter(write_adapter(d))
            model = BranchModel()
            ad.install(model)
            x = torch.arange(8, dtype=torch.float32).reshape(4, 2)
            # Subset of rows
            snapref._STATE.update(snapref._IDLE, adapter=ad, stream="tgt", branches=("style_tgt",),
                                  reads_ref=True, ref_rows=[1, 3])
            out = model.blocks[0].mlp(x)
            torch.testing.assert_close(out[0], torch.zeros(2))
            torch.testing.assert_close(out[2], torch.zeros(2))
            for row in (1, 3):
                torch.testing.assert_close(out[row], torch.full((2,), float(x[row].sum()) * 7.0))
            self.assertIn(((1, 3), x.device), snapref._REF_ROWS_CACHE)

            # All rows fast path
            snapref._STATE.update(snapref._IDLE, adapter=ad, stream="tgt", branches=("style_tgt",),
                                  reads_ref=True, ref_rows=[0, 1, 2, 3])
            out_all = model.blocks[0].mlp(x)
            for row in range(4):
                torch.testing.assert_close(out_all[row], torch.full((2,), float(x[row].sum()) * 7.0))

            # Empty ref_rows skips computation
            snapref._STATE.update(snapref._IDLE, adapter=ad, stream="tgt", branches=("style_tgt",),
                                  reads_ref=True, ref_rows=[])
            torch.testing.assert_close(model.blocks[0].mlp(x), torch.zeros(4, 2))

            # Out-of-bounds ref_rows raises RuntimeError
            snapref._STATE.update(snapref._IDLE, adapter=ad, stream="tgt", branches=("style_tgt",),
                                  reads_ref=True, ref_rows=[0, 5])
            with self.assertRaises(RuntimeError):
                model.blocks[0].mlp(x)


class QueryFoldingTests(unittest.TestCase):
    def test_lse_shared_matches_per_row_and_keeps_ref_batch_1(self):
        g = torch.Generator().manual_seed(11)
        B, S, R, H, D = 3, 12, 16, 4, 8
        q = torch.randn(B, H, S, D, generator=g, dtype=torch.float64)
        kr = torch.randn(1, H, R, D, generator=g, dtype=torch.float64)
        vr = torch.randn(1, H, R, D, generator=g, dtype=torch.float64)
        seen_k_batches = []

        def fake_lse(qq, kk, vv):
            seen_k_batches.append(kk.shape[0])
            logits = qq @ kk.transpose(-1, -2) * (D ** -0.5)
            return torch.softmax(logits, -1) @ vv, torch.logsumexp(logits, -1, keepdim=True)

        out, lse = snapref._lse_shared(q, kr, vr, fake_lse)
        self.assertEqual(seen_k_batches, [1])
        want_out, want_lse = fake_lse(q, kr.expand(B, -1, -1, -1), vr.expand(B, -1, -1, -1))
        torch.testing.assert_close(out, want_out, rtol=0, atol=1e-12)
        torch.testing.assert_close(lse, want_lse, rtol=0, atol=1e-12)

    def test_weighted_and_rows_attention_match_exact_softmax_with_unexpanded_ref_kv(self):
        g = torch.Generator().manual_seed(19)
        B, S, H, D = 4, 10, 2, 8
        sizes = [6, 8]
        R = sum(sizes)
        q = torch.randn(B, S, H, D, generator=g, dtype=torch.float64)
        kt = torch.randn(B, S, H, D, generator=g, dtype=torch.float64)
        vt = torch.randn(B, S, H, D, generator=g, dtype=torch.float64)
        kr = torch.randn(1, R, H, D, generator=g, dtype=torch.float64)
        vr = torch.randn(1, R, H, D, generator=g, dtype=torch.float64)
        ref_batches = []

        def fake_lse(qq, kk, vv):
            if kk.shape[2] in sizes:
                ref_batches.append(kk.shape[0])
            logits = qq @ kk.transpose(-1, -2) * (D ** -0.5)
            return torch.softmax(logits, -1) @ vv, torch.logsumexp(logits, -1, keepdim=True)

        with patch.object(snapref, "_lse_attention", side_effect=fake_lse):
            # 1) _weighted_attention with mixed zero and non-zero biases
            ref_batches.clear()
            out_w = snapref._weighted_attention(q, kt, vt, (kr, vr), sizes, [0.0, -0.4])
            want_w = _exact_softmax(q, kt, vt, kr, vr, sizes, [0.0, -0.4])
            torch.testing.assert_close(out_w, want_w, rtol=0, atol=1e-12)
            self.assertEqual(ref_batches, [1])

            # 2) _rows_attention subset with row_biases
            ref_batches.clear()
            out_sub = snapref._rows_attention(q, kt, vt, (kr, vr), sizes, [0.3, -0.2], [0, 2, 3], row_biases=[0.0, -0.5, -0.5])
            want_sub = _exact_softmax(q, kt, vt, kr, vr, sizes, [0.3, -0.2], rows=[0, 2, 3], row_biases=[0.0, -0.5, -0.5])
            torch.testing.assert_close(out_sub, want_sub, rtol=0, atol=1e-6)
            self.assertEqual(ref_batches, [1, 1])

            # 3) _rows_attention all-rows fast path with pre-built tensors
            ref_batches.clear()
            rows_all = [0, 1, 2, 3]
            rb_all = [0.0, 0.0, -0.7, -0.7]
            out_all = snapref._rows_attention(
                q, kt, vt, (kr, vr), sizes, [0.0, 0.25], rows_all, row_biases=rb_all,
                sel=torch.tensor(rows_all, dtype=torch.long),
                row_biases_t=torch.tensor(rb_all, dtype=torch.float32).view(-1, 1, 1, 1),
            )
            want_all = _exact_softmax(q, kt, vt, kr, vr, sizes, [0.0, 0.25], rows=rows_all, row_biases=rb_all)
            torch.testing.assert_close(out_all, want_all, rtol=0, atol=1e-6)
            self.assertEqual(ref_batches, [1, 1])

        # Mix attention with None kv_ref when no group is active (style-only early block)
        attn = snapref._mix_attention
        called_plain = []
        plain_out = attn.read(
            q, kt, vt, None, [attn.RowClass(None, [attn.Group(0, 0, R, 0.5, first=10)])], block=5,
            plain=lambda a, b, c: (called_plain.append(True), a.reshape(B, S, H * D))[1],
            project=lambda x: x, lse=fake_lse, masked=None,
        )
        self.assertEqual(called_plain, [True])
        self.assertEqual(plain_out.shape, (B, S, H * D))


class MemoryHooksAndMakeRoomTests(unittest.TestCase):
    def tearDown(self):
        snapref._BUSY = 0
        snapref._PENDING_UNLOAD = False
        snapref._REF_ROWS_CACHE.clear()

    def test_in_use_free_memory_and_make_room(self):
        comfy = ModuleType("comfy")
        mm = ModuleType("comfy.model_management")
        free = {"bytes": 10 ** 9}
        asked = []
        mm.unload_all_models = lambda *a, **k: None
        mm.soft_empty_cache = lambda force=False: None
        mm.get_free_memory = lambda device=None, torch_free_too=False: free["bytes"]
        mm.free_memory = lambda memory_required, device, keep_loaded=[], **k: asked.append((memory_required, keep_loaded))
        mm.current_loaded_models = []
        comfy.model_management = mm

        class FakeAdapter:
            def __init__(self):
                self.cache = {"k": ([(torch.ones(1, 2), torch.ones(1, 2))], [2])}
                self._cast = {(0, "tgt", "cuda", torch.bfloat16): (torch.ones(1), torch.ones(1))}
                self.released = 0

            def release(self):
                self.released += 1
                self._cast.clear()

        ad = FakeAdapter()
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.model_management": mm}), \
             patch.dict(snapref._adapters, {"a": ad}, clear=True):
            snapref._hook_memory_release()
            # Inside _in_use: soft_empty_cache(True) and free_memory are ignored, unload_all_models is deferred
            with snapref._in_use():
                mm.soft_empty_cache(True)
                mm.free_memory(10 ** 12, "cuda")
                self.assertTrue(ad.cache and ad._cast)
                mm.unload_all_models()
                self.assertTrue(ad.cache)
                self.assertTrue(snapref._PENDING_UNLOAD)
            self.assertFalse(ad.cache)
            self.assertFalse(ad._cast)
            self.assertFalse(snapref._PENDING_UNLOAD)

            # Exception inside _in_use still resets _BUSY and drains deferred unload
            ad.cache["k"] = ([(torch.ones(1, 2), torch.ones(1, 2))], [2])
            with self.assertRaises(ValueError):
                with snapref._in_use():
                    mm.unload_all_models()
                    raise ValueError("boom")
            self.assertEqual(snapref._BUSY, 0)
            self.assertFalse(snapref._PENDING_UNLOAD)
            self.assertFalse(ad.cache)

            # Outside _in_use: soft_empty_cache(True) drops caches
            ad.cache["k"] = ([(torch.ones(1, 2), torch.ones(1, 2))], [2])
            mm.soft_empty_cache(True)
            self.assertFalse(ad.cache)

            # Outside _in_use: free_memory ignores CPU, for_dynamic=True, and fits-as-is; releases when short or device=None
            ad._cast[(0, "tgt", "cuda", torch.bfloat16)] = (torch.ones(1), torch.ones(1))
            mm.free_memory(10 ** 12, "cpu")
            mm.free_memory(10 ** 12, "cuda", for_dynamic=True)
            mm.free_memory(10 ** 6, "cuda")
            self.assertEqual(ad.released, 0)
            mm.free_memory(10 ** 12, "cuda")
            self.assertEqual(ad.released, 1)
            ad._cast[(0, "tgt", "cuda", torch.bfloat16)] = (torch.ones(1), torch.ones(1))
            mm.free_memory(10 ** 12, None)
            self.assertEqual(ad.released, 2)

            # make_room keeps sampled diffusion model (including torch.compile _orig_mod) and skips when keep is empty
            dm = SimpleNamespace(blocks=[SimpleNamespace(self_attn=SimpleNamespace(k_proj=SimpleNamespace(out_features=128))) for _ in range(4)])
            compiled_dm = SimpleNamespace(_orig_mod=dm)
            held = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(diffusion_model=compiled_dm)))
            other = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(diffusion_model=object())))
            mm.current_loaded_models = [other]
            asked.clear()
            snapref._make_room(dm, "cuda", 10 ** 12)   # keep is empty -> must NOT call free_memory
            self.assertEqual(asked, [])
            mm.current_loaded_models = [other, held]
            snapref._make_room(dm, "cuda", 10 ** 6)
            self.assertEqual(asked, [])
            snapref._make_room(dm, "cuda", 10 ** 12)
            self.assertEqual(asked, [(10 ** 12, [held])])
            snapref._make_room(dm, "cpu", 10 ** 12)
            self.assertEqual(len(asked), 1)
            # Single-ref estimate does not double-count extra concat buffer
            lat = torch.zeros(1, 16, 1, 16, 16)
            one = snapref._estimate_kv_bytes(dm, [lat], torch.bfloat16)
            two = snapref._estimate_kv_bytes(dm, [lat, lat], torch.bfloat16)
            self.assertEqual(one, 4 * 2 * 128 * 2 * 64)
            self.assertEqual(two, one * 3)


class MixSparseEarlyBlocksTests(unittest.TestCase):
    def test_concat_kv_handles_sparse_none_blocks(self):
        k1, v1 = torch.ones(1, 3, 2, 4), torch.ones(1, 3, 2, 4)
        k2, v2 = torch.full((1, 5, 2, 4), 2.0), torch.full((1, 5, 2, 4), 2.0)
        rec_char = [(k1.clone(), v1.clone()) for _ in range(4)]
        rec_style = [None, None, (k2.clone(), v2.clone()), (k2.clone(), v2.clone())]
        joined = snapref._concat_kv([rec_char, rec_style])
        self.assertEqual(joined[0][0].shape[1], 3)
        self.assertEqual(joined[1][0].shape[1], 3)
        self.assertEqual(joined[2][0].shape[1], 8)
        self.assertEqual(joined[3][0].shape[1], 8)

        rec_style_only = [None, None, (k2.clone(), v2.clone()), (k2.clone(), v2.clone())]
        moved, _ = snapref._move_kv((rec_style_only, [(0, 5)]), torch.device("cpu"))
        self.assertIsNone(moved[0])
        self.assertEqual(moved[2][0].shape[1], 5)

    def test_mix_encode_orders_char_style_vs_style_char(self):
        """End-to-end Mix wrapper: [char, style] omits style K/V in early blocks; [style, char] keeps spans aligned."""
        n_blocks = 28
        seen_rf = []

        def fake_encode(ad, dm, lat, ctx, hw, mode, record_from=0):
            seen_rf.append((mode, record_from))
            tok = 3 if mode == "char" else 5
            return [None if b < record_from else (torch.full((1, tok, 2, 4), float(tok)),
                                                  torch.full((1, tok, 2, 4), float(tok)))
                    for b in range(n_blocks)]

        blocks = [SimpleNamespace(self_attn=SimpleNamespace(forward=lambda *a, **k: None)) for _ in range(n_blocks)]
        dm = SimpleNamespace(blocks=blocks, preprocess_text_embeds=lambda c, i, w: c)
        ad = SimpleNamespace(cache={}, install=lambda m: None, branches_for=lambda m: (), release_ref_cast=lambda: None)
        lat_c, lat_s = torch.zeros(1, 16, 1, 4, 4), torch.zeros(1, 16, 1, 4, 4)
        cond = (torch.zeros(1, 1, 4), {})
        x = torch.zeros(1, 16, 1, 4, 4)

        for modes, expected_rf, expected_early_len in (
            (["char", "style"], [("char", 0), ("style", 10)], 3),
            (["style", "char"], [("style", 0), ("char", 0)], 8),
        ):
            seen_rf.clear()
            ad.cache.clear()
            called_state = {}
            def fake_exec(*a, **k):
                called_state["kv"] = dm.blocks[0].self_attn._snapref_mix.kv
                called_state["classes"] = dm.blocks[0].self_attn._snapref_mix.classes
                return x
            fake_exec.class_obj = dm

            with patch.object(snapref, "_encode_reference", side_effect=fake_encode):
                # Use _mix.make_engine's real apply path by stubbing _encode_image / _adapters / clip
                ad.block_indices = set(range(n_blocks))
                ad.check_mode = lambda m, l: None
                ad.meta = {}
                model = SimpleNamespace(
                    clone=lambda: model,
                    get_model_object=lambda name: dm,
                    get_wrappers=lambda *a: [],
                    remove_wrappers_with_key=lambda *a: None,
                    add_wrapper_with_key=lambda kind, key, fn: model.wrappers.setdefault(kind, {}).setdefault(key, []).append(fn),
                    wrappers={},
                )
                clip = SimpleNamespace(tokenize=lambda s: s, encode_from_tokens_scheduled=lambda t: [cond])
                pics = [(torch.zeros(1, 8, 8, 3), m, 1.0) for m in modes]
                with patch.object(snapref._mix.folder_paths, "get_full_path_or_raise", return_value="ad", create=True), \
                     patch.dict(snapref._adapters, {"ad": ad}, clear=True), \
                     patch.object(snapref, "_adapter_block_map", return_value=tuple(range(n_blocks))), \
                     patch.object(snapref, "_require_comfyui"), \
                     patch.object(snapref, "_encode_image", side_effect=[(lat_c, (8, 8)), (lat_s, (8, 8))]), \
                     patch.object(snapref._mix.comfy.patcher_extension, "WrappersMP",
                                  SimpleNamespace(DIFFUSION_MODEL="dm", OUTER_SAMPLE="out"), create=True):
                    mix_apply = snapref._mix.make_engine(snapref, snapref._mix_rules, snapref._mix_attention)
                    patched = mix_apply(model, clip, None, "ad.safetensors", pics, fidelity=1.0)
                wfn = patched.wrappers["dm"][snapref.WRAPPER_KEY][0]
                wfn(fake_exec, x, torch.zeros(1), cond[0], transformer_options={"cond_or_uncond": [0]})

            self.assertEqual(seen_rf, expected_rf)
            self.assertEqual(called_state["kv"][0][0].shape[1], expected_early_len)
            self.assertEqual(called_state["kv"][10][0].shape[1], 8)


if __name__ == "__main__":
    unittest.main()
