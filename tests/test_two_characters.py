"""The two-characters check: every character picture is a different character (two at most). cs is read in the
adapter's own "duo" mode (its embedding row and its branches, as trained), char in "char_duo" (the char row, the
same branches); a style picture stays style. Off, nothing changes."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import test_branches
from test_branches import BranchModel, ModuleExecutor, encode, fake_encoder_model, write_adapter

snapref = test_branches.snapref   # the module its helpers (ModuleExecutor) look at: every load_snapref() is a new one
simple = snapref._simple

Q_PROJ, MLP = "blocks.0.self_attn.q_proj", "blocks.0.mlp"
ROWS = {"cs": 1.0, "char": 2.0, "duo": 3.0}   # the value of each mode's embedding row


def write_duo_adapter(directory, name="snapref_v3.safetensors", modes=("cs", "char", "duo"), tgt_module=None):
    """Stream LoRAs on q_proj, a reference branch duo_ref on q_proj and a target branch duo_tgt on mlp (or on
    tgt_module), mode duo."""
    MLP = tgt_module or "blocks.0.mlp"   # noqa: N806
    tensors = {}
    for stream, value in (("ref", 2.0), ("tgt", 3.0)):
        root = f"anima_ref_kv.{stream}.{Q_PROJ}."
        tensors.update({root + "lora_down": torch.ones(1, 2), root + "lora_up": torch.full((2, 1), value),
                        root + "alpha": torch.tensor(0.5)})
    for branch, module, up in (("duo_ref", Q_PROJ, 5.0), ("duo_tgt", MLP, 7.0)):
        root = f"anima_ref_kv.branch.{branch}.{module}."
        tensors.update({root + "down": torch.ones(2, 2), root + "up": torch.full((2, 2), up), root + "alpha": torch.tensor(1.0)})
    tensors["anima_ref_kv.mode_embed"] = torch.tensor([[ROWS[m]] * 2 for m in modes])
    spec = lambda stream, target: {"stream": stream, "modes": ["duo"], "rank": 2, "alpha": 1.0, "targets": [target],  # noqa: E731
                                   "combine": "add"}
    meta = {"format": "anima_ref_kv/1", "modes": list(modes),
            "branches": {"duo_ref": spec("ref", "self_attn.q_proj"), "duo_tgt": spec("tgt", MLP.split(".", 2)[2])}}
    path = str(Path(directory) / name)
    tensors = {k: v.to(torch.bfloat16) if k.endswith(("down", "up")) else v for k, v in tensors.items()}
    save_file(tensors, path, metadata={"anima_ref_kv": json.dumps(meta)})
    return path


class Case(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name
        self.addCleanup(snapref._STATE.update, adapter=None, stream=None, branches=(), reads_ref=False, ref_rows=None)
        self.duo = snapref._Adapter(write_duo_adapter(self.dir))
        self.plain = snapref._Adapter(write_adapter(self.dir, name="snapref_v2a.safetensors", branches=False))
        self.style = snapref._Adapter(write_adapter(self.dir, name="snapref_v2s_pre.safetensors"))


class RuleTests(Case):
    def test_the_check_changes_the_mode_of_a_character_picture_only(self):
        self.assertEqual([snapref.duo_mode(m) for m in ("cs", "char", "style")], ["duo", "char_duo", "style"])
        self.assertEqual([snapref.duo_mode(m, False) for m in ("cs", "char", "style")], ["cs", "char", "style"])

    def test_one_picture_per_character_two_at_most(self):
        for count in (0, 1, 2):
            snapref.check_duo(count)
        with self.assertRaisesRegex(ValueError, "one picture per character, 2 at most \\(3 given\\)"):
            snapref.check_duo(3)

    def test_mix_pictures_keep_their_style_pictures(self):
        out = snapref.duo_pictures([("a", "char", 1.0), ("s", "style", 0.5), ("b", "cs", 1.0)])
        self.assertEqual(out, [("a", "char_duo", 1.0), ("s", "style", 0.5), ("b", "duo", 1.0)])
        with self.assertRaisesRegex(ValueError, "2 at most"):
            snapref.duo_pictures([("a", "char", 1.0), ("b", "char", 1.0), ("c", "cs", 1.0), ("s", "style", 1.0)])
        snapref.duo_pictures([("a", "char", 1.0), ("b", "char", 1.0)] + [("s", "style", 1.0)] * 4)   # style: any number


class AdapterTests(Case):
    def test_both_modes_run_the_two_character_branches(self):
        for mode in ("duo", "char_duo"):
            self.assertEqual(self.duo.branches_for(mode), ("duo_ref", "duo_tgt"))
        for mode in ("cs", "char"):
            self.assertEqual(self.duo.branches_for(mode), ())

    def test_the_embedding_row_is_duo_for_cs_and_char_for_char(self):
        self.assertEqual([self.duo.row_mode(m) for m in ("cs", "char", "style", "duo", "char_duo")],
                         ["cs", "char", "style", "duo", "char"])

    def test_an_adapter_without_the_branch_says_so(self):
        for mode in ("duo", "char_duo"):
            self.duo.check_mode(mode, "snapref_v3.safetensors")
            for ad, label in ((self.plain, "snapref_v2a.safetensors"), (self.style, "snapref_v2s_pre.safetensors")):
                with self.assertRaisesRegex(ValueError, f"{label} has no 2-character branch"):
                    ad.check_mode(mode, label)

    def test_a_listed_mode_without_branch_weights_is_not_enough(self):
        path = write_adapter(self.dir, name="odd.safetensors", branches=False, modes=["cs", "char", "duo"])
        with self.assertRaisesRegex(ValueError, "no 2-character branch"):
            snapref._Adapter(path).check_mode("duo", "odd.safetensors")

    def test_the_reference_is_encoded_with_that_row_and_the_reference_branch(self):
        seen = []

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()

            def forward(self, x, t_emb, *args, **kwargs):
                seen.append((float(t_emb.flatten()[0]), snapref._STATE["stream"], snapref._STATE["branches"]))
                return x

        dm = fake_encoder_model(Block())
        both = ("duo_ref", "duo_tgt")
        for mode, want in (("duo", (ROWS["duo"], "ref", both)), ("char_duo", (ROWS["char"], "ref", both)),
                           ("cs", (ROWS["cs"], "ref", ())), ("char", (ROWS["char"], "ref", ()))):
            seen.clear()
            snapref._encode_reference(self.duo, dm, torch.zeros(1, 2, 1, 2, 2), None, (4, 4), mode)
            self.assertEqual(seen, [want], mode)
        self.assertEqual(snapref._STATE["branches"], ())


class WrapperTests(Case):
    Q, DELTA = 0.5 * 3.0 * 2, 0.5 * 7.0 * 4   # tgt stream LoRA on q_proj; duo_tgt on mlp (x = ones)

    def call(self, ad, mode, flags=(0, 1), calls=None):
        wrapper = snapref._make_wrapper(ad, [torch.ones(1, 2)], (torch.ones(1, 1, 2), {}), mode, False)
        B = len(flags)
        with patch.object(snapref, "_encode_reference", side_effect=encode):
            return wrapper(ModuleExecutor(BranchModel(), [] if calls is None else calls), torch.ones(B, 2), torch.zeros(B),
                           torch.zeros(B, 1, 2), transformer_options={"cond_or_uncond": list(flags)})

    def test_the_target_branch_runs_only_in_the_rows_that_read_the_pictures(self):
        for mode in ("duo", "char_duo"):
            calls = []
            out = self.call(self.duo, mode, calls=calls)
            want = torch.tensor([[self.Q, self.Q, self.DELTA, self.DELTA], [self.Q, self.Q, 0.0, 0.0]])
            torch.testing.assert_close(out, want)
            self.assertEqual(calls, [(1, ("duo_ref", "duo_tgt"), True, None), (1, (), False, None)])

    def test_with_the_check_off_the_adapter_computes_what_a_plain_one_does(self):
        for mode in ("cs", "char"):
            calls = []
            out = self.call(self.duo, mode, calls=calls)
            self.assertTrue(torch.equal(out, self.call(self.plain, mode)))
            self.assertTrue(all(c[1] == () for c in calls), calls)


class SplitAttention(torch.nn.Module):
    """Just enough of the self-attention for the Mix patch: q, k, v from x and an output projection (hooked)."""
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(2, 2, bias=False)
        self.output_proj = torch.nn.Linear(2, 2, bias=False)
        for module in (self.q_proj, self.output_proj):
            torch.nn.init.zeros_(module.weight)
        self.output_dropout = torch.nn.Identity()

    def compute_qkv(self, x, context=None, rope_emb=None, transformer_options={}):
        t = x.reshape(x.shape[0], -1, 1, 2)   # [B, S, H = 1, D = 2]
        return t, t, t

    def compute_attention(self, q, k, v, transformer_options={}):
        return self.output_dropout(self.output_proj(q.reshape(q.shape[0], q.shape[1], -1)))

    def forward(self, x, context=None, rope_emb=None, transformer_options={}):
        return self.compute_attention(*self.compute_qkv(x), transformer_options=transformer_options)


class MixSplitBatchTests(Case):
    """Mix computes every row class on its own rows. The target branch on the output projection must follow the
    class; with the row list of the whole batch it reached past the part (a CUDA assert that ended ComfyUI)."""
    DELTA = 0.5 * 7.0 * 2 * 2   # duo_tgt on output_proj for x = ones: down -> 2, up 7 x 2, scale 0.5

    def setUp(self):
        super().setUp()
        self.ad = snapref._Adapter(write_duo_adapter(self.dir, name="split.safetensors",
                                                     tgt_module="blocks.0.self_attn.output_proj"))
        self.dm = torch.nn.Module()
        block = torch.nn.Module()
        block.self_attn = SplitAttention()
        self.dm.blocks = torch.nn.ModuleList([block])
        self.ad.install(self.dm)
        self.engine = snapref._mix_apply
        self.engine.install(self.dm)
        self.addCleanup(self.engine.set_read, self.dm, None)

    def run_split(self, reading, others):
        attention = snapref._mix_attention
        classes = attention.make_classes([(reading, [(0, 0.0)]), (others, [])], [(0, 3)], [0], 2, torch.device("cpu"))
        kv = (torch.ones(1, 3, 1, 2), torch.ones(1, 3, 1, 2))
        self.engine.set_read(self.dm, SimpleNamespace(kv=[kv], classes=classes))
        snapref._STATE.update(adapter=self.ad, stream="tgt", branches=("duo_ref", "duo_tgt"), reads_ref=True, ref_rows=reading)
        out = self.dm.blocks[0].self_attn(torch.ones(2, 1, 2))
        self.assertEqual((snapref._STATE["reads_ref"], snapref._STATE["ref_rows"]), (True, reading))   # restored
        return out

    def test_the_target_branch_follows_each_row_class(self):
        for reading, others in (([0], [1]), ([1], [0])):   # the negative row first is the order that crashed
            out = self.run_split(reading, others)
            torch.testing.assert_close(out[reading[0]], torch.full((1, 2), self.DELTA))
            torch.testing.assert_close(out[others[0]], torch.zeros(1, 2))

    def test_a_row_list_past_the_batch_is_a_python_error(self):
        snapref._STATE.update(adapter=self.ad, stream="tgt", branches=("duo_ref", "duo_tgt"), reads_ref=True, ref_rows=[1])
        with self.assertRaisesRegex(RuntimeError, "a target branch was given 1 batch rows"):
            self.dm.blocks[0].self_attn.output_proj(torch.ones(1, 1, 2))


class NodeTests(Case):
    def schemas(self):
        with patch.object(snapref.folder_paths, "get_filename_list", return_value=["snapref_v3.safetensors"], create=True), \
             patch.object(simple, "input_images", return_value=["a.png"]):
            return snapref.SnapRef.INPUT_TYPES(), snapref.SnapRefSimple.INPUT_TYPES(), snapref.SnapRefMixSockets.INPUT_TYPES()

    def test_the_check_is_the_last_input_of_every_node_and_off(self):
        for schema in self.schemas():
            self.assertEqual(list(schema["optional"])[-1], "two_characters")
            kind, spec = schema["optional"]["two_characters"]
            self.assertEqual((kind, spec["default"]), ("BOOLEAN", False))
            self.assertIn("DIFFERENT character", spec["tooltip"])
            self.assertIn("2-character branch", spec["tooltip"])

    def test_the_mode_lists_are_unchanged(self):
        advanced, easy, _ = self.schemas()
        self.assertEqual(advanced["required"]["mode"][0], ["cs", "char", "style"])
        self.assertEqual(easy["required"]["mode"][0], ["Character & Style", "Character", "Style", "Mix"])

    def run_simple(self, mode, pictures=("1.png",), **kw):
        captured, mixed = [], []

        class Model:
            def __init__(self): self.wrappers = {"diffusion": {}}
            def clone(self): return Model()
            def get_model_object(self, name): return object()
            def add_wrapper_with_key(self, kind, key, value): self.wrappers.setdefault(kind, {})[key] = [value]

        ad = SimpleNamespace(block_indices={0}, meta={}, check_mode=lambda mode, label: captured.append(("check", mode)))
        core = SimpleNamespace(
            _adapters={"adapter": ad}, _Adapter=None, _adapter_block_map=lambda *a: None, WRAPPER_KEY="snapref",
            _encode_image=lambda m, v, px, size: (px, None), mix_rules=snapref._mix_rules,
            _make_wrapper=lambda ad, lat, cond, mode, *a: captured.append(("read", mode, len(lat))) or "wrapper",
            mix_apply=lambda *a, **k: mixed.append((a[4], k)) or "mixed", duo_mode=snapref.duo_mode,
            check_duo=snapref.check_duo)
        cls = simple.make_simple_node(core)
        clip = SimpleNamespace(tokenize=lambda s: s, encode_from_tokens_scheduled=lambda t: [("condition", {})])
        extra = {f"reference_{i}": name for i, name in enumerate(pictures[1:], start=2)}
        with patch.object(simple.folder_paths, "get_full_path_or_raise", return_value="adapter", create=True), \
             patch.object(simple, "load_input_image", side_effect=lambda name: name), \
             patch.object(simple.comfy.patcher_extension, "WrappersMP",
                          SimpleNamespace(DIFFUSION_MODEL="diffusion", OUTER_SAMPLE="outer"), create=True):
            cls().apply(Model(), clip, None, "snapref_v3.safetensors", pictures[0], mode, 1.0, 1.0, **extra, **kw)
        return captured, mixed

    def test_the_simple_node_reads_in_the_two_character_mode(self):
        for mode, key in (("Character & Style", "duo"), ("Character", "char_duo"), ("Style", "style")):
            for pictures in (("1.png",), ("1.png", "2.png")):
                captured, _ = self.run_simple(mode, pictures, two_characters=True)
                self.assertEqual(captured, [("check", key), ("read", key, len(pictures))])

    def test_off_the_simple_node_reads_as_before(self):
        for mode, key in (("Character & Style", "cs"), ("Character", "char"), ("Style", "style")):
            for kw in ({}, {"two_characters": False}):
                captured, _ = self.run_simple(mode, ("1.png", "2.png", "3.png"), **kw)
                self.assertEqual(captured, [("check", key), ("read", key, 3)])

    def test_a_third_character_picture_is_an_error(self):
        for mode in ("Character & Style", "Character"):
            with self.assertRaisesRegex(ValueError, "one picture per character, 2 at most \\(3 given\\)"):
                self.run_simple(mode, ("1.png", "2.png", "3.png"), two_characters=True)
        self.run_simple("Style", ("1.png", "2.png", "3.png"), two_characters=True)   # style pictures: as before

    def test_mix_passes_the_check_to_the_engine(self):
        _, mixed = self.run_simple("Mix", ("1.png", "2.png"), two_characters=True)
        self.assertEqual([(m[0][0][1], m[0][1][1], m[1]) for m in mixed], [("char", "style", {"two_characters": True})])
        _, mixed = self.run_simple("Mix", ("1.png", "2.png"))
        self.assertEqual(mixed[0][1], {})   # off: the call older engines know

    def test_the_socket_node_passes_the_check_to_the_engine(self):
        calls = []
        cls = snapref._mix.make_node(lambda: ["a.safetensors"], lambda *a, **k: calls.append((len(a[4]), k)) or "m")
        picture = torch.zeros(1, 4, 4, 3)
        cls().apply("model", "clip", "vae", "a.safetensors", "Character", 1.0, 1.0, 1.0, character=picture,
                    character_2=picture, style=picture, two_characters=True)
        cls().apply("model", "clip", "vae", "a.safetensors", "Character", 1.0, 1.0, 1.0, character=picture)
        self.assertEqual(calls, [(3, {"two_characters": True}), (1, {})])

    def advanced(self, path, label, mode="cs", images=1, **kw):
        encoded = []
        picture = torch.zeros(1, 8, 8, 3)
        extra = {f"image_{i}": picture for i in range(2, images + 1)}
        with patch.object(snapref.folder_paths, "get_full_path_or_raise", return_value=path, create=True), \
             patch.object(snapref, "_encode_image", side_effect=lambda *a: encoded.append(a)), \
             patch.object(snapref, "_adapter_block_map", side_effect=lambda *a: None), \
             patch.object(snapref, "_require_comfyui", side_effect=lambda *a: None), \
             patch.dict(snapref._adapters, clear=True):
            model = SimpleNamespace(get_model_object=lambda name: object())
            try:
                snapref.SnapRef().apply(model, None, None, picture, label, mode, False, 1.0, two_characters=True, **extra, **kw)
            finally:
                self.encoded = encoded

    def test_the_advanced_node_refuses_what_was_never_trained_before_encoding(self):
        duo = write_duo_adapter(self.dir, name="again.safetensors")
        plain = write_adapter(self.dir, name="plain.safetensors", branches=False)
        for kw, message in (({"path": plain, "label": "snapref_v2a.safetensors"}, "has no 2-character branch"),
                            ({"path": duo, "label": "snapref_v3.safetensors", "images": 3}, "2 at most \\(3 given\\)"),
                            ({"path": duo, "label": "snapref_v3.safetensors", "images": 2, "multi_layout": "stitch"},
                             "set multi_layout to separate")):
            with self.assertRaisesRegex(ValueError, message):
                self.advanced(**kw)
            self.assertEqual(self.encoded, [])


class OfferedModesTests(Case):
    def test_every_character_mode_is_listed_until_a_measurement_closes_it(self):
        self.assertIn("cs", snapref.TWO_CHARACTER_MODES)   # what the branch was trained in
        self.assertLessEqual(set(snapref.TWO_CHARACTER_MODES), {"cs", "char", "mix"})

    def test_a_mode_outside_the_list_is_refused(self):
        with patch.object(snapref, "TWO_CHARACTER_MODES", ("cs",)):
            snapref.check_duo(2, "cs")
            for mode in ("char", "mix"):
                with self.assertRaisesRegex(ValueError, f"two characters is not available in mode {mode}"):
                    snapref.check_duo(1, mode)
            with self.assertRaisesRegex(ValueError, "not available in mode mix"):
                snapref.duo_pictures([("a", "char", 1.0), ("s", "style", 1.0)])


class AdapterInfoTests(Case):
    def test_the_route_says_which_files_have_the_branch(self):
        info = snapref._adapter_info
        info._cache.clear()
        names = {"snapref_v3.safetensors": True, "snapref_v2a.safetensors": False, "snapref_v2s_pre.safetensors": False}
        out = info.describe(list(names), lambda name: str(Path(self.dir) / name))
        self.assertEqual({name: entry["duo"] for name, entry in out.items()}, names)
        self.assertEqual(out["snapref_v3.safetensors"]["modes"], ["cs", "char", "duo"])


if __name__ == "__main__":
    unittest.main()
