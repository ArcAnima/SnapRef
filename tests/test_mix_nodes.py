"""Mix on the two nodes: the socket node SnapRef (Mix) and the Mix mode of the simple node. Both hand the same
[(picture, mode, strength)] list to one engine; what the engine computes is covered by test_mix_rules / _attention."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_model_reload import load_snapref

snapref = load_snapref()
simple = snapref._simple


def picture(n=1, value=0.0):
    return torch.full((n, 4, 4, 3), float(value))


class SocketNodeTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def apply(model, clip, vae, adapter, pictures, fidelity):
            self.calls.append((adapter, [(float(p.mean()), tuple(p.shape), mode, strength) for p, mode, strength in pictures], fidelity))
            return "mixed model"
        self.cls = snapref._mix.make_node(lambda: ["a.safetensors"], apply)

    def test_the_sockets_are_grouped_by_role_and_five_widgets_follow(self):
        schema = self.cls.INPUT_TYPES()
        self.assertEqual(list(schema["required"]), ["model", "clip", "vae", "adapter", "character_mode", "character_strength",
                                                    "style_strength", "fidelity"])
        self.assertEqual(list(schema["optional"]), ["character", "character_2", "style", "style_2", "two_characters"])
        for name in ("character", "character_2", "style", "style_2"):
            self.assertEqual(schema["optional"][name][0], "IMAGE")
        self.assertEqual(schema["required"]["character_mode"][0], ["Character", "Character & Style"])
        for name in ("character_strength", "style_strength"):
            spec = schema["required"][name][1]
            self.assertEqual((spec["default"], spec["min"], spec["max"]), (1.0, 0.0, 2.0))   # the simple node's scale
            self.assertIn("LINEAR", spec["tooltip"])
        self.assertEqual(schema["required"]["fidelity"][1]["default"], 1.0)

    def test_every_input_says_what_it_is_for(self):
        schema = self.cls.INPUT_TYPES()
        for section in schema.values():
            for name, spec in section.items():
                if name not in ("model", "clip", "vae", "adapter"):
                    self.assertTrue(spec[1].get("tooltip"), name)

    def test_character_and_style_pictures_reach_the_engine_with_their_mode_and_strength(self):
        out = self.cls().apply("model", "clip", "vae", "a.safetensors", "Character", 1.0, 0.8, 0.75,
                               character=picture(value=1), style=picture(value=2))
        self.assertEqual(out, ("mixed model",))
        self.assertEqual(self.calls, [("a.safetensors", [(1.0, (1, 4, 4, 3), "char", 1.0), (2.0, (1, 4, 4, 3), "style", 0.8)], 0.75)])

    def test_character_and_style_mode_keeps_the_character_pictures_own_style(self):
        self.cls().apply("model", "clip", "vae", "a.safetensors", "Character & Style", 1.2, 1.0, 1.0, character=picture())
        self.assertEqual([p[2:] for p in self.calls[0][1]], [("cs", 1.2)])

    def test_second_sockets_and_batches_add_pictures_of_the_same_role(self):
        self.cls().apply("model", "clip", "vae", "a.safetensors", "Character", 1.0, 1.0, 1.0, character=picture(value=1),
                         character_2=picture(value=2), style=picture(n=2, value=3), style_2=picture(value=4))
        self.assertEqual([(p[0], p[2]) for p in self.calls[0][1]],
                         [(1.0, "char"), (2.0, "char"), (3.0, "style"), (3.0, "style"), (4.0, "style")])
        self.assertTrue(all(p[1] == (1, 4, 4, 3) for p in self.calls[0][1]))   # one picture each

    def test_one_side_alone_works(self):
        self.cls().apply("model", "clip", "vae", "a.safetensors", "Character", 1.0, 1.0, 1.0, style=picture())
        self.assertEqual([p[2] for p in self.calls[0][1]], ["style"])

    def test_with_nothing_connected_the_model_passes_through(self):
        self.assertEqual(self.cls().apply("model", "clip", "vae", "a.safetensors", "Character", 1.0, 1.0, 1.0), ("model",))
        self.assertEqual(self.calls, [])


class SimpleNodeMixTests(unittest.TestCase):
    def schema(self):
        with patch.object(simple, "input_images", return_value=["a.png"]), patch.object(simple, "snapref_files", return_value=["a.safetensors"]):
            return snapref.SnapRefSimple.INPUT_TYPES()

    def test_mix_is_the_fourth_mode(self):
        self.assertEqual(self.schema()["required"]["mode"][0], ["Character & Style", "Character", "Style", "Mix"])

    def test_the_roles_come_last_so_saved_workflows_keep_their_values(self):
        optional = self.schema()["optional"]
        self.assertEqual(list(optional)[:2], ["reference_2", "strength_2"])
        self.assertEqual(list(optional)[-2:], ["mix_roles", "two_characters"])   # each new input goes last
        self.assertEqual(optional["mix_roles"][0], "STRING")
        self.assertEqual(optional["mix_roles"][1]["default"], "")

    def run_node(self, mode, **kw):
        calls = []

        def mix_apply(model, clip, vae, adapter, pictures, fidelity):
            calls.append(("mix", pictures, fidelity))
            return "mixed model"

        def wrapper(ad, latents, cond, mode, uncond, bias, weights, fidelity):
            calls.append(("single", latents, mode))
            return "wrapper"

        class Model:
            def __init__(self): self.wrappers = {"diffusion": {}}
            def clone(self): return Model()
            def get_model_object(self, name): return object()
            def add_wrapper_with_key(self, kind, key, value): self.wrappers[kind][key] = [value]
        checked = []
        ad = SimpleNamespace(block_indices={0}, meta={}, check_mode=lambda mode, label: checked.append(mode))
        core = SimpleNamespace(_adapters={"adapter": ad}, _Adapter=None, _adapter_block_map=lambda *a: None,
                               _encode_image=lambda m, v, px, size: (px, None), _make_wrapper=wrapper, WRAPPER_KEY="snapref",
                               mix_apply=mix_apply, mix_rules=snapref._mix_rules)
        cls = simple.make_simple_node(core)
        clip = SimpleNamespace(tokenize=lambda s: s, encode_from_tokens_scheduled=lambda t: [("condition", {})])
        with patch.object(simple.folder_paths, "get_full_path_or_raise", return_value="adapter", create=True), \
             patch.object(simple, "load_input_image", side_effect=lambda name: name), \
             patch.object(simple.comfy.patcher_extension, "WrappersMP", SimpleNamespace(DIFFUSION_MODEL="diffusion", OUTER_SAMPLE="outer"), create=True):
            out = cls().apply(Model(), clip, None, "adapter", "1.png", mode, 1.0, 0.75, "2.png", 0.5, **kw)
        return out, calls

    def test_mix_hands_every_picture_with_its_own_mode_to_the_engine(self):
        out, calls = self.run_node("Mix", reference_3="3.png", strength_3=0.25, mix_roles="cs,style,char")
        self.assertEqual(out, ("mixed model",))
        self.assertEqual(calls, [("mix", [("1.png", "cs", 1.0), ("2.png", "style", 0.5), ("3.png", "char", 0.25)], 0.75)])

    def test_mix_without_roles_takes_the_first_picture_as_the_character(self):
        _, calls = self.run_node("Mix")
        self.assertEqual(calls[0][1], [("1.png", "char", 1.0), ("2.png", "style", 0.5)])

    def test_roles_stay_with_their_slot_when_a_slot_in_between_is_empty(self):
        _, calls = self.run_node("Mix", reference_3="none", reference_4="4.png", mix_roles="char,style,style,char")
        self.assertEqual([p[:2] for p in calls[0][1]], [("1.png", "char"), ("2.png", "style"), ("4.png", "char")])

    def test_the_other_modes_do_not_use_the_mix_engine(self):
        _, calls = self.run_node("Style", mix_roles="cs,style")
        self.assertEqual([c[0] for c in calls], ["single"])
        self.assertEqual(calls[0][2], "style")


class RegistrationTests(unittest.TestCase):
    def test_the_socket_node_is_registered_next_to_the_other_two(self):
        self.assertEqual(set(snapref.NODE_CLASS_MAPPINGS), {"SnapRefSimple", "SnapRef", "SnapRefMixSockets"})
        self.assertEqual(snapref.NODE_DISPLAY_NAME_MAPPINGS["SnapRefMixSockets"], "SnapRef (Mix)")


if __name__ == "__main__":
    unittest.main()
