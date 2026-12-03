"""Hardware-free tests for the two Direct API templates.

The templates are single-file scripts that exit at import time unless HF_MODEL and
PYTHONPATH are set and tt-metal is importable, so we cannot import them. Instead we pull
`decode_step`, `open_mesh` and `close_mesh` out of each file with `ast`, run them against
fake generators and a fake `ttnn`, and check with `ast` that the entry points really call
them. The second part matters: a helper that is correct but never called protects nothing.

These tests cover the logic only. They do not replace a run on a chip; the PR that added
them was also run on a Blackhole p300c against tt-metal v0.83.0.

Run:  python3 -m unittest discover -s test/python -v
"""
import ast
import inspect
import pathlib
import unittest

TEMPLATES = pathlib.Path(__file__).resolve().parents[2] / "content" / "templates"
DIRECT = ["tt-chat-direct.py", "tt-api-server-direct.py"]
HELPERS = ("decode_step", "open_mesh", "close_mesh")


def load_helpers(name, ttnn):
    """Exec only the helper functions from a template, with a fake ttnn in scope."""
    tree = ast.parse((TEMPLATES / name).read_text(), filename=name)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert {n.name for n in wanted} == set(HELPERS), f"{name} is missing a helper"
    scope = {"inspect": inspect, "ttnn": ttnn}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), name, "exec"), scope)
    return scope


def called_names(tree, func_name):
    """Names called inside the top-level function `func_name`."""
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name)
    return {c.func.id for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}


class FakeTtnn:
    """Records fabric and mesh calls in order."""

    class FabricConfig:
        FABRIC_1D = "FABRIC_1D"
        DISABLED = "DISABLED"

    class DispatchCoreType:
        WORKER = "WORKER"

    def __init__(self, num_devices):
        self.num_devices = num_devices
        self.calls = []

    def get_device_ids(self):
        return list(range(self.num_devices))

    def set_fabric_config(self, cfg):
        self.calls.append(("fabric", cfg))

    def MeshShape(self, r, c):
        return (r, c)

    def DispatchCoreConfig(self, t):
        return t

    def open_mesh_device(self, shape, dispatch_core_config=None):
        self.calls.append(("open", shape))
        return "mesh"

    def close_mesh_device(self, mesh):
        self.calls.append(("close", mesh))


class OldGenerator:
    """tt-metal v0.66 and earlier: decode_forward is the vision wrapper."""

    def decode_forward_text(self, tokens, start_pos, enable_trace, page_table, kv_cache, sampling_params):
        assert sampling_params is None and enable_trace is False and kv_cache == ["kv"]
        return "old-logits"

    def decode_forward(self, start_pos, tokens, prefill_cross_attention_masks, *a, **k):
        raise TypeError("vision wrapper called with text arguments")


class MidGenerator:
    """tt-metal v0.67 era: decode_forward returns a tuple but has no reload_* flags."""

    def decode_forward(self, tokens, start_pos, enable_trace=True, page_table=None, kv_cache=None, sampling_params=None):
        return "mid-logits", None


class NewGenerator:
    """tt-metal v0.83: reload_* flags exist and reload_inputs is required with no trace."""

    def decode_forward(self, tokens, start_pos, enable_trace=True, page_table=None, kv_cache=None,
                       sampling_params=None, *, reload_inputs, reload_page_table, reload_sampling_params,
                       reset_sampling_state):
        assert enable_trace is False and reload_inputs is True
        assert (reload_page_table, reload_sampling_params, reset_sampling_state) == (False, False, False)
        return "new-logits", "log-probs"


class DirectTemplateTests(unittest.TestCase):
    def test_decode_step_picks_the_call_for_each_generator_api(self):
        cases = [(OldGenerator, "old-logits"), (MidGenerator, "mid-logits"), (NewGenerator, "new-logits")]
        for name in DIRECT:
            decode_step = load_helpers(name, FakeTtnn(1))["decode_step"]
            for cls, expected in cases:
                with self.subTest(template=name, generator=cls.__name__):
                    self.assertEqual(decode_step(cls(), "tok", "pos", "pages", "kv"), expected)

    def test_multi_chip_sets_fabric_before_open_and_clears_it_after_close(self):
        for name in DIRECT:
            with self.subTest(template=name):
                fake = FakeTtnn(2)
                h = load_helpers(name, fake)
                mesh, fabric = h["open_mesh"]()
                h["close_mesh"](mesh, fabric)
                self.assertEqual(
                    fake.calls,
                    [("fabric", "FABRIC_1D"), ("open", (1, 2)), ("close", "mesh"), ("fabric", "DISABLED")],
                )

    def test_single_chip_leaves_fabric_alone(self):
        for name in DIRECT:
            with self.subTest(template=name):
                fake = FakeTtnn(1)
                h = load_helpers(name, fake)
                mesh, fabric = h["open_mesh"]()
                h["close_mesh"](mesh, fabric)
                self.assertEqual(fake.calls, [("open", (1, 1)), ("close", "mesh")])

    def test_entry_points_call_the_helpers(self):
        """Wiring: the decode loop and the mesh lifecycle must go through the helpers."""
        # template -> {function: names it must call}
        required = {
            "tt-chat-direct.py": {
                "generate_response": {"decode_step"},
                "chat_loop": {"open_mesh", "close_mesh"},
            },
            "tt-api-server-direct.py": {
                "generate_response": {"decode_step"},
                "initialize_model": {"open_mesh"},
                "main": {"close_mesh"},
            },
        }
        for name, per_function in required.items():
            tree = ast.parse((TEMPLATES / name).read_text())
            for func, names in per_function.items():
                with self.subTest(template=name, function=func):
                    self.assertLessEqual(names, called_names(tree, func))
            with self.subTest(template=name, check="no direct decode_forward calls"):
                for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "decode_step"):
                    attrs = {a.attr for a in ast.walk(fn) if isinstance(a, ast.Attribute)}
                    self.assertFalse(attrs & {"decode_forward", "decode_forward_text"}, fn.name)


if __name__ == "__main__":
    unittest.main()
