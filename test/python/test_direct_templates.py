"""Hardware-free tests for the Direct API templates and the two subprocess-based templates.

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
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

TEMPLATES = pathlib.Path(__file__).resolve().parents[2] / "content" / "templates"
DIRECT = ["tt-chat-direct.py", "tt-api-server-direct.py"]
HELPERS = ("decode_step", "open_mesh", "close_mesh", "greedy_sampling_params", "as_token_column")


def load_helpers(name, ttnn):
    """Exec only the helper functions from a template, with a fake ttnn in scope."""
    tree = ast.parse((TEMPLATES / name).read_text(), filename=name)
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert {n.name for n in wanted} == set(HELPERS), f"{name} is missing a helper"
    scope = {"inspect": inspect, "ttnn": ttnn, "SamplingParams": FakeSamplingParams}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), name, "exec"), scope)
    return scope


def called_names(tree, func_name):
    """Names called inside the top-level function `func_name`."""
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name)
    return {c.func.id for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}


class FakeSamplingParams:
    def __init__(self, temperature, top_k, top_p):
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p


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
        assert enable_trace is False and kv_cache == ["kv"]
        return "old-tokens" if sampling_params is not None else "old-logits"

    def decode_forward(self, start_pos, tokens, prefill_cross_attention_masks, *a, **k):
        raise TypeError("vision wrapper called with text arguments")


class MidGenerator:
    """tt-metal v0.67 era: decode_forward returns a tuple but has no reload_* flags."""

    def decode_forward(self, tokens, start_pos, enable_trace=True, page_table=None, kv_cache=None,
                       sampling_params=None, prompt_tokens=None, output_tokens=None):
        return ("mid-tokens" if sampling_params is not None else "mid-logits"), None


class NewGenerator:
    """tt-metal v0.83: reload_* flags exist and reload_inputs is required with no trace."""

    def decode_forward(self, tokens, start_pos, enable_trace=True, page_table=None, kv_cache=None,
                       sampling_params=None, *, reload_inputs, reload_page_table, reload_sampling_params,
                       reset_sampling_state, prompt_tokens=None, output_tokens=None):
        assert enable_trace is False and reload_inputs is True and reload_page_table is False
        on_device = sampling_params is not None
        # Same values as tt-metal's simple_text_demo: the sampling state resets on the first step only.
        assert reload_sampling_params is on_device
        assert reset_sampling_state is (on_device and self.expect_first_step)
        if on_device:
            assert prompt_tokens == "prompt" and output_tokens == "tok"
        return ("new-tokens" if on_device else "new-logits"), "log-probs"

    expect_first_step = True


class DirectTemplateTests(unittest.TestCase):
    def test_decode_step_picks_the_call_for_each_generator_api(self):
        cases = [(OldGenerator, "old-logits"), (MidGenerator, "mid-logits"), (NewGenerator, "new-logits")]
        for name in DIRECT:
            decode_step = load_helpers(name, FakeTtnn(1))["decode_step"]
            for cls, expected in cases:
                with self.subTest(template=name, generator=cls.__name__):
                    self.assertEqual(decode_step(cls(), "tok", "pos", "pages", "kv"), expected)

    def test_decode_step_with_device_sampling_returns_tokens(self):
        cases = [(OldGenerator, "old-tokens"), (MidGenerator, "mid-tokens"), (NewGenerator, "new-tokens")]
        for name in DIRECT:
            h = load_helpers(name, FakeTtnn(1))
            sp = h["greedy_sampling_params"]()
            self.assertEqual((sp.temperature, sp.top_k, sp.top_p), (0.0, -1, 1.0))
            for cls, expected in cases:
                with self.subTest(template=name, generator=cls.__name__):
                    gen = cls()
                    self.assertEqual(h["decode_step"](gen, "tok", "pos", "pages", "kv", sampling_params=sp,
                                                      iteration=0, prompt_tokens="prompt"), expected)
                    if cls is NewGenerator:
                        gen.expect_first_step = False  # later steps must not reset the sampling state
                        h["decode_step"](gen, "tok", "pos", "pages", "kv", sampling_params=sp, iteration=5,
                                         prompt_tokens="prompt")

    def test_token_column_shape(self):
        class T:
            def __init__(self, d): self.d = d
            def dim(self): return self.d
            def unsqueeze(self, i): return "unsqueezed"
        for name in DIRECT:
            f = load_helpers(name, FakeTtnn(1))["as_token_column"]
            self.assertEqual(f(T(1)), "unsqueezed")
            two_d = T(2)
            self.assertIs(f(two_d), two_d)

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
                "generate_response": {"decode_step", "greedy_sampling_params", "as_token_column", "sample_host"},
                "chat_loop": {"open_mesh", "close_mesh"},
            },
            "tt-api-server-direct.py": {
                "generate_response": {"decode_step", "greedy_sampling_params", "as_token_column", "sample_host"},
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


def run_script(name, cwd, env_extra, stdin=""):
    """Run a template as a script in `cwd` with a minimal environment; return (code, output)."""
    env = {"PATH": os.environ["PATH"], **env_extra}
    r = subprocess.run([sys.executable, "-I", str(TEMPLATES / name)], cwd=cwd, env=env,
                       input=stdin, capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


def fake_tt_metal(root, *demo_dirs):
    """Make a directory that looks like a tt-metal checkout with the given demo parents."""
    for d in demo_dirs:
        demo = pathlib.Path(root) / "models" / d / "demo"
        demo.mkdir(parents=True)
        (demo / "simple_text_demo.py").write_text("")
    return root


class SubprocessTemplateTests(unittest.TestCase):
    """tt-chat.py and tt-api-server.py shell out to pytest on tt-metal's demo.

    They must find the demo under models/ttt_compat (v0.82.0 and later, where
    models/tt_transformers is only an import shim) or models/tt_transformers (older), and
    they must ask for HF_MODEL, which the demo requires. LLAMA_DIR is ignored by tt-metal.
    """

    CHAT = "tt-chat.py"
    SERVER = "tt-api-server.py"

    @staticmethod
    def has_flask():
        return subprocess.run([sys.executable, "-I", "-c", "import flask"], capture_output=True).returncode == 0

    def scripts(self):
        # The server stops on a missing Flask before it looks at anything else.
        return [self.CHAT] + ([self.SERVER] if self.has_flask() else [])

    def test_find_demo_prefers_ttt_compat_then_falls_back(self):
        for name in (self.CHAT, self.SERVER):
            tree = ast.parse((TEMPLATES / name).read_text())
            consts = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "DEMO_CANDIDATES")
            scope = {"os": os}
            exec(compile(ast.Module(body=[consts, next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "find_demo")], type_ignores=[]), name, "exec"), scope)
            cases = [(("ttt_compat", "tt_transformers"), "ttt_compat"), (("ttt_compat",), "ttt_compat"),
                     (("tt_transformers",), "tt_transformers"), ((), None)]
            for dirs, expected in cases:
                with self.subTest(template=name, dirs=dirs), tempfile.TemporaryDirectory() as root:
                    fake_tt_metal(root, *dirs)
                    old = os.getcwd(); os.chdir(root)
                    try:
                        found = scope["find_demo"]()
                    finally:
                        os.chdir(old)
                    self.assertEqual(found, None if expected is None else f"models/{expected}/demo/simple_text_demo.py")

    def test_missing_hf_model_is_reported_even_when_llama_dir_is_set(self):
        for name in self.scripts():
            with self.subTest(template=name), tempfile.TemporaryDirectory() as root:
                fake_tt_metal(root, "ttt_compat")
                code, out = run_script(name, root, {"PYTHONPATH": root, "LLAMA_DIR": "/somewhere"}, "exit\n")
                self.assertIn("HF_MODEL", out)
                self.assertNotIn("LLAMA_DIR", out)
                if name == self.SERVER:
                    self.assertEqual(code, 1)

    def test_v0_83_layout_passes_the_directory_check(self):
        """A checkout with only models/ttt_compat/demo (v0.83.0) must not be rejected."""
        for name in self.scripts():
            with self.subTest(template=name), tempfile.TemporaryDirectory() as root:
                fake_tt_metal(root, "ttt_compat")
                env = {"PYTHONPATH": root, "HF_MODEL": "org/some-model"}
                if name == self.SERVER:
                    # The server would start listening; --help exits after argument parsing,
                    # which is after the environment checks.
                    env_cmd = subprocess.run([sys.executable, "-I", str(TEMPLATES / name), "--help"], cwd=root,
                                             env={"PATH": os.environ["PATH"], **env}, capture_output=True, text=True, timeout=60)
                    self.assertNotIn("Not running from tt-metal directory", env_cmd.stdout + env_cmd.stderr)
                else:
                    code, out = run_script(name, root, env, "exit\n")
                    self.assertNotIn("Not running from tt-metal directory", out)
                    self.assertIn("Environment configured correctly", out)

    def test_old_layout_still_passes_and_empty_checkout_is_rejected(self):
        for name in (self.CHAT,):
            with self.subTest(layout="tt_transformers only"), tempfile.TemporaryDirectory() as root:
                fake_tt_metal(root, "tt_transformers")
                _, out = run_script(name, root, {"PYTHONPATH": root, "HF_MODEL": "org/m"}, "exit\n")
                self.assertIn("Environment configured correctly", out)
            with self.subTest(layout="empty"), tempfile.TemporaryDirectory() as root:
                _, out = run_script(name, root, {"PYTHONPATH": root, "HF_MODEL": "org/m"}, "exit\n")
                self.assertIn("Not running from tt-metal directory", out)


if __name__ == "__main__":
    unittest.main()
