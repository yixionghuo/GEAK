#!/usr/bin/env python3
"""Runtime tests for the overlay's rebind entries -- the shim is EXECUTED in a child interpreter.

A KernelFusion region's live seam is usually a method on a model class
(`sglang.srt.rocm_muse_spark.model:MuseSpark1xAttention.forward`). The previous runtime split the target
on ":" and did `setattr(module, "Class.attr", impl)`: it printed "rebound" and changed nothing, so a
region could only be wired through a stand-in module that the live server never calls, and the e2e
integrator rejected every such region as no_rebind_seam. It also imported the target module eagerly at
interpreter start, where a task dir holding `unittest.py` shadows the stdlib module the model needs.

Each case runs the previous runtime (PREV_SITECUSTOMIZE) and the current one over identical fixtures and
asserts the field differs, so a case that cannot fail on the old runtime fails as NON-DISCRIMINATING.
Stdlib only; no GPU.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("overlay_setup", os.path.join(SCRIPTS_DIR, "overlay_setup.py"))
ov = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ov)

MODEL = textwrap.dedent('''
    import unittest  # the real model stack imports it transitively (torch does)
    assert hasattr(unittest, "TestCase"), "stdlib unittest was shadowed"

    class Attn:
        def forward(self, x):
            return ("stock", x)
''')
IMPL = textwrap.dedent('''
    def forward(self, x):
        return ("fused", x)

    class Attn:
        def forward(self, x):
            return ("fused-class", x)
''')
SHADOW = 'raise ImportError("task-local unittest.py shadowed the stdlib module")\n'
CHILD = textwrap.dedent('''
    import json, os, sys
    shadow = os.environ["SHADOW_DIR"]
    # What a task's own entry point does before it imports the serving stack.
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != shadow]
    out = {}
    try:
        from pkg.model import Attn
        out["result"] = Attn().forward(3)[0]
    except BaseException as e:
        out["result"] = "error: %r" % (e,)
    print("RESULT:" + json.dumps(out))
''')


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


class RebindRuntime(unittest.TestCase):
    def run_child(self, shim, target="pkg.model:Attn.forward", impl_attr="forward"):
        tmp = tempfile.mkdtemp()
        try:
            _write(os.path.join(tmp, "src", "pkg", "__init__.py"), "")
            _write(os.path.join(tmp, "src", "pkg", "model.py"), MODEL)
            overlay = os.path.join(tmp, "overlay")
            _write(os.path.join(overlay, "sitecustomize.py"), shim)
            _write(os.path.join(overlay, "fused_seam.py"), IMPL)
            _write(os.path.join(overlay, "_overlay_manifest.json"), json.dumps(
                {"modules": [], "markers": [], "captures": [],
                 "rebinds": [{"target": target, "impl_module": "fused_seam", "impl_attr": impl_attr}]}))
            shadow = os.path.join(tmp, "task")
            _write(os.path.join(shadow, "unittest.py"), SHADOW)
            _write(os.path.join(shadow, "child.py"), CHILD)
            env = dict(os.environ, SHADOW_DIR=shadow,
                       PYTHONPATH=os.pathsep.join([overlay, shadow, os.path.join(tmp, "src")]))
            proc = subprocess.run([sys.executable, os.path.join(shadow, "child.py")], env=env, cwd=shadow,
                                  capture_output=True, text=True, timeout=120)
            lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT:")]
            res = json.loads(lines[0][len("RESULT:"):]) if lines else {}
            res.update(rc=proc.returncode, stderr=proc.stderr)
            return res
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def discriminate(self, old, new, field):
        if old.get(field) == new.get(field):
            self.fail(f"NON-DISCRIMINATING: {field!r} is {new.get(field)!r} under both runtimes")

    def test_a_class_method_target_is_rebound_in_place(self):
        new, old = self.run_child(ov.SITECUSTOMIZE), self.run_child(ov.PREV_SITECUSTOMIZE)
        self.assertEqual(new["result"], "fused", new)
        self.assertIn("[overlay] rebound pkg.model:Attn.forward", new["stderr"])
        self.discriminate(old, new, "result")

    def test_the_target_is_imported_by_the_program_not_at_interpreter_start(self):
        # At startup the shadow dir is on sys.path; the old runtime imported the model there.
        new, old = self.run_child(ov.SITECUSTOMIZE), self.run_child(ov.PREV_SITECUSTOMIZE)
        self.assertNotIn("shadowed the stdlib", new["stderr"])
        self.assertIn("shadowed the stdlib", old["stderr"])

    def test_a_rebind_that_cannot_apply_stops_the_process(self):
        new = self.run_child(ov.SITECUSTOMIZE, target="pkg.model:Attn.no_such_method")
        old = self.run_child(ov.PREV_SITECUSTOMIZE, target="pkg.model:Attn.no_such_method")
        self.assertEqual(new["rc"], 70, new)
        self.assertIn("rebind FAILED", new["stderr"])
        self.discriminate(old, new, "rc")

    def test_a_module_level_target_still_works(self):
        res = self.run_child(ov.SITECUSTOMIZE, target="pkg.model:Attn", impl_attr="Attn")
        self.assertEqual(res["result"], "fused-class", res)


class RuntimeGenerations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _overlay(self, name, runtime):
        d = os.path.join(self.tmp, name)
        _write(os.path.join(d, "sitecustomize.py"), runtime)
        _write(os.path.join(d, "_overlay_manifest.json"),
               json.dumps({"modules": [], "rebinds": [], "markers": [], "captures": []}))
        return d

    def test_an_older_generic_runtime_is_upgraded_when_an_entry_is_added(self):
        for runtime in (ov.PREV_SITECUSTOMIZE, ov.LEGACY_SITECUSTOMIZE):
            d = self._overlay("o%d" % len(os.listdir(self.tmp)), runtime)
            ov._ensure_overlay(d)
            with open(os.path.join(d, "sitecustomize.py")) as fh:
                self.assertEqual(fh.read(), ov.SITECUSTOMIZE)

    def test_a_custom_runtime_is_left_alone(self):
        d = self._overlay("custom", "# hand written\n")
        ov._ensure_overlay(d)
        with open(os.path.join(d, "sitecustomize.py")) as fh:
            self.assertEqual(fh.read(), "# hand written\n")

    def test_an_overlay_built_by_the_previous_runtime_still_merges(self):
        a = self._overlay("a", ov.PREV_SITECUSTOMIZE)
        out = ov.merge_overlays(os.path.join(self.tmp, "merged"), [a])
        with open(os.path.join(out, "sitecustomize.py")) as fh:
            self.assertEqual(fh.read(), ov.SITECUSTOMIZE)


if __name__ == "__main__":
    unittest.main()
