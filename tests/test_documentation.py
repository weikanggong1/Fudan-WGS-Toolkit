"""Check the published interfaces against the checkout without loading a cohort."""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "fudan_wgs_toolkit"
GUIDES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
FUNCTIONS = {
    "single_subj_preprocessing": ("single_preprocessing.py", "single_subj_preprocessing.md"),
    "prepare_WGS_data": ("prepare.py", "wgs_data_preparation.md"),
    "run_fast_wgs": ("fast_glm/workflow.py", "association.md"),
}


def parameters(name):
    source = (PACKAGE / FUNCTIONS[name][0]).read_text(encoding="utf-8")
    fn = next(node for node in ast.parse(source).body
              if isinstance(node, ast.FunctionDef) and node.name == name)
    return [arg.arg for arg in fn.args.args + fn.args.kwonlyargs]


class PublishedInterfaces(unittest.TestCase):
    def test_parameter_tables(self):
        home = GUIDES[0].read_text(encoding="utf-8")
        for name, (_, guide) in FUNCTIONS.items():
            with self.subTest(name=name):
                params = set(parameters(name))
                text = (ROOT / "docs" / guide).read_text(encoding="utf-8")
                cells = re.findall(r"^\|\s*`([a-z_0-9]+)`\s*\|", text, re.M)
                self.assertFalse(params.difference(cells), params.difference(cells))
                self.assertIn(f"[{len(params)} 个参数](docs/{guide}#", home)

    def test_link_targets(self):
        for path in GUIDES + list(PACKAGE.rglob("*.md")):
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if "://" in link or link.startswith("mailto:"):
                    continue
                with self.subTest(file=path.name, link=link):
                    relative, _, anchor = unquote(link).partition("#")
                    target = (path.parent / relative).resolve() if relative else path
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists())
                    if anchor and target.suffix == ".md":
                        headings = re.findall(r"^#+\s+(.+)$", target.read_text(encoding="utf-8"), re.M)
                        ids = [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings]
                        self.assertIn(anchor, ids)

    def test_documented_calls(self):
        allowed = {name: set(parameters(name)) for name in FUNCTIONS}
        for path in GUIDES:
            blocks = re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
            for block in blocks:
                with self.subTest(file=path.name):
                    for call in ast.walk(ast.parse(block)):
                        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                            if call.func.id in allowed:
                                names = {kw.arg for kw in call.keywords if kw.arg}
                                self.assertFalse(names - allowed[call.func.id])

    @unittest.skipUnless(shutil.which("bash"), "Bash is required for the shell examples")
    def test_bash_examples(self):
        for path in GUIDES + list((ROOT / "examples").glob("*.sh")):
            text = path.read_text(encoding="utf-8")
            blocks = [text] if path.suffix == ".sh" else re.findall(r"```bash\n(.*?)```", text, re.S)
            for block in blocks:
                with self.subTest(file=path.name):
                    subprocess.run(["bash", "-n"], input=block, text=True, check=True)
                    for source in re.findall(r"<<'PY'\n(.*?)\nPY\b", block, re.S):
                        ast.parse(source)

    def test_pairhmm_build_inputs(self):
        root = PACKAGE / "_preprocessing_gpu"
        manifest = json.loads((root / "source_manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            with self.subTest(file=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)
        cmake = (root / "assets/native/CMakeLists.txt").read_text(encoding="utf-8")
        for name in re.findall(r"\b[\w_]+\.(?:cpp|cu)\b", cmake):
            self.assertIn("assets/native/" + name, manifest["files"])
