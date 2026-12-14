"""Automated structural, cross-reference, and asset integrity tests for `report/main.tex`."""

from __future__ import annotations

import json
import re
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "report"
TEX_PATH = REPORT_DIR / "main.tex"
BIB_PATH = REPORT_DIR / "references.bib"
METRICS_PATH = REPORT_DIR / "generated_metrics.json"
ZIP_PATH = REPORT_DIR / "overleaf_upload.zip"
FIGURES_DIR = REPORT_DIR / "figures"


def _strip_tex_comments(tex: str) -> str:
    """Remove unescaped LaTeX line comments while preserving escaped \\%."""
    cleaned_lines = []
    for line in tex.splitlines():
        cleaned_lines.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(cleaned_lines)


class TestLatexReportIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(TEX_PATH.is_file(), f"Missing {TEX_PATH}")
        self.assertTrue(BIB_PATH.is_file(), f"Missing {BIB_PATH}")
        self.assertTrue(METRICS_PATH.is_file(), f"Missing {METRICS_PATH}")
        self.raw_tex = TEX_PATH.read_text(encoding="utf-8")
        self.tex = _strip_tex_comments(self.raw_tex)
        self.bib = BIB_PATH.read_text(encoding="utf-8")

    def test_expected_figures_exist_and_non_empty(self) -> None:
        pngs = sorted(FIGURES_DIR.glob("*.png"))
        self.assertEqual(len(pngs), 32, f"Expected 32 PNG figures, found {len(pngs)}")
        for p in pngs:
            self.assertGreater(p.stat().st_size, 5_000, f"Figure appears empty/corrupt: {p}")
            header = p.read_bytes()[:8]
            self.assertEqual(header, b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}")

    def test_curly_braces_balanced(self) -> None:
        depth = 0
        i = 0
        n = len(self.tex)
        while i < n:
            ch = self.tex[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                self.assertGreaterEqual(depth, 0, f"Unmatched '}}' near char {i}")
            i += 1
        self.assertEqual(depth, 0, f"Unbalanced '{{' braces: final depth = {depth}")

    def test_latex_environments_balanced(self) -> None:
        token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
        stack: list[str] = []
        for match in token_re.finditer(self.tex):
            kind, env = match.group(1), match.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack, f"Unexpected \\end{{{env}}} with empty stack")
                top = stack.pop()
                self.assertEqual(top, env, f"Mismatched environment: \\begin{{{top}}} vs \\end{{{env}}}")
        self.assertEqual(stack, [], f"Unclosed LaTeX environments: {stack}")

    def test_inline_math_dollars_balanced(self) -> None:
        # Count unescaped single $ delimiters per paragraph
        for idx, para in enumerate(self.tex.split("\n\n")):
            count = len(re.findall(r"(?<!\\)\$", para))
            self.assertEqual(
                count % 2,
                0,
                f"Unbalanced '$' inline math delimiter in paragraph #{idx}:\n{para[:200]}",
            )

    def test_all_includegraphics_paths_exist_and_in_zip(self) -> None:
        inc_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", self.tex)
        self.assertGreaterEqual(len(inc_paths), 25)
        for rel in inc_paths:
            full = REPORT_DIR / rel
            self.assertTrue(full.is_file(), f"\\includegraphics target missing: {rel}")

        self.assertTrue(ZIP_PATH.is_file(), f"Missing Overleaf zip: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("main.tex", names)
            self.assertIn("references.bib", names)
            for rel in inc_paths:
                self.assertIn(rel, names, f"Figure missing from overleaf_upload.zip: {rel}")

    def test_citations_and_cross_references_resolve(self) -> None:
        bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", self.bib))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", self.tex)
        cited_keys = {k.strip() for group in cited_raw for k in group.split(",")}
        missing_cites = cited_keys - bib_keys
        self.assertEqual(missing_cites, set(), f"Undefined citation keys: {missing_cites}")

        labels = set(re.findall(r"\\label\{([^}]+)\}", self.tex))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", self.tex))
        missing_refs = refs - labels
        self.assertEqual(missing_refs, set(), f"Undefined \\ref/\\eqref labels: {missing_refs}")

    def test_every_display_equation_has_explicit_tag(self) -> None:
        """Enforce AGENTS.md Rule 1: every display equation carries \\tag{...}."""
        eq_blocks = re.findall(
            r"\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}",
            self.tex,
            flags=re.DOTALL,
        )
        self.assertGreaterEqual(len(eq_blocks), 14)
        for env_name, body in eq_blocks:
            if env_name.startswith("equation"):
                self.assertRegex(body, r"\\tag\{[^}]+\}", f"Equation missing \\tag: {body}")
            elif env_name.startswith("align"):
                lines = [ln.strip() for ln in body.split(r"\\") if ln.strip()]
                for ln in lines:
                    self.assertRegex(ln, r"\\tag\{[^}]+\}", f"Align sub-line missing \\tag: {ln}")


EXP2_DIR = REPO_ROOT / "report_exp2"
EXP2_TEX_PATH = EXP2_DIR / "main.tex"
EXP2_BIB_PATH = EXP2_DIR / "references.bib"
EXP2_METRICS_PATH = EXP2_DIR / "generated_metrics.json"
EXP2_ZIP_PATH = EXP2_DIR / "overleaf_upload_exp2.zip"
EXP2_PDF_PATH = EXP2_DIR / "main.pdf"
EXP2_FIGURES_DIR = EXP2_DIR / "figures"


class TestExp2LatexReportIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(EXP2_TEX_PATH.is_file(), f"Missing {EXP2_TEX_PATH}")
        self.assertTrue(EXP2_BIB_PATH.is_file(), f"Missing {EXP2_BIB_PATH}")
        self.assertTrue(EXP2_METRICS_PATH.is_file(), f"Missing {EXP2_METRICS_PATH}")
        self.raw_tex = EXP2_TEX_PATH.read_text(encoding="utf-8")
        self.tex = _strip_tex_comments(self.raw_tex)
        self.bib = EXP2_BIB_PATH.read_text(encoding="utf-8")

    def test_expected_figures_exist_and_non_empty(self) -> None:
        pngs = sorted(EXP2_FIGURES_DIR.glob("*.png"))
        self.assertGreaterEqual(len(pngs), 14, f"Expected >= 14 PNG figures in report_exp2/figures, found {len(pngs)}")
        for p in pngs:
            self.assertGreater(p.stat().st_size, 5_000, f"Figure appears empty/corrupt: {p}")
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}")

    def test_structural_latex_balance_and_tags(self) -> None:
        # Curly braces
        depth = 0
        i = 0
        n = len(self.tex)
        while i < n:
            ch = self.tex[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                self.assertGreaterEqual(depth, 0, f"Unmatched '}}' near char {i}")
            i += 1
        self.assertEqual(depth, 0, f"Unbalanced '{{' braces: final depth = {depth}")

        # Environments
        token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
        stack: list[str] = []
        for match in token_re.finditer(self.tex):
            kind, env = match.group(1), match.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack, f"Unexpected \\end{{{env}}} with empty stack")
                top = stack.pop()
                self.assertEqual(top, env, f"Mismatched environment: \\begin{{{top}}} vs \\end{{{env}}}")
        self.assertEqual(stack, [], f"Unclosed LaTeX environments: {stack}")

        # Inline $ math balance
        for idx, para in enumerate(self.tex.split("\n\n")):
            count = len(re.findall(r"(?<!\\)\$", para))
            self.assertEqual(count % 2, 0, f"Unbalanced '$' in paragraph #{idx}:\n{para[:200]}")

        # Explicit \tag{...} on every display equation (AGENTS.md Rule 1)
        eq_blocks = re.findall(
            r"\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}",
            self.tex,
            flags=re.DOTALL,
        )
        self.assertGreaterEqual(len(eq_blocks), 11)
        for env_name, body in eq_blocks:
            if env_name.startswith("equation"):
                self.assertRegex(body, r"\\tag\{[^}]+\}", f"Equation missing \\tag: {body}")
            elif env_name.startswith("align"):
                lines = [ln.strip() for ln in body.split(r"\\") if ln.strip()]
                for ln in lines:
                    self.assertRegex(ln, r"\\tag\{[^}]+\}", f"Align sub-line missing \\tag: {ln}")

    def test_references_figures_zip_and_pdf(self) -> None:
        bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", self.bib))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", self.tex)
        cited_keys = {k.strip() for group in cited_raw for k in group.split(",")}
        self.assertEqual(cited_keys - bib_keys, set(), f"Undefined citations: {cited_keys - bib_keys}")

        labels = set(re.findall(r"\\label\{([^}]+)\}", self.tex))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", self.tex))
        self.assertEqual(refs - labels, set(), f"Undefined \\ref/\\eqref: {refs - labels}")

        inc_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", self.tex)
        self.assertEqual(len(inc_paths), 14)
        for rel in inc_paths:
            self.assertTrue((EXP2_DIR / rel).is_file(), f"Missing figure: {rel}")

        self.assertTrue(EXP2_ZIP_PATH.is_file(), f"Missing Overleaf zip: {EXP2_ZIP_PATH}")
        with zipfile.ZipFile(EXP2_ZIP_PATH, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("main.tex", names)
            self.assertIn("references.bib", names)
            for rel in inc_paths:
                self.assertIn(rel, names, f"Missing figure in Overleaf zip: {rel}")

        self.assertTrue(EXP2_PDF_PATH.is_file(), f"Missing compiled PDF: {EXP2_PDF_PATH}")
        self.assertGreater(EXP2_PDF_PATH.stat().st_size, 50_000)
        self.assertEqual(EXP2_PDF_PATH.read_bytes()[:5], b"%PDF-")


MP_DIR = REPO_ROOT / "report_multiplate"
MP_TEX_PATH = MP_DIR / "main.tex"
MP_BIB_PATH = MP_DIR / "references.bib"
MP_METRICS_PATH = MP_DIR / "generated_metrics.json"
MP_PDF_PATH = MP_DIR / "main.pdf"
MP_FIGURES_DIR = MP_DIR / "figures"


class TestMultiPlateLatexReportIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(MP_TEX_PATH.is_file(), f"Missing {MP_TEX_PATH}")
        self.assertTrue(MP_BIB_PATH.is_file(), f"Missing {MP_BIB_PATH}")
        self.assertTrue(MP_METRICS_PATH.is_file(), f"Missing {MP_METRICS_PATH}")
        self.raw_tex = MP_TEX_PATH.read_text(encoding="utf-8")
        self.tex = _strip_tex_comments(self.raw_tex)
        self.bib = MP_BIB_PATH.read_text(encoding="utf-8")

    def test_expected_figures_exist_and_no_zip_created(self) -> None:
        pngs = sorted(MP_FIGURES_DIR.glob("*.png"))
        self.assertEqual(len(pngs), 8, f"Expected 8 PNG figures in report_multiplate/figures, found {len(pngs)}")
        for p in pngs:
            self.assertGreater(p.stat().st_size, 5_000, f"Figure appears empty/corrupt: {p}")
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}")
        self.assertEqual(list(MP_DIR.glob("*.zip")), [], "No .zip archive should be created in report_multiplate/")

    def test_structural_latex_balance_and_tags(self) -> None:
        depth = 0
        i = 0
        n = len(self.tex)
        while i < n:
            ch = self.tex[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                self.assertGreaterEqual(depth, 0, f"Unmatched '}}' near char {i}")
            i += 1
        self.assertEqual(depth, 0, f"Unbalanced '{{' braces: final depth = {depth}")

        token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
        stack: list[str] = []
        for match in token_re.finditer(self.tex):
            kind, env = match.group(1), match.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack, f"Unexpected \\end{{{env}}} with empty stack")
                top = stack.pop()
                self.assertEqual(top, env, f"Mismatched environment: \\begin{{{top}}} vs \\end{{{env}}}")
        self.assertEqual(stack, [], f"Unclosed LaTeX environments: {stack}")

        for idx, para in enumerate(self.tex.split("\n\n")):
            count = len(re.findall(r"(?<!\\)\$", para))
            self.assertEqual(count % 2, 0, f"Unbalanced '$' in paragraph #{idx}:\n{para[:200]}")

        eq_blocks = re.findall(
            r"\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}",
            self.tex,
            flags=re.DOTALL,
        )
        self.assertGreaterEqual(len(eq_blocks), 10)
        for env_name, body in eq_blocks:
            if env_name.startswith("equation"):
                self.assertRegex(body, r"\\tag\{[^}]+\}", f"Equation missing \\tag: {body}")
            elif env_name.startswith("align"):
                lines = [ln.strip() for ln in body.split(r"\\") if ln.strip()]
                for ln in lines:
                    self.assertRegex(ln, r"\\tag\{[^}]+\}", f"Align sub-line missing \\tag: {ln}")

    def test_references_figures_and_pdf(self) -> None:
        bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", self.bib))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", self.tex)
        cited_keys = {k.strip() for group in cited_raw for k in group.split(",")}
        self.assertEqual(cited_keys - bib_keys, set(), f"Undefined citations: {cited_keys - bib_keys}")

        labels = set(re.findall(r"\\label\{([^}]+)\}", self.tex))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", self.tex))
        self.assertEqual(refs - labels, set(), f"Undefined \\ref/\\eqref: {refs - labels}")

        inc_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", self.tex)
        self.assertEqual(len(inc_paths), 8)
        for rel in inc_paths:
            self.assertTrue((MP_DIR / rel).is_file(), f"Missing figure: {rel}")

        self.assertTrue(MP_PDF_PATH.is_file(), f"Missing compiled PDF: {MP_PDF_PATH}")
        self.assertGreater(MP_PDF_PATH.stat().st_size, 50_000)
        self.assertEqual(MP_PDF_PATH.read_bytes()[:5], b"%PDF-")


TH_DIR = REPO_ROOT / "report_thermoelastic"
TH_TEX_PATH = TH_DIR / "main.tex"
TH_BIB_PATH = TH_DIR / "references.bib"
TH_METRICS_PATH = TH_DIR / "generated_metrics.json"
TH_PDF_PATH = TH_DIR / "main.pdf"
TH_FIGURES_DIR = TH_DIR / "figures"


class TestThermoelasticLatexReportIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(TH_TEX_PATH.is_file(), f"Missing {TH_TEX_PATH}")
        self.assertTrue(TH_BIB_PATH.is_file(), f"Missing {TH_BIB_PATH}")
        self.assertTrue(TH_METRICS_PATH.is_file(), f"Missing {TH_METRICS_PATH}")
        self.raw_tex = TH_TEX_PATH.read_text(encoding="utf-8")
        self.tex = _strip_tex_comments(self.raw_tex)
        self.bib = TH_BIB_PATH.read_text(encoding="utf-8")

    def test_expected_figures_exist_and_no_zip_created(self) -> None:
        pngs = sorted(TH_FIGURES_DIR.glob("*.png"))
        self.assertEqual(
            len(pngs),
            12,
            f"Expected 12 PNG figures in report_thermoelastic/figures, found {len(pngs)}",
        )
        for p in pngs:
            self.assertGreater(p.stat().st_size, 5_000, f"Figure appears empty/corrupt: {p}")
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}")
        self.assertEqual(
            list(TH_DIR.glob("*.zip")),
            [],
            "No .zip archive should be created in report_thermoelastic/",
        )

    def test_structural_latex_balance_and_tags(self) -> None:
        depth = 0
        i = 0
        n = len(self.tex)
        while i < n:
            ch = self.tex[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                self.assertGreaterEqual(depth, 0, f"Unmatched '}}' near char {i}")
            i += 1
        self.assertEqual(depth, 0, f"Unbalanced '{{' braces: final depth = {depth}")

        token_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
        stack: list[str] = []
        for match in token_re.finditer(self.tex):
            kind, env = match.group(1), match.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                self.assertTrue(stack, f"Unexpected \\end{{{env}}} with empty stack")
                top = stack.pop()
                self.assertEqual(top, env, f"Mismatched environment: \\begin{{{top}}} vs \\end{{{env}}}")
        self.assertEqual(stack, [], f"Unclosed LaTeX environments: {stack}")

        for idx, para in enumerate(self.tex.split("\n\n")):
            count = len(re.findall(r"(?<!\\)\$", para))
            self.assertEqual(count % 2, 0, f"Unbalanced '$' in paragraph #{idx}:\n{para[:200]}")

        eq_blocks = re.findall(
            r"\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\1\}",
            self.tex,
            flags=re.DOTALL,
        )
        self.assertGreaterEqual(len(eq_blocks), 11)
        for env_name, body in eq_blocks:
            if env_name.startswith("equation"):
                self.assertRegex(body, r"\\tag\{[^}]+\}", f"Equation missing \\tag: {body}")
            elif env_name.startswith("align"):
                lines = [ln.strip() for ln in body.split(r"\\") if ln.strip()]
                for ln in lines:
                    self.assertRegex(ln, r"\\tag\{[^}]+\}", f"Align sub-line missing \\tag: {ln}")

    def test_references_figures_metrics_and_pdf(self) -> None:
        bib_keys = set(re.findall(r"@\w+\{\s*([^,\s]+)\s*,", self.bib))
        cited_raw = re.findall(r"\\cite\{([^}]+)\}", self.tex)
        cited_keys = {k.strip() for group in cited_raw for k in group.split(",")}
        self.assertEqual(cited_keys - bib_keys, set(), f"Undefined citations: {cited_keys - bib_keys}")

        labels = set(re.findall(r"\\label\{([^}]+)\}", self.tex))
        refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", self.tex))
        self.assertEqual(refs - labels, set(), f"Undefined \\ref/\\eqref: {refs - labels}")

        inc_paths = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", self.tex)
        self.assertEqual(len(inc_paths), 12)
        for rel in inc_paths:
            self.assertTrue((TH_DIR / rel).is_file(), f"Missing figure: {rel}")

        metrics = json.loads(TH_METRICS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(metrics["mesh_independence_12level"]["h_levels"]), 12)
        for key in ("K2", "L2", "M"):
            self.assertEqual(len(metrics["mesh_independence_12level"]["cases"][key]["levels"]), 12)

        self.assertTrue(TH_PDF_PATH.is_file(), f"Missing compiled PDF: {TH_PDF_PATH}")
        self.assertGreater(TH_PDF_PATH.stat().st_size, 50_000)
        self.assertEqual(TH_PDF_PATH.read_bytes()[:5], b"%PDF-")


if __name__ == "__main__":
    unittest.main()
