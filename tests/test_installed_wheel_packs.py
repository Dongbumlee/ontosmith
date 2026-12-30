"""Five-pack installed-wheel closing gate.

Build the wheel, install it into a clean venv, and verify
from the installed artefact — not from the checkout — that
all five language packs (en, de, es, ko, zh) resolve,
detect, and judge. The probe runs under the venv's python
from a non-repo working directory, against a root with no
packs of its own, so every surface it touches arrives
through the installed data-files tree
(share/ontosmith/packs) and its manifest pin:

- resolution: resolved_language_surfaces_format2 over
  the empty root returns exactly the five languages;
- detection: one authored paragraph per language detects
  as that language, not defaulted, over the installed
  surfaces;
- judgment: one candidate per language passes the real
  gate path (route_pair_format2 + enforce_decision) under
  its own surface, selected by the real per-pair routing.

Build + install need network for pip's build isolation
and the runtime dependencies; that is the same network
CI itself uses to install the suite's dependencies.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

PROBE = '''
import sys
from pathlib import Path

from pipeline import adjudication as adj
from pipeline import language_surface as ls
from pipeline import profile_config as pc
from pipeline.format2_surface import route_pair_format2

root = Path(sys.argv[1])
surfaces = pc.resolved_language_surfaces_format2(root)
assert sorted(surfaces) == ["de", "en", "es", "ko", "zh"], \
    sorted(surfaces)

PARAS = {
    "en": ("The supplier shall deliver the goods within "
           "thirty days of the purchase order. If delivery "
           "is delayed beyond the agreed date, the buyer "
           "may cancel the order and claim a refund of any "
           "amounts already paid under this agreement. "
           "Neither party shall be liable for failures "
           "caused by events beyond its reasonable "
           "control."),
    "ko": ("공급자는 구매 주문일로부터 삼십 일 이내에 물품을 "
           "인도해야 한다. 인도가 합의된 날짜를 초과하여 "
           "지연되는 경우 구매자는 주문을 취소하고 이미 지급한 "
           "금액의 환불을 청구할 수 있다. 어느 당사자도 "
           "합리적인 통제를 벗어난 사유로 인한 불이행에 대해 "
           "책임을 지지 않는다."),
    "es": ("El proveedor deberá entregar la mercancía en "
           "un plazo de treinta días desde la orden de "
           "compra. Si la entrega se retrasa más allá de "
           "la fecha acordada, el comprador podrá cancelar "
           "el pedido y reclamar la devolución de las "
           "cantidades ya abonadas en virtud del presente "
           "acuerdo."),
    "de": ("Der Lieferant hat die Ware innerhalb von "
           "dreißig Tagen nach der Bestellung zu liefern. "
           "Verzögert sich die Lieferung über den "
           "vereinbarten Termin hinaus, kann der Käufer "
           "die Bestellung stornieren und die "
           "Rückerstattung der bereits gezahlten Beträge "
           "verlangen."),
    "zh": (
           "\u4f9b\u5e94\u5546\u5e94\u5728\u91c7\u8d2d\u8ba2\u5355\u53d1"
           "\u51fa\u540e\u4e09\u5341\u5929\u5185\u4ea4\u4ed8\u8d27\u7269"
           "\u3002\u5982\u679c\u4ea4\u4ed8\u8d85\u8fc7\u7ea6\u5b9a\u7684"
           "\u65e5\u671f\uff0c\u4e70\u65b9\u53ef\u4ee5\u53d6\u6d88\u8ba2"
           "\u5355\uff0c\u5e76\u8981\u6c42\u9000\u8fd8\u6839\u636e\u672c"
           "\u534f\u8bae\u5df2\u7ecf\u652f\u4ed8\u7684\u4efb\u4f55\u6b3e"
           "\u9879\u3002\u4efb\u4f55\u4e00\u65b9\u5747\u4e0d\u5bf9\u8d85"
           "\u51fa\u5176\u5408\u7406\u63a7\u5236\u8303\u56f4\u7684\u4e8b"
           "\u4ef6\u9020\u6210\u7684\u5931\u8d25\u627f\u62c5\u8d23\u4efb"
           "\u3002"),
}
for lang, text in PARAS.items():
    outcome = ls.detect_language(
        text, list(surfaces.values()))
    assert outcome.lang == lang and not outcome.defaulted, \\
        (lang, outcome.lang, outcome.defaulted)

CASES = [
    ("en", "The company", "supplies", "screws",
     "The company supplies screws."),
    ("ko", "푸른소재", "공급한다", "양극재",
     "푸른소재는 양극재를 공급한다."),
    ("es", "Molinos del Sur", "suministra", "harina",
     "Molinos del Sur suministra harina."),
    ("de", "Südmühlen", "liefert", "Mehl",
     "Südmühlen liefert Mehl."),
    ("zh", "政府", "保护", "环境",
     "政府保护环境。"),
]
for lang, subject, relation, object_, quote in CASES:
    outcome = route_pair_format2(quote, lang, surfaces)
    assert outcome.status == "routed", \
        (lang, outcome.status, outcome.reason)
    assert outcome.surface.lang == lang, \
        (lang, outcome.surface.lang)
    candidate = {"subject": subject, "relation": relation,
                 "object": object_, "quote": quote}
    raw = {"decision": "keep", "subject": subject,
           "relation": relation, "object": object_,
           "quote": quote}
    row = adj.enforce_decision(
        raw, candidate, "wheel-probe", quote,
        surface=outcome.surface)
    assert row["decision"] == "keep", (lang, row)

print("five-pack wheel gate: resolve, detect, judge OK")
'''


def _run(cmd, cwd, timeout=900):
    return subprocess.run(cmd, cwd=cwd, capture_output=True,
                          text=True, timeout=timeout)


class TestInstalledWheelPacks(unittest.TestCase):
    """One build + install shared by the gate tests."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="packs-wheel-"))
        src = cls.tmp / "src"
        shutil.copytree(
            REPO, src,
            ignore=shutil.ignore_patterns(
                ".git", "__pycache__", "batches", "data",
                "build", "dist", "*.egg-info", ".fe3*"))
        dist = cls.tmp / "dist"
        r = _run([sys.executable, "-m", "pip", "wheel",
                  str(src), "--no-deps", "-w", str(dist)],
                 cwd=cls.tmp)
        if r.returncode != 0:
            raise RuntimeError(
                f"wheel build failed:\n{r.stdout[-2000:]}\n"
                f"{r.stderr[-2000:]}")
        wheels = list(dist.glob("*.whl"))
        assert len(wheels) == 1, wheels
        cls.wheel = wheels[0]

        venv = cls.tmp / "venv"
        r = _run([sys.executable, "-m", "venv", str(venv)],
                 cwd=cls.tmp)
        assert r.returncode == 0, r.stderr[-1000:]
        cls.venv_python = venv / "bin" / "python"
        r = _run([str(cls.venv_python), "-m", "pip", "install",
                  "--quiet", str(cls.wheel)], cwd=cls.tmp)
        if r.returncode != 0:
            raise RuntimeError(
                f"wheel install failed:\n{r.stdout[-2000:]}\n"
                f"{r.stderr[-2000:]}")
        cls.workdir = cls.tmp / "workdir"
        cls.workdir.mkdir()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_wheel_contains_all_five_packs(self):
        with zipfile.ZipFile(self.wheel) as z:
            names = z.namelist()

        def shipped(suffix: str) -> bool:
            return any(n.endswith(suffix) for n in names)

        for lang in ("en", "ko", "es", "de", "zh"):
            base = f"share/ontosmith/packs/lang/lang-{lang}"
            self.assertTrue(shipped(f"{base}/pack.json"),
                            base)
            self.assertTrue(
                shipped(
                    f"{base}/language_surface_format2.json"),
                base)
            self.assertTrue(
                shipped(f"{base}/profile/setup_config.json"),
                base)
            self.assertFalse(
                shipped(f"{base}/language_surface.json"),
                base)
        self.assertTrue(shipped(
            "share/ontosmith/packs/lang/lang-de/"
            "conformance_cases.jsonl"))

    def test_five_packs_resolve_detect_and_judge(self):
        probe = self.workdir / "probe_packs.py"
        probe.write_text(PROBE, encoding="utf-8")
        empty_root = self.workdir / "empty-root"
        empty_root.mkdir()
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        r = subprocess.run(
            [str(self.venv_python), str(probe),
             str(empty_root)],
            cwd=self.workdir, env=env, capture_output=True,
            text=True, timeout=600)
        self.assertEqual(
            r.returncode, 0,
            f"{r.stdout[-1500:]}\n{r.stderr[-2000:]}")
        self.assertIn("five-pack wheel gate", r.stdout)


if __name__ == "__main__":
    unittest.main()
