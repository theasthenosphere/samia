"""test_intraday_surprise — Phase 5 per-pair edge-belief PREDICTION ERROR for the Surface-B gate
(FEAT-2026-06-22). Replaces the boolean node-surprise proxy with a graded pe = 1 - S/EPI_PROMOTE_S.
Pins: the graded signal, surface_b accepting it, the proxy->real swap is gated (parity by default,
both logged for calibration), and the gate default-OFF.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from samia.core.bio import balancing as B
from samia.core.bio import epiphanies as e


class TestPairSurprise(unittest.TestCase):
    def test_new_or_weak_edge_is_maximally_surprising(self):
        self.assertEqual(e._pair_surprise(SimpleNamespace(S=0.0)), 1.0)
        self.assertIsNotNone(e._pair_surprise(None))
        self.assertEqual(e._pair_surprise(None), 1.0)          # no edge -> fully unexpected

    def test_consolidated_edge_is_unsurprising(self):
        # S at/above the STRONG bar -> the co-activation is fully predicted -> pe ~ 0
        self.assertEqual(e._pair_surprise(SimpleNamespace(S=B.EPI_PROMOTE_S)), 0.0)
        self.assertEqual(e._pair_surprise(SimpleNamespace(S=B.EPI_PROMOTE_S * 2)), 0.0)

    def test_graded_in_between(self):
        pe = e._pair_surprise(SimpleNamespace(S=B.EPI_PROMOTE_S / 2.0))
        self.assertAlmostEqual(pe, 0.5, places=6)


class TestSurfaceBGraded(unittest.TestCase):
    def test_bool_still_works(self):
        big = 10_000.0   # huge lift -> sel saturates to 1
        self.assertAlmostEqual(B.surface_b(big, True, 1.0), 1.0, places=6)
        self.assertEqual(B.surface_b(big, False, 1.0), 0.0)

    def test_graded_pe_scales_linearly(self):
        big = 10_000.0
        full = B.surface_b(big, 1.0, 1.0)
        half = B.surface_b(big, 0.5, 1.0)
        self.assertGreater(full, 0.0)
        self.assertAlmostEqual(half, full * 0.5, places=6)


_K = "a.md::b.md"
_OCCM = {
    "N_occ": 20, "C_occ": {"a.md": 5, "b.md": 5}, "C_pair": {_K: 4},
    "pair_days": {_K: [0, 1]}, "pair_nbhds": {_K: []}, "pair_reeng": {_K: 5},
}


class TestPrecomputeSwap(unittest.TestCase):
    def _run(self, surprise_real):
        # a NEW edge (S=0, no surprise terms) -> proxy pe=False, real pe=1.0
        ctrl = {_K: SimpleNamespace(S=0.0, last_terms={})}
        return e._intraday_precompute_credits(_OCCM, ctrl, surprise_real=surprise_real)

    def test_default_uses_proxy_parity(self):
        credits, comps = self._run(surprise_real=False)
        self.assertIn(_K, comps)
        self.assertEqual(comps[_K]["pe_proxy"], False)
        self.assertEqual(comps[_K]["pe_real"], 1.0)     # graded PE always computed + logged
        self.assertEqual(comps[_K]["pe"], 0.0)          # but Surface-B used the proxy (False -> 0)

    def test_gate_on_uses_real_pe_and_lifts_credit(self):
        c_proxy, _ = self._run(surprise_real=False)
        c_real, comps_real = self._run(surprise_real=True)
        self.assertEqual(comps_real[_K]["pe"], 1.0)      # Surface-B now used the graded PE
        self.assertGreater(c_real[_K], c_proxy[_K])      # the surprising new pair now earns B-credit
        self.assertEqual(c_proxy[_K], 0.0)               # proxy gave it none (node-surprise absent)


class TestGateDefaultOff(unittest.TestCase):
    def test_surprise_gate_default_off(self):
        md = Path(tempfile.mkdtemp())
        (md / "biomimetic").mkdir(parents=True)
        (md / "biomimetic" / ".epiphanies_enabled").write_text("", encoding="utf-8")
        self.assertFalse(e.intraday_surprise_apply_enabled(md))


if __name__ == "__main__":
    unittest.main()
