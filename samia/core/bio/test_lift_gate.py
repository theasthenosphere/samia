"""test_lift_gate — the Hebbian significance (lift/PMI) gate (FEAT-2026-06-18, PROMOTED 2026-06-22).

Locks the audited behavior (redteam 2026-06-22): the gate STRENGTHENS a significant pair (high lift)
and HOLDS an incidental one (low lift). Refutes the audit's "first co-activation always rejected"
claim — that was the degenerate empty-store (N=1) case; on a real store (N large) a rare pair has high
lift and strengthens on its first event, while two frequent nodes co-occurring once are correctly held.
Parity: with the gate OFF, strengthening is unconditional.
"""
import datetime as dt
import os
import unittest
from unittest import mock

from samia.core.bio import hebbian as h

_MARG = {"N": 5000, "counts": {"rareA": 1, "rareB": 1, "freqX": 400, "freqY": 400}}
_TODAY = dt.date(2026, 6, 22)


def _w_after(pair, gate_on):
    env = {"ASTHENOS_HEBB_LIFT_GATE": "1"} if gate_on else {}
    with mock.patch.dict(os.environ, env, clear=False):
        if not gate_on:
            os.environ.pop("ASTHENOS_HEBB_LIFT_GATE", None)
        w = {}
        h._apply_coactivation(w, list(pair), "genuine", _TODAY, marginals=dict(_MARG))
        k = "::".join(sorted(pair))
        return w[k]["w"], w[k].get("lift")


class TestLiftGate(unittest.TestCase):
    def test_significant_rare_pair_strengthens_on_first_event(self):
        w, lift = _w_after(("rareA", "rareB"), gate_on=True)
        self.assertGreater(lift, 2.0)        # rare exclusive pair -> high lift
        self.assertGreater(w, 0.0)           # ... strengthens immediately (NOT rejected)

    def test_incidental_frequent_pair_is_held(self):
        w, lift = _w_after(("freqX", "freqY"), gate_on=True)
        self.assertLess(lift, 2.0)           # two frequent nodes co-occur once -> low lift
        self.assertEqual(w, 0.0)             # ... weight held (not strengthened) = the gate's job

    def test_gate_off_strengthens_unconditionally(self):
        w_freq, _ = _w_after(("freqX", "freqY"), gate_on=False)
        self.assertGreater(w_freq, 0.0)      # parity: gate OFF -> the incidental pair DOES strengthen


if __name__ == "__main__":
    unittest.main()
