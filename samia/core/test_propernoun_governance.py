"""Adversarial redteam for the FEAT-2026-06-21 proper-noun / subject governance.

Run: PYTHONPATH=<memory>/tools python3 .../samia/core/test_propernoun_governance.py

Covers the operator's adversarial cases (2026-06-21):
  - subject-first atoms ("Audrey owns three dogs: Pixie, ...")
  - lowercase / non-well-cased input ("my name is jack")
  - pronoun-suppressed recurrence ("...I call Sally. She's a sailboat.")
plus precision guards (capitalized common words, gerunds, plural commons, predicate adjectives,
possessive common nouns) and the flag-OFF byte-identical invariant.
"""
from __future__ import annotations

import os
import sys

# default-OFF must hold for the byte-identical check, so import BEFORE forcing the flag.
from samia.core import entity_index as ei  # noqa: E402


def _promote(texts):
    """Mimic build_index pass-1: aggregate signals + coord pairs corpus-wide, apply the governance
    formula, then one-hop coordination propagation (exactly as build_index does)."""
    agg: dict = {}
    pairs: list = []
    for t in texts:
        ei._merge_signals(agg, ei._subject_signal_scan(t))
        pairs.extend(ei._coord_pairs(t))
    promoted = ei._promote_subjects(agg)
    promoted = ei._propagate_coord(promoted, ei._high_conf_subjects(agg), pairs)
    return promoted


def _entities_corpus(texts):
    """Full per-node entity set as build_index would assign (promoted subjects ∪ 6 legacy families)."""
    promoted = _promote(texts)
    return {t: ei.extract_entities(t, promoted) for t in texts}


PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    mark = "ok  " if cond else "FAIL"
    print(f"  [{mark}] {name}{('  -- ' + detail) if detail and not cond else ''}")


def main():
    # ---- 1. flag OFF => proper-noun family contributes NOTHING (byte-identical invariant) -------
    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "0"
    print("\n[1] flag OFF — byte-identical (no subject promotion)")
    off = ei.extract_entities("Audrey owns three dogs: Pixie, Pepper, Precious.", {"audrey", "pixie"})
    check("off: audrey NOT added", "audrey" not in off)
    check("off: pixie NOT added", "pixie" not in off)

    # turn the family ON for the rest
    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "1"

    # ---- 2. subject-first atom, well-cased (the core derivability case) -------------------------
    print("\n[2] subject-first distilled atoms (well-cased corpus)")
    corpus2 = [
        "[2023-05-20] Audrey: I have three dogs.",
        "Audrey owns three dogs: Pixie, Pepper, and Precious.",
        "Precious and Pixie are Chihuahua mixes.",
        "Pixie curls up in her bed every night.",
    ]
    p2 = _promote(corpus2)
    check("audrey promoted", "audrey" in p2, str(sorted(p2)))
    check("pixie promoted", "pixie" in p2, str(sorted(p2)))
    check("pepper promoted", "pepper" in p2, str(sorted(p2)))
    check("precious promoted", "precious" in p2, str(sorted(p2)))
    ents2 = _entities_corpus(corpus2)
    # the subject-FIRST atom must be bridged under audrey (the structural fix)
    check("subject-first atom bridged under audrey",
          "audrey" in ents2["Audrey owns three dogs: Pixie, Pepper, and Precious."], str(sorted(ents2["Audrey owns three dogs: Pixie, Pepper, and Precious."])))

    # ---- 3. lowercase / non-well-cased input ---------------------------------------------------
    print("\n[3] lowercase input (case is NOT a precondition)")
    p3 = _promote(["my name is jack", "audrey has 3 dogs"])
    check("lowercase 'jack' via strong intro", "jack" in p3, str(sorted(p3)))
    # 'audrey has' = verb-only single mention => corroborating-only => NOT promoted alone (honest)
    check("lowercase single 'audrey has' NOT promoted on verb alone", "audrey" not in p3, str(sorted(p3)))
    # HONEST BOUNDARY: a lowercase name recurring with ONLY verb signals is structurally identical to
    # a common noun ("dogs are" looks just like "audrey has"), so frequency must NOT promote it.
    p3b = _promote(["audrey has 3 dogs", "audrey went to the park", "audrey loves pixie"])
    check("lowercase verb+freq-only 'audrey' NOT promoted (== 'dogs', honest)", "audrey" not in p3b, str(sorted(p3b)))
    check("...and 'dogs' is NOT promoted either (consistency)", "dogs" not in p3b, str(sorted(p3b)))
    # a possessive occurrence is the discriminator: poss(0.6)+verb(0.5) crosses; 'dogs' stays out
    p3c = _promote(["audrey has 3 dogs.", "audrey's dogs are happy.", "audrey went to the park."])
    check("lowercase 'audrey' promoted with possessive+verb", "audrey" in p3c, str(sorted(p3c)))
    check("'dogs' still NOT promoted in same corpus", "dogs" not in p3c, str(sorted(p3c)))

    # ---- 4. the operator's pronoun / single-mention boat example --------------------------------
    print("\n[4] pronoun-suppressed recurrence (Sally example)")
    boat = "hello my name is jack. i like boats. they are the best part of my life. in fact, i own a boat i call sally. she's a beautiful sailboat."
    p4 = _promote([boat])
    check("jack promoted (strong intro, lowercase)", "jack" in p4, str(sorted(p4)))
    check("sally promoted ('i call sally', lowercase)", "sally" in p4, str(sorted(p4)))
    check("pronoun 'they' NOT promoted", "they" not in p4)
    check("pronoun 'she' NOT promoted", "she" not in p4)
    check("common 'boats' NOT promoted", "boats" not in p4, str(sorted(p4)))
    check("common 'sailboat' NOT promoted", "sailboat" not in p4, str(sorted(p4)))
    # well-cased variant
    boat_c = "Hello my name is Jack. I own a boat I call Sally. She is a beautiful sailboat."
    p4c = _promote([boat_c])
    check("well-cased Jack promoted", "jack" in p4c, str(sorted(p4c)))
    check("well-cased Sally promoted", "sally" in p4c, str(sorted(p4c)))

    # ---- 5. PRECISION GUARDS — capitalized common words / gerunds / plurals must NOT promote ----
    print("\n[5] precision guards (false-positive resistance)")
    p5 = _promote([
        "Dogs are great pets.",            # plural common noun, sentence-initial + verb
        "Running helps me relax.",         # gerund, sentence-initial + verb
        "The weather is nice today.",      # article start
        "Yesterday we left early.",        # temporal adverb start
        "This is fun.",                    # weak intro + predicate
        "I'm happy.",                      # weak intro + adjective
        "The world's best coffee.",        # possessive common noun
        "Today's weather is cold.",        # possessive temporal
    ])
    for w in ["dogs", "running", "weather", "yesterday", "this", "fun", "happy",
              "world", "today", "coffee", "the"]:
        check(f"'{w}' NOT promoted", w not in p5, str(sorted(p5)))

    # ---- 6. corroboration upgrades a weak signal ------------------------------------------------
    print("\n[6] weak signals corroborate to promote a real lowercase name")
    # i'm jack (weak 0.6) + jack's boat (poss 0.6) = 1.2 >= 1.0
    p6 = _promote(["i'm jack and this is my story.", "jack's boat is fast."])
    check("'jack' promoted by weak-intro + possessive", "jack" in p6, str(sorted(p6)))
    # lone possessive common noun stays out
    p6b = _promote(["the team's effort was great."])
    check("lone possessive 'team' NOT promoted", "team" not in p6b, str(sorted(p6b)))

    # ---- 7. COMPOSITE / COORDINATION — conjoined subjects ("jack and jill") -------------------
    print("\n[7] coordination propagation (conjoined subjects)")
    # jack promoted via strong intro; jill inherits via "jack and jill"
    p7 = _promote(["hello my name is jack.", "jack and jill went up the hill.",
                   "they fetched water."])
    check("jack promoted (intro seed)", "jack" in p7, str(sorted(p7)))
    check("jill promoted (coord with high-conf jack)", "jill" in p7, str(sorted(p7)))
    check("pronoun 'they' still NOT promoted", "they" not in p7)
    check("common 'hill'/'water' NOT promoted", "hill" not in p7 and "water" not in p7, str(sorted(p7)))
    # the benchmark's real coordination atom: Pepper/Panda/Precious/Pixie all names
    p7b = _promote([
        "[s05] Audrey: I have four dogs.",
        "Audrey's dogs are all mutts, with Pepper and Panda being Lab mixes and Precious and Pixie being Chihuahua mixes.",
        "Pixie is the smallest.",
    ])
    for dog in ("pepper", "panda", "precious", "pixie"):
        check(f"benchmark dog '{dog}' promoted", dog in p7b, str(sorted(p7b)))
    # coordination must NOT promote a lone common-noun pair with NO high-conf seed
    p7c = _promote(["i love salt and vinegar chips."])
    check("'salt'/'vinegar' NOT promoted (no high-conf seed)",
          "salt" not in p7c and "vinegar" not in p7c, str(sorted(p7c)))

    print(f"\n==== {len(PASS)} passed, {len(FAIL)} failed ====")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
