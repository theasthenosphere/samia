"""samia.core.entity_index — inter-chain entity-bridge index.

Layer 1 (Owns / Depends):
    Owns:    build_index, load_index, query_bridges, extract_entities — build the
             entity → [nodes] inverted index, load it, expand a query's entities
             into bridge-node candidates, and the entity/identifier extractor those
             three share. All parameterized on memory_dir.
    Depends: stdlib only (json, re, pathlib).
Layer 2 (What / Why):
    What: extract_entities pulls named entities and technical identifiers
          (backtick spans, hyphen/underscore identifiers, file names, ALLCAPS acronyms,
          issue/version tokens, Capitalized phrases) from each live node, and the
          index inverts them to entity → [nodes]. At retrieval time, entities found in
          the query (query_bridges) expand the candidate set across chains.
    Why:  the within-chain Hebbian traversal only walks edges inside one chain, so a
          fact that connects two chains by a shared entity is invisible to it. The
          inverted index supplies those cross-chain bridges: a single JSON file
          regenerated on demand. The stoplists prune generic tokens so a bridge
          means a shared specific entity, not a shared common word.
Layer 3 (Changelog):
    (carved from memory_entity_index.py — library plane extracted from the original CLI;
     byte-identical to the pre-refactor CLI behavior on the same memory tree.)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

# ALLCAPS_STOP — What: ALLCAPS tokens that look like acronyms but carry no bridging value.
ALLCAPS_STOP = {
    "NOT", "AND", "OR", "BUT", "FOR", "THE", "ALL", "NEW", "API", "WHY",
    "HOW", "WHAT", "WHEN", "TODO", "FIXME", "BUG", "NB", "WAS", "ARE",
    "AKA", "TBD", "ETA", "FYI", "URL", "HTTP", "HTTPS", "JSON", "HTML",
    "CSS", "XML", "YAML", "UTF",
}
# ALLCAPS_STOP — Why: the ALLCAPS regex would otherwise index generic English/protocol
#     words as entities, creating spurious bridges between unrelated chains.

# COMMON_HYPHEN_STOP — What: hyphen/underscore tokens (and a few phrases) that match the
#     identifier regexes but are generic connectors or frontmatter keys, not entities.
COMMON_HYPHEN_STOP = {
    "as-is", "at-least", "make-or", "one-off", "up-to", "drop-in",
    "off-the", "out-of", "as-of", "in-flight", "in-progress", "at-spi",
    "one-shot", "high-level", "low-level", "cross-platform", "run-time",
    "real-time", "re-read", "re-run", "re-do", "re-try", "re-use",
    "re-load", "re-init", "lock-in", "check-in", "follow-up", "sign-in",
    "sign-out", "log-in", "log-out", "set-up", "clean-up", "stand-up",
    "write-up", "fall-back", "work-around", "pre-auth", "pre-built",
    "post-hoc", "case-by", "day-to", "face-to", "self-aware", "self-host",
    "self-care", "both", "first", "never", "always", "before", "after",
    "then", "valid_from", "valid_to", "last_access", "access_count",
    "review_count", "next_review", "review_interval_days",
    "easiness_factor", "relevance",
}
# COMMON_HYPHEN_STOP — Why: frontmatter keys (valid_from, last_access, …) and generic
#     hyphenated phrases recur in nearly every node, so without this stoplist they would
#     bridge ALL chains and drown the genuine entity signal.

# PROPERNOUN_STOP — What: mid-sentence Capitalized words that are NOT subjects (days/months are
#     temporal — handled by the temporal layer and would over-bridge; titles are connectors).
# Why: FEAT-2026-06-21 — the gated proper-noun family captures conversational subjects (people/
#     pets/places); this prunes the obvious non-subject capitalized tokens.
PROPERNOUN_STOP = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "mr", "mrs", "ms", "dr", "prof", "sir", "madam",
}

# SENTENCE_STARTER_STOP — What: lowercased words that commonly BEGIN an English sentence but are
#     not subjects (pronouns, articles, demonstratives, conjunctions, prepositions, auxiliaries,
#     common sentence-adverbs / discourse markers). Pre-filters sentence-initial candidates before
#     the corroboration test so obvious non-entities never even reach it.
# Why: FEAT-2026-06-21 STRUCTURAL FIX — the gated proper-noun family originally SKIPPED every
#     sentence-initial token to dodge capitalized common words ("The", "Yesterday"). But distilled
#     atoms phrase facts subject-first ("Audrey owns three dogs: Pixie, ...") so that skip dropped
#     the atom's SUBJECT — the one entity derivability queries anchor on. The real discriminator is
#     CORROBORATION (a proper noun is capitalized everywhere; a common noun only at sentence start),
#     and this stoplist is the cheap first guard in front of it.
SENTENCE_STARTER_STOP = {
    "the", "this", "that", "these", "those", "there", "here", "then", "thus", "hence",
    "and", "but", "or", "nor", "yet", "for", "so", "as", "at", "by", "in", "of", "on",
    "to", "up", "if", "an", "a",
    # prepositions / function words (a name is almost never one of these)
    "with", "from", "into", "onto", "upon", "within", "without", "near", "between",
    "among", "amongst", "against", "toward", "towards", "across", "behind", "beside",
    "besides", "beyond", "per", "via", "plus", "minus", "than", "like", "unlike",
    "out", "off", "over", "under", "above", "below", "around", "along", "amid", "atop",
    "he", "she", "it", "we", "they", "you", "i", "his", "her", "its", "their", "our",
    "your", "my", "me", "him", "them", "us", "one", "ones",
    "who", "whom", "whose", "what", "when", "where", "why", "how", "which",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "should",
    "shall", "may", "might", "must",
    "not", "no", "yes", "all", "any", "some", "each", "every", "both", "few", "many",
    "most", "much", "more", "less", "such", "same", "other", "another",
    "well", "now", "also", "just", "only", "even", "still", "very", "too", "quite",
    "yesterday", "today", "tomorrow", "tonight", "lately", "recently", "soon", "later",
    "after", "before", "during", "while", "since", "until", "because", "although",
    "though", "unless", "whereas", "however", "meanwhile", "moreover", "furthermore",
    "therefore", "otherwise", "instead", "besides", "finally", "anyway", "anyhow",
    "suddenly", "honestly", "actually", "basically", "literally", "obviously", "clearly",
    "maybe", "perhaps", "probably", "definitely", "certainly", "surely",
    "okay", "sure", "thanks", "thank", "please", "hey", "hello", "hi", "oh", "wow",
    "yeah", "yep", "nope", "ugh", "haha", "lol", "sorry", "congrats", "welcome",
    "let", "lets", "going", "gonna", "got", "get", "getting", "make", "making",
    "first", "second", "third", "next", "last", "then", "once", "twice",
    "good", "great", "nice", "right", "wait", "really", "speaking", "remember",
    "regarding", "about", "according", "given", "based", "due", "thanks",
    # verb-particles / common predicate words that can trail a naming template ("called off",
    # "calling out", "i'm fine") — guard the intro/verb signals against them.
    "off", "out", "back", "over", "down", "away", "around", "along", "through",
    "fine", "okay", "happy", "sad", "tired", "busy", "ready", "done", "glad",
}

# COMMON_WORD_STOP — high-frequency English CONTENT words (nouns/verbs/adjectives/adverbs + their
# inflections). The decisive precision layer: without a dictionary, a common noun in subject position
# ("nature is", "the dogs", "Awesome!") is signal-indistinguishable from a name. These are VETOED in
# _promote_subjects UNLESS the token carries STRONG proper-noun evidence (capitalized mid-sentence
# >= CAPMID_STRONG_MIN, or a naming template) — so the pet names that ARE common words (Pepper, Pixie,
# Precious, Panda, Ginger, Cookie) survive via their capitalization while the spice/animal senses do
# not. Also used to block coordination from propagating into common words ("Audrey and dogs").
# Curated to cover the observed conversational junk + general high-frequency vocabulary; extensible.
COMMON_WORD_STOP = {
    # time / quantity
    "time", "times", "day", "days", "week", "weeks", "month", "months", "year", "years",
    "hour", "hours", "minute", "minutes", "morning", "evening", "afternoon", "weekend",
    "moment", "while", "age", "ages", "size", "color", "colors", "colour", "number", "amount",
    # people / relations (generic)
    "people", "person", "man", "woman", "men", "women", "child", "children", "kid", "kids",
    "guy", "guys", "folks", "family", "families", "friend", "friends", "parent", "parents",
    "mom", "dad", "mother", "father", "sister", "brother", "wife", "husband", "son", "daughter",
    "baby", "boy", "girl", "owner", "owners", "human", "humans", "member", "members", "buddy",
    # places / things (generic)
    "home", "house", "houses", "work", "job", "jobs", "school", "office", "money", "food",
    "water", "place", "places", "thing", "things", "stuff", "way", "ways", "part", "parts",
    "side", "fact", "facts", "idea", "ideas", "story", "stories", "name", "names", "kind",
    "type", "types", "lot", "lots", "point", "case", "area", "areas", "city", "cities", "town",
    "country", "world", "road", "street", "park", "parks", "nature", "weather", "music", "book",
    "books", "movie", "movies", "show", "shows", "game", "games", "phone", "car", "cars", "room",
    "rooms", "door", "window", "couch", "bed", "beds", "chair", "chairs", "table", "garden",
    "yard", "trail", "trails", "walk", "walks", "hike", "hikes", "trip", "trips", "vacation",
    "photo", "photos", "picture", "pictures", "list", "plan", "plans", "stress", "patience",
    "health", "fun", "hobby", "hobbies", "life", "lives", "love", "world", "group", "groups",
    "team", "teams", "kind", "experience", "experiences", "adventure", "memory", "memories",
    # animals / pets (generic — specific NAMES survive via capitalization)
    "dog", "dogs", "cat", "cats", "pet", "pets", "pup", "pups", "puppy", "puppies", "animal",
    "animals", "breed", "breeds", "mix", "mixes", "plant", "plants", "tree", "trees", "flower",
    "flowers", "bird", "birds", "fish",
    # verbs (base + common inflections)
    "have", "has", "had", "having", "does", "did", "doing", "go", "goes", "went", "going", "gone",
    "get", "gets", "got", "getting", "gotten", "make", "makes", "made", "making", "take", "takes",
    "took", "taking", "taken", "come", "comes", "came", "coming", "see", "sees", "saw", "seeing",
    "seen", "know", "knows", "knew", "knowing", "known", "think", "thinks", "thought", "thinking",
    "want", "wants", "wanted", "wanting", "give", "gives", "gave", "giving", "given", "use",
    "uses", "used", "using", "find", "finds", "found", "finding", "tell", "tells", "told", "ask",
    "asks", "asked", "asking", "works", "worked", "working", "call", "calls", "called", "calling",
    "try", "tries", "tried", "trying", "need", "needs", "needed", "feel", "feels", "felt",
    "feeling", "become", "becomes", "became", "leave", "leaves", "left", "leaving", "put", "puts",
    "mean", "means", "meant", "keep", "keeps", "kept", "keeping", "begin", "began", "seem",
    "seems", "seemed", "help", "helps", "helped", "helping", "talk", "talks", "talked", "talking",
    "turn", "turns", "turned", "start", "starts", "started", "starting", "hear", "hears", "heard",
    "play", "plays", "played", "playing", "run", "runs", "ran", "running", "move", "moves",
    "moved", "moving", "like", "likes", "liked", "liking", "live", "lives", "lived", "living",
    "believe", "bring", "brings", "brought", "bringing", "happen", "happens", "happened", "write",
    "writes", "wrote", "writing", "sit", "sits", "sat", "sitting", "stand", "stands", "stood",
    "lose", "loses", "lost", "losing", "pay", "pays", "paid", "meet", "meets", "met", "meeting",
    "include", "includes", "included", "continue", "learn", "learns", "learned", "learning",
    "change", "changes", "changed", "watch", "watches", "watched", "watching", "follow", "follows",
    "stop", "stops", "stopped", "speak", "speaks", "spoke", "read", "reads", "reading", "spend",
    "spends", "spent", "grow", "grows", "grew", "growing", "open", "opens", "opened", "win", "wins",
    "won", "remember", "remembers", "remembered", "consider", "appear", "appears", "buy", "buys",
    "bought", "buying", "send", "sends", "sent", "build", "builds", "built", "stay", "stays",
    "stayed", "staying", "fall", "falls", "fell", "reach", "remain", "suggest", "suggests",
    "suggested", "suggesting", "decide", "decides", "decided", "return", "explore", "explores",
    "explored", "exploring", "relax", "relaxes", "relaxed", "relaxing", "enjoy", "enjoys",
    "enjoyed", "enjoying", "share", "shares", "shared", "sharing", "chase", "chases", "chased",
    "chasing", "roast", "roasts", "roasted", "roasting", "express", "expresses", "expressed",
    "expressing", "appreciate", "appreciates", "appreciated", "appreciating", "hiking", "hiked",
    "hikes", "adopt", "adopts", "adopted", "adopting", "walked", "walking", "loves", "loved",
    "finds", "looking", "love",
    # adjectives / adverbs
    "good", "great", "nice", "bad", "best", "better", "worse", "worst", "big", "small", "large",
    "little", "long", "short", "high", "low", "old", "new", "young", "early", "late", "hot",
    "cold", "warm", "cool", "fast", "slow", "easy", "hard", "real", "true", "false", "full",
    "empty", "free", "important", "different", "same", "able", "beautiful", "pretty", "ugly",
    "cute", "lovely", "wonderful", "amazing", "awesome", "awful", "terrible", "fantastic",
    "perfect", "special", "favorite", "favourite", "super", "rural", "urban", "outdoor", "indoor",
    "furry", "friendly", "healthy", "calm", "quiet", "loud", "smart", "kind", "funny", "serious",
    "almost", "always", "never", "often", "sometimes", "usually", "especially", "actually",
    "basically", "literally", "totally", "definitely", "probably", "recently", "lately", "finally",
    "simply", "mainly", "mostly", "absolutely", "exactly", "certainly", "truly", "honestly",
    "similar", "bored", "financial", "regular", "strong", "energetic", "consistent", "joyful",
    "calm", "calming", "excited", "lucky", "fluffy",
    # generic nouns / pronoun-ish
    "hope", "hopes", "bet", "party", "parties", "someone", "somebody", "anyone", "anybody",
    "everyone", "everybody", "nobody", "challenge", "challenges", "worry", "worries", "host",
    "hosts", "fetch", "pic", "pics", "spot", "spots", "buddy", "behavior", "behaviour", "injury",
    "recommendation", "recommendations", "environment", "adoption", "training", "grooming",
    "companionship", "safety", "energy",
    # chat interjections / fillers
    "yes", "yeah", "yep", "yup", "nope", "nah", "ok", "okay", "lol", "haha", "hehe", "aww", "aw",
    "wow", "woah", "whoa", "woohoo", "yay", "ooo", "oooh", "ohh", "mmm", "hmm", "hmmm", "ugh",
    "oof", "ttyl", "bye", "byee", "byes", "thanks", "thank", "welcome", "congrats", "agreed", "noted",
    # remaining single-cap commons observed in conversational stores (not subjects)
    "bet", "bets", "hang", "hangs", "hung", "financial", "analyst", "analysts", "hollow", "wed",
    "broke", "broken", "stuff", "vibe", "vibes",
    # number words + frequency adverbs (cap_init false-positives: "Two dogs...", "Daily walks...")
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand", "million",
    "daily", "weekly", "monthly", "yearly", "hourly", "nightly", "punishment", "reward",
}


def _nodes_dir(memory_dir: Path) -> Path:
    return memory_dir / "nodes"


def _index_path(memory_dir: Path) -> Path:
    return memory_dir / "vector_index" / "entity_bridges.json"


_PROPERNOUN_TOK_RE = re.compile(r"[A-Z][a-z]{2,}\Z")
_LOWER_TOK_RE = re.compile(r"[a-z][a-z]{2,}\Z")
# split on . ! ? : ; — the colon matters: conversational nodes are "[date] Speaker: Utterance", so
# without splitting on ":" the utterance's FIRST word ("Cool.", "Take care", "Hope so") reads as a
# mid-sentence capital and is spuriously promoted. Colon-split makes it utterance-initial (i==0).
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?:;])\s+|\n+")
_WORD_TOK_RE = re.compile(r"[A-Za-z][A-Za-z']{2,}")

# ── Proper-noun / subject governance (FEAT-2026-06-21) ───────────────────────────────────────
# A LAYERED, TUNABLE policy for promoting a token to a conversational SUBJECT entity (people/pets/
# places), formalized in ONE place so the moving parts are auditable, not scattered conditionals.
#
# WHY NOT JUST CAPITALIZATION (two compounding failures of the naive heuristic):
#   1. Distilled atoms phrase facts SUBJECT-FIRST ("Audrey owns three dogs: Pixie, ...") so a blanket
#      sentence-initial skip drops the very subject the atom is ABOUT.
#   2. Real input is often NOT well-cased ("my name is jack", "audrey has 3 dogs") — lowercase names
#      are as common as proper-cased ones — so capitalization cannot be a PRECONDITION at all.
#   => Capitalization is ONE signal among several: strong when present, never required.
#
# RECURRENCE IS NOT REQUIRED: pronouns SUPPRESS recurrence ("...I own a boat I call Sally. She's a
# sailboat.") — a protagonist may be NAMED ONCE and then carried by he/she/it/they, so occ==1. Thus
# frequency/corroboration can never be load-bearing; every STRONG single-shot signal must promote
# ALONE. The residual case — a fully-lowercase, single-mention name with NO naming template, then
# only pronouns — is past any dictionary-free heuristic (and linking the pronoun fact back to the
# name is COREFERENCE, a separate layer); that is the documented NER/coref escalation (Q2), not faked.
#
# SIGNALS (per token wl = case-folded word, >=3 chars; HARD-VETOED if wl in PROPERNOUN_STOP or
# SENTENCE_STARTER_STOP):
#   cap_mid  — appeared Capitalized MID-sentence (reliable only on well-cased input; a proper noun is
#              capitalized in EVERY position, a common noun only at sentence start).  alone-OK
#   intro    — STRONG naming template: "my name is X", "name's X", "call me/him/her X", "named X",
#              "goes by X", "known as X", "nicknamed X", "aka X".  CASE-INDEPENDENT, high precision.  alone-OK
#   intro_w  — WEAK template: "i'm X", "i am X", "this is X", "that's X", "meet X" — leaks predicate
#              adjectives ("i'm happy"), so CORROBORATING only.
#   poss     — possessive "X's"; CASE-INDEPENDENT but leaks common-noun possessives ("world's",
#              "team's"), so CORROBORATING only.
#   verb     — immediately followed by a subject-verb / copula (has/is/owns/went/...); CASE-
#              INDEPENDENT but leaks gerunds/plurals ("running helps", "dogs are"), CORROBORATING only.
#   occ      — count of subject-context occurrences across the corpus (frequency BONUS, never required).
#
# PROMOTION FORMULA (corpus-aggregated): promote wl iff
#   score = W_CAPMID*cap_mid + W_INTRO*intro + W_INTROW*intro_w + W_POSS*poss + W_VERB*verb
#           + W_FREQ*(occ >= FREQ_MIN)  >=  ACCEPT
# Defaults: cap_mid OR strong-intro OR frequency each independently sufficient; weak-intro/poss/verb
# are CORROBORATING (need a second signal) so a lone "dogs are" / "i'm happy" does NOT promote, while
# "i'm jack ... jack's boat" (0.6 + 0.6) does, fully lowercase. Every weight / ACCEPT / FREQ_MIN is
# env-overridable (ASTHENOS_PROPERNOUN_*) so the policy is tunable without a code change.
#
# COORDINATION (ASTHENOS_PROPERNOUN_COORD, default ON): names coordinate with names, so a token
# conjoined with a HIGH-CONFIDENCE promoted name ("jack and jill", "Pepper and Panda") is promoted by
# ONE-HOP propagation from cap_mid/intro seeds only — catches conjoined subjects the verb signal would
# miss (only the token adjacent to the verb fires). COMPOSITE-PRONOUN COREFERENCE ("jack and jill went
# up the hill. THEY fetched water." — they == {jack, jill}) is a plural-antecedent coref problem and a
# v2 COMPOSITE-ENTITY modeling task (an entity that is a set of member entities), NOT a v1 heuristic —
# the descriptive pronoun fact is not linked back to the members here; that is the Q2/v2 boundary.
def _env_f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


PROPERNOUN_W_CAPMID = _env_f("ASTHENOS_PROPERNOUN_W_CAPMID", 1.0)
PROPERNOUN_W_INTRO = _env_f("ASTHENOS_PROPERNOUN_W_INTRO", 1.0)     # STRONG naming template (alone OK)
PROPERNOUN_W_INTROW = _env_f("ASTHENOS_PROPERNOUN_W_INTROW", 0.6)   # WEAK ("i'm X") — corroborating
PROPERNOUN_W_POSS = _env_f("ASTHENOS_PROPERNOUN_W_POSS", 0.6)
PROPERNOUN_W_VERB = _env_f("ASTHENOS_PROPERNOUN_W_VERB", 0.5)
# frequency is a WEAK corroborator only (default 0.3): in a large store common words ("dogs", "time",
# "nature") recur in verb-adjacent positions and would clear occ>=FREQ_MIN, so freq must NOT be able
# to promote paired with one other leaky signal (verb 0.5 + freq 0.3 = 0.8 < ACCEPT). Capitalization
# (cap_mid) and naming templates are what carry promotion; freq only nudges an already-corroborated name.
PROPERNOUN_W_FREQ = _env_f("ASTHENOS_PROPERNOUN_W_FREQ", 0.3)
PROPERNOUN_ACCEPT = _env_f("ASTHENOS_PROPERNOUN_ACCEPT", 1.0)
PROPERNOUN_FREQ_MIN = int(_env_f("ASTHENOS_PROPERNOUN_FREQ_MIN", 3))
# Capitalization is judged by RATIO, not count: a proper noun is capitalized in ~all its mid-sentence
# occurrences, while a common word ("nature", "awesome") is mostly lowercase and only occasionally
# capitalized (emphasis / stray). strong_cap := cap_mid >= STRONG_MIN AND cap_mid >= lower_mid (at
# least as often capitalized as lowercase). strong_cap scores full weight + exempts from the common-
# word veto; a token capitalized but mostly-lowercase (cap < lower) gets NO capital credit (noise).
PROPERNOUN_CAPMID_STRONG_MIN = int(_env_f("ASTHENOS_PROPERNOUN_CAPMID_STRONG_MIN", 1))
# cap_init = a sentence/utterance-INITIAL capital (non-common). Weaker than cap_mid (position-initial
# caps are ambiguous with sentence starters), so it is a CORROBORATOR (0.6, needs a 2nd signal) — this
# captures "Jack went..." (cap_init + verb) WITHOUT relying on the name recurring mid-sentence, while
# "Dogs are..." stays out (dogs is common-word-vetoed) and "The/Yesterday" stay starter-stopped.
PROPERNOUN_W_CAPINIT = _env_f("ASTHENOS_PROPERNOUN_W_CAPINIT", 0.6)
# A word that is ALSO a common English word / verb form is presumed common: it overrides the veto
# only via an explicit naming template OR HEAVY capitalization (a real common-word pet name like
# "Buddy"/"Pepper" is capitalized many times). A stray 1-3 capitals on "Bet"/"Financial" does NOT.
PROPERNOUN_COMMON_OVERRIDE_MIN = int(_env_f("ASTHENOS_PROPERNOUN_COMMON_OVERRIDE_MIN", 4))

# subject-following verbs / auxiliaries (3rd-person + past), case-folded.
PROPERNOUN_VERB_FOLLOW = {
    "is", "was", "are", "were", "has", "had", "have", "will", "would", "can", "could",
    "owns", "owned", "loves", "loved", "likes", "liked", "hates", "hated", "wants", "wanted",
    "needs", "needed", "went", "goes", "gone", "bought", "buys", "got", "gets", "gave", "gives",
    "made", "makes", "took", "takes", "said", "says", "told", "tells", "lives", "lived", "works",
    "worked", "plays", "played", "enjoys", "enjoyed", "prefers", "preferred", "started", "stopped",
    "moved", "adopted", "named", "keeps", "kept", "runs", "ran", "met", "asked", "called", "found",
    "saw", "sees", "used", "uses", "became", "seems", "looked", "looks", "came", "comes", "brought",
    "spent", "visited", "joined", "left", "stayed", "traveled", "plans", "planned", "thinks",
    "thought", "knows", "knew", "feels", "felt", "decided", "celebrated", "attended", "mentioned",
}

# name-introduction templates — group(1) is the candidate. Case-insensitive (handles lowercase input).
# STRONG: unambiguous naming verbs/phrases (a name almost always follows) → promote alone.
_INTRO_STRONG_RE = re.compile(
    r"\b(?:"
    r"my name is|name'?s|"
    r"(?:call|calls|called|calling)(?:\s+(?:him|her|it|them|us|me))?|"
    r"goes? by|going by|known as|named(?:\s+after)?|nicknamed|aka"
    r")\s+([a-zA-Z][a-zA-Z]{2,})\b",
    re.IGNORECASE)
# WEAK: could be followed by a predicate adjective/noun ("i'm happy", "this is fun") → corroborating only.
_INTRO_WEAK_RE = re.compile(
    r"\b(?:i'?m|i am|this is|that'?s|meet)\s+([a-zA-Z][a-zA-Z]{2,})\b",
    re.IGNORECASE)
_POSS_RE = re.compile(r"\b([a-zA-Z][a-zA-Z]{2,})'s\b")
# coordination — adjacent "W1 (and|,|&) W2"; group1/group2 are the conjoined members. Names
# coordinate with names, so a token conjoined with a HIGH-CONFIDENCE name inherits promotion
# ("jack and jill", "Pepper and Panda"). Propagation is ONE-HOP from cap_mid/intro seeds only.
# "and"/"&" ONLY (no bare comma): a comma is too often an aside/appositive ("Andrew, believes
# strongly, ...") which would fabricate (andrew, believes) pairs. Explicit conjunction = real list.
_COORD_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z]{2,})\s+(?:and|&)\s+([a-zA-Z][a-zA-Z]{2,})\b",
    re.IGNORECASE)
# comma-list enumeration "W, W, (and) W" — REQUIRES a trailing 'and' (a real list, not an arbitrary
# comma run / aside) so "Pepper, Panda, and Precious" links all three; members are filtered + the
# coord-target veto still gates propagation, so a prose list ("home, food, and rest") stays inert.
_LIST_RE = re.compile(
    r"\b[a-zA-Z]{3,}(?:\s*,\s*[a-zA-Z]{3,}){1,6}\s*,?\s+and\s+[a-zA-Z]{3,}\b", re.IGNORECASE)
_PROPERNOUN_COORD = os.environ.get("ASTHENOS_PROPERNOUN_COORD", "1") not in ("0", "", "false", "False")

_SIG_KEYS = ("cap_mid", "cap_init", "intro", "intro_w", "poss", "verb", "lower_mid")
_SIG_ZERO = {"cap_mid": 0, "cap_init": 0, "intro": 0, "intro_w": 0, "poss": 0, "verb": 0,
             "lower_mid": 0, "occ": 0}


# _subject_signal_scan — What: extract per-token subject signals from ONE text →
#     {wl: {"cap_mid","intro","intro_w","poss","verb","occ"}}. Boolean flags per text + occ count.
def _subject_signal_scan(text: str) -> dict[str, dict]:
    sig: dict[str, dict] = {}

    def _bump(wl: str, key: str) -> None:
        if len(wl) < 3 or wl in PROPERNOUN_STOP or wl in SENTENCE_STARTER_STOP:
            return
        d = sig.setdefault(wl, dict(_SIG_ZERO))
        d[key] += 1   # COUNT (corpus totals after merge); booleans derived in _promote_subjects
        d["occ"] += 1

    for m in _INTRO_STRONG_RE.finditer(text):
        _bump(m.group(1).lower(), "intro")
    for m in _INTRO_WEAK_RE.finditer(text):
        _bump(m.group(1).lower(), "intro_w")
    for m in _POSS_RE.finditer(text):
        _bump(m.group(1).lower(), "poss")

    lower_mid: dict[str, int] = {}   # lowercase mid-sentence counts (the capitalization-ratio denom)
    for _sent in _SENT_SPLIT_RE.split(text):
        words = _sent.split()
        for i, raw in enumerate(words):
            w = re.sub(r"'s$", "", raw.strip("\"'()[]{}.,;:!?"))
            wl = w.lower()
            if i > 0:
                if _PROPERNOUN_TOK_RE.match(w):
                    _bump(wl, "cap_mid")
                elif _LOWER_TOK_RE.match(w):
                    lower_mid[wl] = lower_mid.get(wl, 0) + 1
            elif _PROPERNOUN_TOK_RE.match(w):   # i == 0: sentence/utterance-initial capital (corroborator)
                _bump(wl, "cap_init")
            if i + 1 < len(words):
                nxt = re.sub(r"'s$", "", words[i + 1].strip("\"'()[]{}.,;:!?")).lower()
                if nxt in PROPERNOUN_VERB_FOLLOW:
                    _bump(wl, "verb")
    # fold lowercase-mid counts into the candidate signal maps only (bounds memory to candidates)
    for wl, d in sig.items():
        if wl in lower_mid:
            d["lower_mid"] = lower_mid[wl]
    return sig


# _coord_pairs — What: adjacent conjoined token pairs ("jack and jill", "Pepper and Panda") from one
#     text, lowercased + possessive-stripped, both members vetoed-clear. The corpus-wide coordination
#     graph for one-hop name propagation (names coordinate with names).
def _coord_pairs(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for m in _COORD_RE.finditer(text):
        a = m.group(1).lower()
        b = m.group(2).lower()
        if a in PROPERNOUN_STOP or a in SENTENCE_STARTER_STOP:
            continue
        if b in PROPERNOUN_STOP or b in SENTENCE_STARTER_STOP:
            continue
        if len(a) >= 3 and len(b) >= 3:
            pairs.append((a, b))
    # comma-list enumerations "W, W, and W" -> all-pairs among the (filtered) members, so any
    # high-confidence member propagates to the rest of the list ("Pepper, Panda, and Precious").
    for m in _LIST_RE.finditer(text):
        members = [w for w in re.findall(r"[a-zA-Z]{3,}", m.group(0).lower())
                   if w != "and" and w not in PROPERNOUN_STOP and w not in SENTENCE_STARTER_STOP]
        for _i in range(len(members)):
            for _j in range(_i + 1, len(members)):
                pairs.append((members[_i], members[_j]))
    return pairs


# _merge_signals — What: fold one text's signal map into the corpus aggregate (flags OR'd via max,
#     occurrences summed). Used by both build_index (streaming) and _aggregate_signals.
def _merge_signals(agg: dict[str, dict], sig: dict[str, dict]) -> None:
    for wl, d in sig.items():
        a = agg.setdefault(wl, dict(_SIG_ZERO))
        for k in _SIG_KEYS:
            a[k] += d[k]   # SUM counts across the corpus
        a["occ"] += d["occ"]


def _aggregate_signals(per_text: list[dict]) -> dict[str, dict]:
    agg: dict[str, dict] = {}
    for sig in per_text:
        _merge_signals(agg, sig)
    return agg


# _promote_subjects — What: apply the governance formula to the aggregated signals → the promoted
#     subject-entity set. This is the single auditable decision point for the layered policy.
# _vetoed_common — What: the common/morphology veto shared by direct promotion AND coordination. A
#     high-frequency English word, or a gerund/participle (-ing/-ed, never a proper noun), is not a
#     subject. Finite stoplist can't enumerate every verb form, so the morphology clause generalizes it.
def _vetoed_common(wl: str) -> bool:
    return wl in COMMON_WORD_STOP or wl.endswith("ing") or wl.endswith("ed")


# _strong_cap — What: capitalization is proper-noun evidence ONLY when the token is capitalized at
#     least as often as it is lowercase mid-sentence (the RATIO). A mostly-lowercase token with a few
#     stray capitals ("sushi" cap1/lower2) gets NO capital credit — the capital is noise, and (the bug
#     this fixes) such a token must never become a coordination seed and cascade junk ("believes").
def _strong_cap(d: dict) -> bool:
    return d["cap_mid"] >= PROPERNOUN_CAPMID_STRONG_MIN and d["cap_mid"] >= d["lower_mid"]


def _promote_subjects(agg: dict[str, dict]) -> set[str]:
    out: set[str] = set()
    for wl, d in agg.items():
        if _vetoed_common(wl):
            # common word / verb form: presumed common; rescued only by an explicit naming template
            # or HEAVY capitalization (real common-word pet name "Buddy" cap=27, not "bet" cap=1).
            heavy = (d["cap_mid"] >= PROPERNOUN_COMMON_OVERRIDE_MIN
                     and d["cap_mid"] >= d["lower_mid"])
            if not (d["intro"] > 0 or heavy):
                continue
            strong_cap = heavy
        else:
            strong_cap = _strong_cap(d)
        cap_w = PROPERNOUN_W_CAPMID if strong_cap else 0.0   # no weak tier: below-ratio cap == noise
        score = (cap_w
                 + PROPERNOUN_W_CAPINIT * (1 if d["cap_init"] else 0)   # sentence/utterance-initial (weak)
                 + PROPERNOUN_W_INTRO * (1 if d["intro"] else 0)
                 + PROPERNOUN_W_INTROW * (1 if d["intro_w"] else 0)
                 + PROPERNOUN_W_POSS * (1 if d["poss"] else 0)
                 + PROPERNOUN_W_VERB * (1 if d["verb"] else 0)
                 + PROPERNOUN_W_FREQ * (1 if d["occ"] >= PROPERNOUN_FREQ_MIN else 0))
        if score >= PROPERNOUN_ACCEPT:
            out.add(wl)
    return out


# _high_conf_subjects — What: tokens promoted via a HIGH-PRECISION signal (cap_mid or strong intro).
#     Coordination propagation seeds ONLY from these, so a leaky verb/poss promotion can't cascade.
def _high_conf_subjects(agg: dict[str, dict]) -> set[str]:
    return {wl for wl, d in agg.items() if _strong_cap(d) or d["intro"] > 0}


# _propagate_coord — What: ONE-HOP coordination propagation. A token conjoined with a high-confidence
#     promoted name is itself promoted ("my name is jack ... jack and jill" → jill). Non-transitive
#     (reads seeds from `high_conf`, never from freshly-propagated tokens) to bound false positives;
#     downstream rarity-weighting further neuters any stray promotion (a singleton bridges nothing).
def _propagate_coord(promoted: set[str], high_conf: set[str],
                     pairs: list[tuple[str, str]]) -> set[str]:
    if not _PROPERNOUN_COORD or not pairs:
        return promoted
    out = set(promoted)
    seeds = promoted & high_conf
    for a, b in pairs:
        # never propagate INTO a common word / verb form ("Audrey and dogs", "Andrew and believes")
        if a in seeds and not _vetoed_common(b):
            out.add(b)
        if b in seeds and not _vetoed_common(a):
            out.add(a)
    return out


# ── Cross-node coreference (FEAT-2026-06-21 V2 expansion 2) ───────────────────────────────────
# A fact stated with a PRONOUN in a node that does not name its subject ("She's a beautiful sailboat."
# after "...I call Sally.") is unreachable by subject anchoring — the node carries no subject entity.
# This gated pass walks each CHAIN in member order, carries the most-recent UNAMBIGUOUS subject (exactly
# one promoted subject in the node), and attributes it to a following pronoun-bearing node that names NO
# subject of its own. Gated ASTHENOS_ENTITY_COREF (default OFF -> byte-identical). Conservative to bound
# the known coref failure modes: needs a chain, a single unambiguous antecedent (>1 subject -> reset, no
# guess), an actual subject pronoun, and a node with no own subject. LIMITATION: recency without gender/
# number agreement can mis-attribute ("Audrey ... He ...") -> that is the NER/coref-model escalation.
# ── Common-noun SALIENT TOPICS (FEAT-2026-06-21 V2 expansion 3) ───────────────────────────────
# Proper-noun promotion is subjects-only (v1). A common noun BOUND to a promoted subject's possessive
# ("Audrey's dogs", "Andrew's job") >= MIN times is a SALIENT topic worth anchoring — distinct from the
# generic common words the veto (correctly) drops, because the subject-binding + frequency is the
# salience signal. Gated ASTHENOS_ENTITY_COMMONNOUN (default OFF). Topics are kept SEPARATE from the
# subject set: they are assigned to nodes (so queries anchor on them) but excluded from coref/2-hop
# antecedents (a topic is not a person). Concrete nouns only (drops -ing/-ed verb forms).
_POSS_NOUN_RE = re.compile(r"\b([a-zA-Z][a-zA-Z]{1,})'s\s+([a-zA-Z][a-zA-Z]{2,})\b")


def _salient_topics(memory_dir: Path, promoted: set[str], min_count: int) -> set[str]:
    if not promoted:
        return set()
    cnt: dict[str, int] = {}
    for p in _nodes_dir(memory_dir).glob("*.md"):
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in _POSS_NOUN_RE.finditer(text):
            if m.group(1).lower() not in promoted:
                continue
            noun = m.group(2).lower()
            if (noun not in promoted and noun not in SENTENCE_STARTER_STOP
                    and not noun.endswith(("ing", "ed")) and len(noun) >= 3):
                cnt[noun] = cnt.get(noun, 0) + 1
    return {n for n, c in cnt.items() if c >= min_count}


# GROUP-AWARE coref + composite reference (FEAT-2026-06-21 expansion 2 + composite redteam). PLURAL
# pronouns (they/them/their) resolve to the whole recent GROUP ("Jack and Jill ... They climbed"); SINGULAR
# pronouns (she/he) only to a sole unambiguous antecedent. "our/we/us" is a 1st-person-plural COMPOSITE of
# the conversation participants -> attribute the node to the OTHER participant(s) too ("John: our son Kyle"
# -> also Maria, the other speaker), closing the operator's "our" gap.
_PRONOUN_PLURAL_RE = re.compile(r"\b(they|them|their|theirs)\b", re.IGNORECASE)
_PRONOUN_SING_RE = re.compile(r"\b(she|he|her|him|his|hers)\b", re.IGNORECASE)
_OUR_RE = re.compile(r"\b(our|ours|we|us)\b", re.IGNORECASE)
# the SPEAKER of a turn ("[date] Speaker: ...") is the turn's "I" — never the antecedent of a
# third-person pronoun in that same turn, so it must be excluded from the coref subject set.
_SPEAKER_RE = re.compile(r"\]\s*([A-Za-z][A-Za-z .'-]{0,30}?)\s*:")


def _node_speaker(text: str) -> str | None:
    m = _SPEAKER_RE.search(text)
    return m.group(1).strip().lower() if m else None


def _coref_pass(memory_dir: Path, node_to_entities: dict, entity_to_nodes: dict,
                promoted: set[str]) -> int:
    chains_dir = memory_dir / "chains"
    if not promoted or not chains_dir.is_dir():
        return 0
    nodes_dir = _nodes_dir(memory_dir)
    added = 0

    def _add(fn: str, ent: str) -> None:
        nonlocal added
        lst = node_to_entities.setdefault(fn, [])
        if ent not in lst:
            lst.append(ent)
            lst.sort()
            entity_to_nodes.setdefault(ent, []).append(fn)
            added += 1

    for cf in sorted(chains_dir.glob("*.json")):
        try:
            chain = json.loads(cf.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        members = chain.get("members", [])
        texts: dict[str, str] = {}
        participants: set[str] = set()
        for m in members:
            fn = (m.get("file") or "").split("/")[-1]
            if not fn:
                continue
            try:
                texts[fn] = (nodes_dir / fn).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                texts[fn] = ""
            sp = _node_speaker(texts[fn])
            if sp:
                participants.add(sp)
        part_subj = participants & promoted   # promoted conversation participants (real people)

        recent: set[str] = set()              # non-speaker subjects of the last subject-bearing node
        for m in members:
            fn = (m.get("file") or "").split("/")[-1]
            if not fn:
                continue
            text = texts.get(fn, "")
            speaker = _node_speaker(text)
            # COMPOSITE "our/we": shared possession by the conversation participants
            if _OUR_RE.search(text) and part_subj:
                for p in part_subj:
                    if p != speaker:
                        _add(fn, p)
            own_subj = (set(node_to_entities.get(fn, [])) & promoted) - ({speaker} if speaker else set())
            if own_subj:
                recent = set(own_subj)        # carry the GROUP (1 or more)
                continue
            if not recent:
                continue
            if _PRONOUN_PLURAL_RE.search(text):           # they/them -> the whole recent group
                for e in recent:
                    if e != speaker:
                        _add(fn, e)
            elif _PRONOUN_SING_RE.search(text) and len(recent) == 1:  # she/he -> sole antecedent
                e = next(iter(recent))
                if e != speaker:
                    _add(fn, e)
    return added


# _subject_entities_in — What: which PROMOTED subjects occur as standalone tokens in this text
#     (case-folded, possessive-stripped). The per-node assignment step of the two-pass build.
def _subject_entities_in(text: str, promoted: set[str]) -> set[str]:
    if not promoted:
        return set()
    found: set[str] = set()
    for raw in _WORD_TOK_RE.findall(text):
        wl = re.sub(r"'s$", "", raw).strip("'").lower()
        if wl in promoted:
            found.add(wl)
    return found


# _proper_noun_entities — What: gated proper-noun/subject family for ONE text. With `promoted` (the
#     corpus-promoted subject set computed by build_index pass-1, or the index's known entities at
#     query time), assign those subjects present here. Without it (standalone / no-index), promote
#     from THIS text's own signals so the function is still usable in isolation (tests, ad-hoc).
def _proper_noun_entities(text: str, promoted: set[str] | None = None) -> set[str]:
    if promoted is not None:
        return _subject_entities_in(text, promoted)
    agg = _aggregate_signals([_subject_signal_scan(text)])
    local = _promote_subjects(agg)
    local = _propagate_coord(local, _high_conf_subjects(agg), _coord_pairs(text))
    return local


# extract_entities — What: collect the lowercased entity/identifier set from one node's
#     text across six pattern families (code spans, hyphen/underscore ids, file names,
#     ALLCAPS acronyms, issue/version tokens, Capitalized multi-word phrases) plus a GATED
#     proper-noun subject family (FEAT-2026-06-21). `confirmed` carries corpus-wide proper
#     nouns so a subject-initial mention is bridged even in a short single-mention atom.
def extract_entities(text: str, confirmed: set[str] | None = None) -> set[str]:
    ents: set[str] = set()

    for m in re.findall(r"`([^`\n]{2,40})`", text):
        s = m.strip()
        if s and not s.isdigit():
            ents.add(s.lower())

    for m in re.findall(
            r"\b[a-zA-Z][a-zA-Z0-9]+(?:[_\-][a-zA-Z0-9]+){1,}\b", text):
        if len(m) >= 5 and m.lower() not in COMMON_HYPHEN_STOP:
            ents.add(m.lower())

    for m in re.findall(
            r"[A-Za-z0-9_\-./]+\.(?:py|md|json|sh|cu|c|h|txt|toml|gguf|enc|loer)\b",
            text):
        ents.add(m.lower())

    for m in re.findall(r"\b[A-Z]{3,}[0-9]*\b", text):
        if m not in ALLCAPS_STOP and len(m) <= 12:
            ents.add(m.lower())

    for m in re.findall(r"#\d{3,}", text):
        ents.add(m)
    for m in re.findall(r"\bv\d+(?:\.\d+){1,3}\b", text):
        ents.add(m.lower())

    for m in re.findall(
            r"\b(?:[A-Z][a-z]{2,})(?:\s+[A-Z][a-z]{2,}){1,2}\b", text):
        s = m.lower()
        if s not in COMMON_HYPHEN_STOP:
            ents.add(s)

    # FEAT-2026-06-21 proper-noun subjects (GATED default-OFF). The six families above are tuned
    # for a code/dev store and miss SINGLE-name conversational subjects (Audrey, Pixie, Pepper),
    # so subject-anchored retrieval can't assemble "all atoms about X" (the derivability gap). The
    # helper captures both mid-sentence AND corroborated sentence-INITIAL subjects — the latter is
    # the structural fix: distilled atoms phrase facts subject-first, so the subject is exactly the
    # token a blanket index-0 skip would lose. Gated by ASTHENOS_ENTITY_PROPERNOUN so the dev/
    # technical store stays BYTE-IDENTICAL until enabled (Q4a); proper-nouns only in v1 (Q3a);
    # heuristic, no model dependency (Q2a).
    if os.environ.get("ASTHENOS_ENTITY_PROPERNOUN", "0") not in ("0", "", "false", "False"):
        ents |= _proper_noun_entities(text, confirmed)

    return ents
# extract_entities — Why: a node bridges another only on a SHARED specific entity, so each
#     family targets a class of stable identifier (a path, an acronym, an issue id) and the
#     length/stoplist guards drop generic words; lowercasing makes the match case-insensitive.


# build_index — What: scan every nodes/*.md, extract its entities, and write the inverted
#     entity → [nodes] map (plus per-node entity lists and bridge/singleton counts) to
#     vector_index/entity_bridges.json; return the same dict.
def build_index(memory_dir: Path) -> dict:
    nodes_dir = _nodes_dir(memory_dir)
    index_path = _index_path(memory_dir)

    entity_to_nodes: dict[str, list[str]] = {}
    node_to_entities: dict[str, list[str]] = {}

    md_files = sorted(nodes_dir.glob("*.md"))

    # SUBJECT-SIGNAL PASS (FEAT-2026-06-21, proper-noun family only). When the proper-noun family is
    # enabled, a first pass aggregates the layered subject signals (cap_mid / intro / intro_w / poss /
    # verb / frequency) across the WHOLE corpus, then `_promote_subjects` applies the governance
    # formula once to yield the promoted subject set. Pass 2 assigns those promoted subjects to every
    # node they appear in — so a short single-mention atom ("Audrey owns three dogs: Pixie, ...") is
    # bridged under `audrey` from corpus-wide evidence, and a fully-lowercase "my name is jack" still
    # promotes `jack` via the case-independent signals. Flag OFF → `promoted` stays None → the gated
    # block in extract_entities is skipped → behavior is byte-identical to the six legacy families.
    promoted: set[str] | None = None
    if os.environ.get("ASTHENOS_ENTITY_PROPERNOUN", "0") not in ("0", "", "false", "False"):
        agg: dict[str, dict] = {}
        coord_pairs: list[tuple[str, str]] = []
        for p in md_files:
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            _merge_signals(agg, _subject_signal_scan(text))
            coord_pairs.extend(_coord_pairs(text))
        promoted = _promote_subjects(agg)
        promoted = _propagate_coord(promoted, _high_conf_subjects(agg), coord_pairs)

    # COMMON-NOUN SALIENT TOPICS (expansion 3, gated ASTHENOS_ENTITY_COMMONNOUN, default OFF). Topics
    # are assigned to nodes (so queries anchor on them) but kept SEPARATE from `promoted` so they never
    # act as coref/2-hop antecedents (a topic is not a person). assign_set = subjects | topics.
    assign_set = promoted
    if promoted and os.environ.get("ASTHENOS_ENTITY_COMMONNOUN", "0") not in ("0", "", "false", "False"):
        try:
            _tmin = int(os.environ.get("ASTHENOS_ENTITY_COMMONNOUN_MIN", "3"))
        except (TypeError, ValueError):
            _tmin = 3
        assign_set = promoted | _salient_topics(memory_dir, promoted, _tmin)

    for p in md_files:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        ents = extract_entities(text, assign_set)
        node_to_entities[p.name] = sorted(ents)
        for e in ents:
            entity_to_nodes.setdefault(e, []).append(p.name)

    # CROSS-NODE COREFERENCE (FEAT-2026-06-21 expansion 2, gated ASTHENOS_ENTITY_COREF, default OFF ->
    # this is a no-op so the index is byte-identical). Attributes a recent unambiguous subject to a
    # following pronoun-only node so pronoun-described facts bridge under their subject.
    if (promoted and os.environ.get("ASTHENOS_ENTITY_COREF", "0")
            not in ("0", "", "false", "False")):
        _coref_pass(memory_dir, node_to_entities, entity_to_nodes, promoted)

    bridge_count = sum(1 for nodes in entity_to_nodes.values()
                       if len(nodes) >= 2)
    singleton_count = sum(1 for nodes in entity_to_nodes.values()
                          if len(nodes) == 1)

    out = {
        "n_nodes": len(node_to_entities),
        "n_entities_total": len(entity_to_nodes),
        "n_bridge_entities": bridge_count,
        "n_singleton_entities": singleton_count,
        "entity_to_nodes": entity_to_nodes,
        "node_to_entities": node_to_entities,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(out, indent=2))
    return out
# build_index — Why: the index is regenerated on demand (no graph DB, no incremental
#     maintenance), so the whole nodes/ tree is rescanned each build; a read OSError on one
#     node is skipped rather than aborting the build.


def load_index(memory_dir: Path) -> dict | None:
    index_path = _index_path(memory_dir)
    if not index_path.exists():
        return None
    return json.loads(index_path.read_text(encoding="utf-8"))


# ── REM-governed reversible re-index (FEAT-2026-06-21 Q5) ─────────────────────────────────────
# When the proper-noun/subject governance is ENABLED, an index rebuild changes which atoms bridge —
# a behavior change on the live recall path. The proposal requires: re-index only during REM, keep a
# per-cycle ROLLBACK snapshot, and have the OPERATOR confirm-or-rollback on wake. These helpers are
# the reversible machinery; the REM subscriber (_sub_entity_index) calls rem_reindex when the family
# is on, and an operator tool calls confirm/rollback. Snapshot+pending live beside the index file.
def _snapshot_path(memory_dir: Path) -> Path:
    return memory_dir / "vector_index" / "entity_bridges.snapshot.json"


def _pending_path(memory_dir: Path) -> Path:
    return memory_dir / "vector_index" / "entity_bridges.PENDING.json"


def reindex_pending(memory_dir: Path) -> dict | None:
    """The pending-confirm marker (before/after counts) if a REM re-index awaits operator review."""
    p = _pending_path(memory_dir)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _counts(idx: dict | None) -> dict:
    idx = idx or {}
    return {"n_entities_total": idx.get("n_entities_total", 0),
            "n_bridge_entities": idx.get("n_bridge_entities", 0),
            "n_nodes": idx.get("n_nodes", 0)}


def rem_reindex(memory_dir: Path, ts: float | None = None) -> dict:
    """Snapshot the current entity index, rebuild it (build_index reads ASTHENOS_ENTITY_PROPERNOUN),
    and write a PENDING marker for operator confirm-or-rollback. Returns the marker dict. Caller is
    responsible for the REM gate; this is the reversible mechanism, not the schedule."""
    ip = _index_path(memory_dir)
    sp = _snapshot_path(memory_dir)
    before = _counts(load_index(memory_dir))
    if ip.exists():
        sp.write_text(ip.read_text(encoding="utf-8"), encoding="utf-8")  # rollback snapshot
    out = build_index(memory_dir)
    meta = {"status": "pending", "ts": ts, "snapshot": sp.name,
            "before": before, "after": _counts(out),
            "propernoun": os.environ.get("ASTHENOS_ENTITY_PROPERNOUN", "0")}
    _pending_path(memory_dir).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def rollback_index(memory_dir: Path) -> bool:
    """Restore entity_bridges.json from the REM snapshot (operator rejected the re-index). Returns
    True if a snapshot existed and was restored."""
    sp = _snapshot_path(memory_dir)
    ip = _index_path(memory_dir)
    if not sp.exists():
        return False
    ip.write_text(sp.read_text(encoding="utf-8"), encoding="utf-8")
    sp.unlink()
    pp = _pending_path(memory_dir)
    if pp.exists():
        pp.unlink()
    return True


def confirm_index(memory_dir: Path) -> bool:
    """Accept the REM re-index (operator confirmed): discard the snapshot + pending marker, keeping
    the rebuilt index live. Returns True if a pending marker was cleared."""
    sp = _snapshot_path(memory_dir)
    pp = _pending_path(memory_dir)
    had = pp.exists()
    if pp.exists():
        pp.unlink()
    if sp.exists():
        sp.unlink()
    return had


# ── 2-HOP subject traversal (FEAT-2026-06-21 V2 expansion, graph Q1b) ─────────────────────────
# A 1-hop bridge only reaches atoms that NAME a query entity. Many derivable facts live in atoms about
# a RELATED entity that DON'T name the subject ("Pixie curls up in her bed" — no "Audrey"). 2-hop walks
# the co-occurrence graph: query subject -> its strongest, SPECIFIC neighbors (entities co-occurring in
# the subject's atoms, up-weighted when globally RARE, so "pixie"/"pepper" beat "dogs"/"nature") -> those
# neighbors' atoms. Gated ASTHENOS_BRIDGE_2HOP (default OFF -> query_bridges byte-identical). Caps:
# neighbors top-N, drop neighbors in > NEIGHBOR_MAX_FRAC of all nodes (too common to be a real relation),
# scan at most SEED_NODES of a mega-subject's nodes (audrey=600 -> bounded cost).
_NEIGHBOR_TOK_RE = re.compile(r"[a-z][a-z]{2,}\Z")  # single alpha word (no digits/_/./space)
# shared with semantic_recall's coverage gate: 2-hop neighbor expansion helps LIST/relational queries
# but pollutes a POINT query's bridge reserve (measured: drum/Jolene -> "NOT MENTIONED"), so restrict it
# to multiplicity-intent queries; point queries get pure 1-hop (== today).
_BRIDGE_INTENT_RE = re.compile(
    r"\bnames\b|\blist\b|\bwhat are\b|\bwhich\b|\ball (of|the)\b|\beach\b|\bboth\b")


def _2hop_env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _neighbors(idx: dict, seeds: set[str], topn: int) -> list[str]:
    """Top-N SPECIFIC neighbor entities of the seed entities (co-occur often, globally rare)."""
    e2n = idx["entity_to_nodes"]
    n2e = idx.get("node_to_entities", {})
    n_total = max(idx.get("n_nodes", 1), 1)
    max_frac = float(os.environ.get("ASTHENOS_BRIDGE_2HOP_NEIGHBOR_MAX_FRAC", "0.30"))
    seed_cap = _2hop_env_int("ASTHENOS_BRIDGE_2HOP_SEED_NODES", 400)
    cooc: dict[str, float] = {}
    for s in seeds:
        for n in (e2n.get(s, [])[:seed_cap]):
            for e in n2e.get(n, []):
                if e in seeds:
                    continue
                # a real neighbor entity is a single alpha word (drops per-node stems "s01_t000",
                # file names, phrases "hey audrey") seen in >=2 nodes (a singleton bridges nothing
                # and its 1/g=1.0 weight would otherwise dominate).
                if not _NEIGHBOR_TOK_RE.match(e):
                    continue
                g = len(e2n.get(e, []))
                if g < 2 or g > max_frac * n_total:
                    continue
                cooc[e] = cooc.get(e, 0.0) + 1.0 / g   # co-occurrence up-weighted by neighbor rarity
    return [e for e, _ in sorted(cooc.items(), key=lambda kv: -kv[1])[:topn]]


# query_bridges — What: given a free-text query, derive its entities, look each up in the
#     loaded index, and return the top-N nodes that share those entities (each scored by the
#     rarity-weighted count of matched entities), plus the matched entities and a rationale.
def query_bridges(memory_dir: Path, query: str,
                  max_bridge_nodes: int = 8,
                  min_entity_len: int = 3,
                  loose_match: bool = False,
                  loose_min_token_len: int = 5,
                  loose_max_per_token: int = 20) -> dict:
    idx = load_index(memory_dir)
    if idx is None:
        return {"error": "no entity index — run memory_entity_index.py build"}

    known: set[str] = set(idx["entity_to_nodes"].keys())

    # `confirmed=known` lets the gated proper-noun family corroborate a query subject against the
    # index's known entities (so a possessive/lowercase subject in the query — "audrey's dogs?" —
    # resolves to the `audrey` bridge). Flag OFF → extract_entities ignores it → byte-identical.
    q_ents = extract_entities(query, confirmed=known)

    # KnownTokenAugment — What: also add any single token / adjacent-token bigram of the
    #     query that already EXISTS as an index entity, beyond what extract_entities found.
    q_lower = query.lower()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_\-./]{2,}", q_lower):
        if tok in known:
            q_ents.add(tok)

    tokens = re.findall(r"[a-z][a-z0-9]{2,}", q_lower)
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]} {tokens[i+1]}"
        if bg in known:
            q_ents.add(bg)
    # KnownTokenAugment — Why: extract_entities applies the same length/stoplist guards to
    #     the query as to nodes, so a real index entity phrased plainly in the query could be
    #     missed; gating the augmentation on `tok in known` only ever adds entities the index
    #     can actually bridge on, never noise.

    # LooseMatch — What: (opt-in; the include_vector=False fast-recall path) also add known
    #     index entities that CONTAIN a query content token (>= loose_min_token_len chars), so a
    #     plainly-phrased concept ('epiphanies', 'hebbian') reaches the richer underscored entity
    #     it names ('epiphanies_v3', 'project_samia_hebbian_episodic_binding'). Bounded to the
    #     loose_max_per_token RAREST matches per token (rare entity = specific bridge); the
    #     downstream rarity weighting + max_bridge_nodes cap keep common-entity noise from ranking.
    # LooseMatch — Why: exact KnownTokenAugment misses 'epiphanies' vs 'epiphanies_v3', so the
    #     embed-free fast recall surfaced only coincidental rarity-1 tokens. Substring + rarity
    #     recovers the genuinely relevant bridges. Default OFF keeps the semantic-recall and
    #     context-extension callers (which pair this with vector cosine) byte-identical.
    if loose_match:
        _e2n = idx["entity_to_nodes"]
        for _tok in {t for t in re.findall(r"[a-z][a-z0-9]{%d,}" % (loose_min_token_len - 1), q_lower)}:
            _cands = [e for e in known if _tok in e and e not in q_ents]
            _cands.sort(key=lambda e: len(_e2n.get(e, [])))
            for _e in _cands[:loose_max_per_token]:
                q_ents.add(_e)

    q_ents = {e for e in q_ents if len(e) >= min_entity_len}
    if not q_ents:
        return {"matched_entities": [], "matched_1hop": [], "neighbors_2hop": [],
                "bridge_nodes": [], "rationale": "no entities matched index"}

    # RarityWeightedScore — What: accumulate a per-node score across matched entities, where
    #     each entity contributes 1/len(nodes-it-appears-in) to every node it touches.
    node_scores: dict[str, dict] = {}
    matched: list[str] = []
    for e in q_ents:
        nodes = idx["entity_to_nodes"].get(e, [])
        if not nodes:
            continue
        matched.append(e)
        weight = 1.0 / max(len(nodes), 1)
        for n in nodes:
            d = node_scores.setdefault(n, {"score": 0.0, "entities": []})
            d["score"] += weight
            d["entities"].append(e)
    # RarityWeightedScore — Why: a rare entity (in few nodes) is a stronger bridge signal
    #     than a common one (an inverse-document-frequency weighting), so 1/len(nodes) up-
    #     weights the distinctive shared entities that actually connect two chains.

    # 2-HOP traversal (gated ASTHENOS_BRIDGE_2HOP, default OFF). Expand the matched set with the query
    # subjects' specific neighbors, and add the neighbors' atoms to the candidate pool at a discount, so
    # facts about a related entity that DON'T name the subject become reachable. matched_entities returns
    # the neighbors too -> atom_retrieve's coverage pass treats them as subject-matched candidates.
    hop2: list[str] = []
    if (matched and os.environ.get("ASTHENOS_BRIDGE_2HOP", "0") not in ("0", "", "false", "False")
            and _BRIDGE_INTENT_RE.search(query.lower())):
        _topn = _2hop_env_int("ASTHENOS_BRIDGE_2HOP_NEIGHBORS", 8)
        _disc = float(os.environ.get("ASTHENOS_BRIDGE_2HOP_DISCOUNT", "0.5"))
        hop2 = _neighbors(idx, set(matched), _topn)
        for e in hop2:
            nodes = idx["entity_to_nodes"].get(e, [])
            weight = (1.0 / max(len(nodes), 1)) * _disc   # 2-hop atoms rank below 1-hop
            for n in nodes:
                d = node_scores.setdefault(n, {"score": 0.0, "entities": []})
                d["score"] += weight
                d["entities"].append(e)

    ordered = sorted(node_scores.items(), key=lambda kv: -kv[1]["score"])
    bridge_nodes = [
        {"node": n, "score": d["score"], "entities": d["entities"]}
        for n, d in ordered[:max_bridge_nodes]
    ]
    return {
        "matched_entities": sorted(set(matched) | set(hop2)),
        "matched_1hop": sorted(matched),
        "neighbors_2hop": sorted(hop2),
        "bridge_nodes": bridge_nodes,
        "rationale": (f"{len(matched)} query entities matched"
                      + (f" (+{len(hop2)} 2-hop neighbors)" if hop2 else "")
                      + f", {len(node_scores)} bridge candidates → top {len(bridge_nodes)}"),
    }


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.entity_index
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Carved from memory_entity_index.py (library plane extraction).
# Layer:      core (pure library, no daemon dependency)
# Role:       inter-chain entity-bridge index
# Stability:  stable -- inter-chain entity-bridge index; API parameterized on memory_dir.
# ErrorModel: query_bridges returns {"error": ...} when no index has been built, and an
#             empty bridge set when the query yields no indexed entities; build_index skips
#             a node it cannot read (OSError) rather than aborting; load_index returns None
#             when the index file is absent.
# Depends:    json, re, pathlib (stdlib only).
# Exposes:    build_index, load_index, query_bridges, extract_entities.
#             Constants: ALLCAPS_STOP, COMMON_HYPHEN_STOP.
# Lines:      ~250
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
