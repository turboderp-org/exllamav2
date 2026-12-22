r"""Proactive regex-pattern banning as a logit-mask filter.

Unlike the detect-and-rewind banned_strings path (and the antislop-vllm
reference's validate-and-backtrack sampler), this filter never rewinds: at every
sampling position it computes the set of tokens whose decoded text would complete
a banned regex match against the generated tail, and masks exactly those logits.
Because banned tokens are never emitted, the feature composes with speculative
decoding (MTP/EAGLE/DFlash), tensor parallelism and multi-batch: the mask is
applied to the target's verify logits per position, so a banned draft token is
simply rejected by the normal acceptance math.

Performance design (measured on the Gemma-4 262k vocab):
  * Unarmed steps cost tens of microseconds. Match-start "births" are gated by
    cheap required-literal presence checks; a birth whose window lacks the
    literals is DEFERRED (viability is monotone, and a completion needs every
    required literal, so nothing can be missed) and re-gated only when a literal
    occurrence enters its window or the window completes.
  * Armed steps reduce candidates with precomputed literal indexes (only 262 of
    262144 Gemma tokens contain "but"), then a cheap per-pattern signature
    prefilter (e.g. `but\s`), then anchored exact completion tests.
  * When every required literal is already present in the partial match (tail
    ends "...but" waiting for whitespace), a per-character probe plus a
    first-character index bans whole token classes (all space-prefixed tokens)
    without per-token tests.

Requires the third-party `regex` module for partial matching (a match that runs
off the end of the tail is a pending violation). Patterns are compiled with
IGNORECASE | MULTILINE | DOTALL, matching the antislop reference banlists.
Matches are bounded by a tail window (default 512 chars); patterns with unbounded
repetition can only be enforced within that window, like the reference's
regex_max_span_tokens safety cap. Lookbehinds that reach across a token boundary
are handled by widening the internal-match candidate gate (still exact).
"""

from __future__ import annotations

import re
import sre_parse
import string
import threading

import torch

from exllamav2.generator.filters.base import ExLlamaV2Filter

try:
    import regex as _re_partial
except ImportError:
    _re_partial = None


# One-to-one typographic apostrophe fold (offset-preserving), as in the reference
# RegexValidator, so `it'?s` also matches "it's" with a curly apostrophe.
_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'"})

_FLAGS = None  # set on first engine build (regex module flags)

_WINDOW_CAP = 512        # max tail chars kept for unbounded patterns
_MAX_STARTS = 256        # safety cap on concurrent partial-match starts/pattern
_MAX_PENDING = 8192      # safety cap on deferred birth positions/pattern
_MAX_EXACT_TESTS = 20000  # per-mask exact-test budget warning threshold

_BYTE_PIECE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_WS = set(string.whitespace)


def _parse(pattern_str):
    return sre_parse.parse(pattern_str)


def _walk_all(seq):
    for op, av in seq:
        yield op, av
        if op == sre_parse.SUBPATTERN:
            yield from _walk_all(av[-1])
        elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
            yield from _walk_all(av[2])
        elif op == sre_parse.BRANCH:
            for br in av[1]:
                yield from _walk_all(br)


def _merge_literals(pattern_str):
    """-> (required literal strings len>=2 in spine order, ordered, max_span,
    min_match_len, req_dist). req_dist[j] = max chars from match start through
    the end of required literal j (bounds the deferred-birth re-gate range).
    Conservative: anything not understood yields no requirement (candidate
    sets stay supersets -> exact tests keep it sound)."""
    lits = []
    dists = {}
    ordered = True
    unbounded = False
    span = 0

    def _rec(run):
        if run:
            dists[run] = max(dists.get(run, 0), span)

    def lit_run(seq):
        nonlocal span
        out = []
        for op, av in seq:
            if op == sre_parse.LITERAL:
                out.append(chr(av))
                span += 1
            else:
                if out:
                    run = "".join(out)
                    lits.append(run)
                    _rec(run)
                    out = []
                walk(op, av)
        if out:
            run = "".join(out)
            lits.append(run)
            _rec(run)

    def walk(op, av):
        nonlocal ordered, unbounded, span
        if op == sre_parse.LITERAL:
            c = chr(av)
            lits.append(c)
            span += 1
            _rec(c)
        elif op in (sre_parse.ANY, sre_parse.IN, sre_parse.CATEGORY,
                    sre_parse.NOT_LITERAL):
            span += 1
        elif op == sre_parse.SUBPATTERN:
            lit_run(av[-1])
        elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT,
                    getattr(sre_parse, "POSSESSIVE_REPEAT", sre_parse.MAX_REPEAT)):
            lo, hi, body = av
            if hi == sre_parse.MAXREPEAT:
                unbounded = True
                span = _WINDOW_CAP
            else:
                span += hi * _body_span(body)
            if lo >= 1:
                lit_run(body)
                if lo >= 2 and len(body) == 1 and body[0][0] == sre_parse.LITERAL:
                    run = chr(body[0][1]) * lo
                    lits.append(run)
                    _rec(run)
        elif op == sre_parse.BRANCH:
            branch_lits = []
            for br in av[1]:
                saved = lits[:]
                lits.clear()
                lit_run(br)
                branch_lits.append(set(lits))
                lits.clear()
                lits.extend(saved)
            common = set.intersection(*branch_lits) if branch_lits else set()
            if common:
                ordered = False
                lits.extend(sorted(common))
                for c in common:
                    dists[c] = _WINDOW_CAP  # branch position unreliable
            span += max((_body_span(br) for br in av[1]), default=0)
        elif op in (sre_parse.ASSERT, sre_parse.ASSERT_NOT):
            pass
        elif op == sre_parse.AT:
            pass
        elif op == sre_parse.GROUPREF:
            ordered = False
        else:
            ordered = False

    def _body_span(body):
        s = 0
        for op, av in body:
            if op in (sre_parse.LITERAL, sre_parse.ANY, sre_parse.IN,
                      sre_parse.CATEGORY, sre_parse.NOT_LITERAL):
                s += 1
            elif op == sre_parse.SUBPATTERN:
                s += _body_span(av[-1])
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                lo, hi, b = av
                s += (hi if hi != sre_parse.MAXREPEAT else _WINDOW_CAP) * _body_span(b)
            elif op == sre_parse.BRANCH:
                s += max((_body_span(br) for br in av[1]), default=0)
        return s

    def _body_min(body):
        s = 0
        for op, av in body:
            if op in (sre_parse.LITERAL, sre_parse.ANY, sre_parse.IN,
                      sre_parse.CATEGORY, sre_parse.NOT_LITERAL):
                s += 1
            elif op == sre_parse.SUBPATTERN:
                s += _body_min(av[-1])
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                s += av[0] * _body_min(av[2])
            elif op == sre_parse.BRANCH:
                s += min((_body_min(br) for br in av[1]), default=0)
        return s

    tree = _parse(pattern_str)
    lit_run(tree)
    merged = []
    for l in lits:
        if merged and len(merged[-1]) == 1 and len(l) == 1:
            merged[-1] += l
            dists[merged[-1]] = dists.get(l, span)
        else:
            merged.append(l)
    req = [l for l in merged if len(l) >= 2]
    span = min(span, _WINDOW_CAP) if not unbounded else _WINDOW_CAP
    req_dist = [min(dists.get(l, span), _WINDOW_CAP) for l in req]
    return req, ordered, span, _body_min(tree), req_dist


def _tail_literal_only(pattern_str):
    """True when, after the LAST required literal on the concatenation spine,
    only literal chars / whitespace categories / punctuation classes remain
    (optionally repeated). Then the viable-next-character probe set can be
    bounded to those chars; otherwise any character may continue the match and
    the probe must cover every token first-character (slower, still exact)."""
    try:
        tree = _parse(pattern_str)
    except Exception:
        return False, set()

    def spine_literals(seq):
        idx = []
        for i, (op, av) in enumerate(seq):
            if op == sre_parse.LITERAL:
                idx.append(i)
            elif op == sre_parse.SUBPATTERN:
                if spine_literals(av[-1]):
                    idx.append(i)
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT) and av[0] >= 1:
                if spine_literals(av[2]):
                    idx.append(i)
        return idx

    idxs = spine_literals(tree)
    if not idxs:
        return False, set()
    tail = tree[idxs[-1] + 1:]

    chars = set()

    def collect(seq):
        nonlocal chars
        for op, av in seq:
            if op == sre_parse.LITERAL:
                chars.add(chr(av))
            elif op == sre_parse.CATEGORY:
                if av == sre_parse.CATEGORY_SPACE:
                    chars |= _WS
                else:
                    return False
            elif op == sre_parse.IN:
                for o2, a2 in av:
                    if o2 == sre_parse.LITERAL:
                        if chr(a2).isalnum():
                            return False  # word-char class: probe reduction unsound
                        chars.add(chr(a2))
                    elif o2 == sre_parse.RANGE:
                        if any(chr(c).isalnum() for c in range(a2[0], a2[1] + 1)):
                            return False
                        chars |= {chr(c) for c in range(a2[0], a2[1] + 1)}
                    elif o2 == sre_parse.CATEGORY and a2 == sre_parse.CATEGORY_SPACE:
                        chars |= _WS
                    else:
                        return False
            elif op == sre_parse.SUBPATTERN:
                if not collect(av[-1]):
                    return False
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                # unbounded repetition of a BOUNDED char set (e.g. \s+) still
                # has a bounded probe alphabet; ANY-class bodies widen it
                if not collect(av[2]):
                    return False
            elif op == sre_parse.BRANCH:
                for br in av[1]:
                    if not collect(br):
                        return False
            else:
                return False
        return True

    ok = collect(tail)
    if ok:
        for op, av in _walk_all(tree):
            if op == sre_parse.LITERAL:
                chars.add(chr(av))
    return ok, chars


def _strip_asserts(seq):
    """Remove zero-width assertions (lookahead/lookbehind) recursively. The
    resulting language is a SUPERSET of the original -> a prefix that cannot
    match the stripped version cannot match the original (sound death test)."""
    out = []
    for op, av in seq:
        if op in (sre_parse.ASSERT, sre_parse.ASSERT_NOT):
            continue
        if op == sre_parse.SUBPATTERN:
            out.append((op, (av[0], av[1], av[2], _strip_asserts(av[-1]))))
        elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
            out.append((op, (av[0], av[1], _strip_asserts(av[2]))))
        elif op == sre_parse.BRANCH:
            out.append((op, (av[0], [_strip_asserts(br) for br in av[1]])))
        else:
            out.append((op, av))
    return out


def _prefix_regex(pattern_str):
    """(compiled prefix through the last spine literal, max prefix span).
    A start whose prefix cannot even PARTIAL-match can never complete ->
    permanent death. The lookaheads MUST be kept: they are what kills
    loop-prefix starts at sentence punctuation in ordinary prose (stripping
    them lets the loops consume everything and nothing ever dies)."""
    try:
        tree = _parse(pattern_str)
    except Exception:
        return None, 0

    def spine_literals(seq):
        idx = []
        for i, (op, av) in enumerate(seq):
            if op == sre_parse.LITERAL:
                idx.append(i)
            elif op == sre_parse.SUBPATTERN:
                if spine_literals(av[-1]):
                    idx.append(i)
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT) and av[0] >= 1:
                if spine_literals(av[2]):
                    idx.append(i)
        return idx

    idxs = spine_literals(tree)
    if not idxs:
        return None, 0
    prefix = tree[:idxs[-1] + 1]
    s = _ops_to_regex(prefix)
    if not s:
        return None, 0

    def _span(seq):
        t = 0
        for op, av in seq:
            if op in (sre_parse.LITERAL, sre_parse.ANY, sre_parse.IN,
                      sre_parse.CATEGORY, sre_parse.NOT_LITERAL):
                t += 1
            elif op == sre_parse.SUBPATTERN:
                t += _span(av[-1])
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                hi = av[1]
                t += (hi if hi != sre_parse.MAXREPEAT else _WINDOW_CAP) * _span(av[2])
            elif op == sre_parse.BRANCH:
                t += max((_span(br) for br in av[1]), default=0)
        return t

    try:
        return _re_partial.compile(s, _FLAGS), min(_span(prefix), _WINDOW_CAP)
    except Exception:
        return None, 0


def _collect_runs(seq):
    """Literal runs len>=2, flushed at every structure boundary (branches,
    groups, repeats) so alternatives never merge into garbage literals."""
    runs = []
    cur = []
    for op, av in seq:
        if op == sre_parse.LITERAL:
            cur.append(chr(av))
        else:
            if len(cur) >= 2:
                runs.append("".join(cur))
            cur = []
            if op == sre_parse.SUBPATTERN:
                runs.extend(_collect_runs(av[-1]))
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                runs.extend(_collect_runs(av[2]))
            elif op == sre_parse.BRANCH:
                for br in av[1]:
                    runs.extend(_collect_runs(br))
    if len(cur) >= 2:
        runs.append("".join(cur))
    return runs


def _tail_literal_runs(pattern_str):
    """Literal runs (len>=2) in the spine region AFTER the last spine literal
    -- the optional/mandatory literals a structural continuation can consume."""
    try:
        tree = _parse(pattern_str)
    except Exception:
        return []

    def spine_literals(seq):
        idx = []
        for i, (op, av) in enumerate(seq):
            if op == sre_parse.LITERAL:
                idx.append(i)
            elif op == sre_parse.SUBPATTERN:
                if spine_literals(av[-1]):
                    idx.append(i)
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT) and av[0] >= 1:
                if spine_literals(av[2]):
                    idx.append(i)
        return idx

    idxs = spine_literals(tree)
    if not idxs:
        return []
    return _collect_runs(tree[idxs[-1] + 1:])


def _next_snippet(ops, i):
    """Regex snippet for the continuation after a literal: zero-width
    assertions and OPTIONAL elements are included along the way (skipping
    them would drop valid completions, e.g. it'?s -> sig "its" misses "it's"),
    up to and including the first mandatory consuming element. Necessary
    condition for any completion supplying that literal -> cheap prefilter."""
    out = []
    while i < len(ops):
        op, av = ops[i]
        optional = (op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT)
                    and av[0] == 0)
        zero_width = op in (sre_parse.ASSERT, sre_parse.ASSERT_NOT, sre_parse.AT)
        s = _ops_to_regex([(op, av)])
        if s is None:
            return "".join(out) + r"[\s\S]"
        out.append(s)
        if not optional and not zero_width:
            return "".join(out)
        i += 1
    return "".join(out)


def _ops_to_regex(seq):
    """Reconstruct a regex string from a restricted parse subtree (literals,
    categories, classes, repeats, groups, branches). None if unsupported."""
    out = []
    for op, av in seq:
        if op == sre_parse.LITERAL:
            out.append(re.escape(chr(av)))
        elif op == sre_parse.CATEGORY:
            if av == sre_parse.CATEGORY_SPACE:
                out.append(r"\s")
            elif av == sre_parse.CATEGORY_WORD:
                out.append(r"\w")
            elif av == sre_parse.CATEGORY_DIGIT:
                out.append(r"\d")
            else:
                return None
        elif op == sre_parse.IN:
            if any(o == sre_parse.NEGATE for o, _ in av):
                return None
            parts = []
            for o2, a2 in av:
                if o2 == sre_parse.LITERAL:
                    parts.append(re.escape(chr(a2)))
                elif o2 == sre_parse.RANGE:
                    parts.append(re.escape(chr(a2[0])) + "-" + re.escape(chr(a2[1])))
                elif o2 == sre_parse.CATEGORY and a2 == sre_parse.CATEGORY_SPACE:
                    parts.append(r"\s")
                else:
                    return None
            out.append("[" + "".join(parts) + "]")
        elif op == sre_parse.ANY:
            out.append(".")
        elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
            lo, hi, body = av
            inner = _ops_to_regex(body)
            if inner is None:
                return None
            lazy = "?" if op == sre_parse.MIN_REPEAT else ""
            if hi == sre_parse.MAXREPEAT:
                rep = "{%d,}" % lo
            elif lo == hi:
                rep = "{%d}" % lo if lo != 1 else ""
            else:
                rep = "{%d,%d}" % (lo, hi)
            out.append("(?:" + inner + ")" + rep + lazy)
        elif op == sre_parse.SUBPATTERN:
            inner = _ops_to_regex(av[-1])
            if inner is None:
                return None
            out.append("(?:" + inner + ")")
        elif op == sre_parse.BRANCH:
            alts = [_ops_to_regex(br) for br in av[1]]
            if any(a is None for a in alts):
                return None
            out.append("(?:" + "|".join(alts) + ")")
        elif op in (sre_parse.ASSERT, sre_parse.ASSERT_NOT):
            direction, inner = av
            s2 = _ops_to_regex(inner)
            if s2 is None:
                return None
            if direction > 0:
                out.append(("(?=" if op == sre_parse.ASSERT else "(?!") + s2 + ")")
            else:
                out.append(("(?<=" if op == sre_parse.ASSERT else "(?<!") + s2 + ")")
        elif op == sre_parse.AT:
            if av == sre_parse.AT_BOUNDARY:
                out.append(r"\b")
            elif av == sre_parse.AT_NON_BOUNDARY:
                out.append(r"\B")
            elif av == sre_parse.AT_BEGINNING:
                out.append("^")
            elif av == sre_parse.AT_END:
                out.append("$")
            else:
                return None
        else:
            return None
    return "".join(out)


def _tail_regex(pattern_str):
    """Compiled small regex for the spine tail after the last spine literal
    (the structural continuation). None when unsupported / no tail."""
    try:
        tree = _parse(pattern_str)
    except Exception:
        return None

    def spine_literals(seq):
        idx = []
        for i, (op, av) in enumerate(seq):
            if op == sre_parse.LITERAL:
                idx.append(i)
            elif op == sre_parse.SUBPATTERN:
                if spine_literals(av[-1]):
                    idx.append(i)
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT) and av[0] >= 1:
                if spine_literals(av[2]):
                    idx.append(i)
        return idx

    idxs = spine_literals(tree)
    if not idxs:
        return None
    s = _ops_to_regex(tree[idxs[-1] + 1:])
    if not s:
        return None
    try:
        return _re_partial.compile(s, _FLAGS)
    except Exception:
        return None


def _literal_sigs(pattern_str, literals):
    """{literal: compiled sig} where sig = literal + first mandatory following
    element. A token completing a match by supplying this literal must contain
    the sig (the match consumes the literal then its mandatory continuation,
    all inside the token). Necessary condition -> cheap prefilter."""
    sigs = {}
    try:
        tree = _parse(pattern_str)
    except Exception:
        tree = []
    spine = {}
    run = []
    for i, (op, av) in enumerate(tree):
        if op == sre_parse.LITERAL:
            run.append(chr(av))
        else:
            if len(run) >= 2:
                spine.setdefault("".join(run), []).append(i)
            run = []
    if len(run) >= 2:
        spine.setdefault("".join(run), []).append(len(tree))
    for l in literals:
        # OR over every spine occurrence: the match may use any of them, each
        # with its own mandatory continuation
        alts = []
        for i in spine.get(l, []):
            alts.append(re.escape(l) + _next_snippet(tree, i))
        if not alts:
            alts = [re.escape(l)]
        # plain re (not the regex module): sig searches run per candidate and
        # re's C engine is ~10x cheaper on these short literal+class patterns
        try:
            sigs[l] = re.compile("|".join(alts), re.IGNORECASE)
        except Exception:
            sigs[l] = re.compile(re.escape(l), re.IGNORECASE)
    return sigs


class _Engine:
    """Shared, tokenizer-scoped compiled state: patterns, token text table and
    the lazy literal / first-character indexes. Built once per (tokenizer,
    pattern tuple) and reused by every job."""

    def __init__(self, tokenizer, patterns):
        if _re_partial is None:
            raise RuntimeError(
                "ban_regex requires the 'regex' Python module (partial matching); "
                "pip install regex")
        global _FLAGS
        if _FLAGS is None:
            _FLAGS = _re_partial.IGNORECASE | _re_partial.MULTILINE | _re_partial.DOTALL
        self.tokenizer = tokenizer
        self.patterns = []
        self.raw_patterns = []
        self.required = []
        self.ordered = []
        self.tail_ok = []
        self.tail_chars = []
        self.spans = []
        self.minlen = []
        self.req_dist = []
        self.all_literals = []
        self.literal_chars = []
        self.literal_any_idx = []
        self.sig_map = []
        self.tail_runs = []
        self.tail_re = []        # small structural-tail automaton (or None)
        self.prefix_re = []      # original-prefix partial death probe
        self.prefix_span = []
        self.split_prefixes = []  # proper prefixes of all literals (tail-split)
        self.all_missing_idx = []  # tokens containing EVERY required literal
        # tokens whose text can contain a FULL match starting at some internal
        # offset. Boundary context (\b, ^, lookbehind) depends on the tail, so
        # these are candidates tested in context at mask time, NOT unconditional
        # bans (a token matching in isolation may not match after a word char).
        self.internal_candidates = []
        self.window = 64
        self._lock = threading.Lock()
        self._containing = {}
        self._first_char = None
        self._fc_tensors = {}
        self._missing_cand_cache = {}
        self._detour_cache = {}
        self._exact_test_warned = False

        texts, folded = self._build_text_table(tokenizer)
        self.texts = texts
        self.folded = folded
        self.vocab = len(texts)

        spans = []
        for p in patterns:
            try:
                comp = _re_partial.compile(p, _FLAGS)
            except Exception as e:
                raise ValueError(f"invalid ban_regex pattern {p!r}: {e}")
            if comp.match("", partial=False) is not None:
                raise ValueError(f"ban_regex pattern matches the empty string: {p!r}")
            try:
                req, ordered, span, minlen, req_dist = _merge_literals(p)
            except Exception:
                req, ordered, span, minlen, req_dist = [], False, _WINDOW_CAP, 1, []
            try:
                tok_only, tchars = _tail_literal_only(p)
            except Exception:
                tok_only, tchars = False, set()
            self.patterns.append(comp)
            self.raw_patterns.append(p)
            self.required.append(req)
            self.ordered.append(ordered)
            self.tail_ok.append(tok_only)
            self.tail_chars.append(tchars | _WS | set(",;:.\u2014\u2013-!?'\""))
            self.spans.append(span)
            self.minlen.append(max(1, minlen))
            self.req_dist.append(req_dist)
            spans.append(span)
            try:
                runs = _collect_runs(_parse(p))
            except Exception:
                runs = []
            self.all_literals.append(runs)
            self.literal_chars.append(set("".join(runs)))
            self.sig_map.append(_literal_sigs(p, runs))
            try:
                self.tail_runs.append(_tail_literal_runs(p))
            except Exception:
                self.tail_runs.append([])
            self.tail_re.append(_tail_regex(p) if tok_only else None)
            try:
                pr, ps = _prefix_regex(p)
            except Exception:
                pr, ps = None, 0
            self.prefix_re.append(pr)
            self.prefix_span.append(ps)
            self.split_prefixes.append(tuple(
                l[:k].lower() for l in runs for k in range(1, len(l))))
        self.window = min(_WINDOW_CAP, max(spans, default=64)) + 32

        # internal-match candidates (see class comment). Offset 0 is
        # boundary-context-dependent: probe synthetic lead chars as a superset.
        # Lookbehind patterns skip the offset prefilter (mask-time tests decide).
        for pi, comp in enumerate(self.patterns):
            req = [l.lower() for l in self.required[pi]]
            ml = self.minlen[pi]
            has_lookbehind = False
            try:
                for op, av in _walk_all(_parse(self.raw_patterns[pi])):
                    if op == sre_parse.ASSERT and av[0] < 0:
                        has_lookbehind = True
                        break
            except Exception:
                has_lookbehind = True
            hits = []
            for i, f in enumerate(folded):
                if len(f) < ml:
                    continue
                if req and not all(l in f for l in req):
                    continue
                if has_lookbehind:
                    hits.append(i)
                    continue
                u = texts[i]
                hit = False
                for k in range(len(u)):
                    if k == 0:
                        for lead in ("", "x", " ", "\n"):
                            m = comp.match(lead + u, pos=len(lead))
                            if m is not None and m.end() == len(lead) + len(u):
                                hit = True
                                break
                    else:
                        m = comp.match(u, pos=k)
                        if m is not None and m.end() == len(u):
                            hit = True
                    if hit:
                        break
                if hit:
                    hits.append(i)
            self.internal_candidates.append(tuple(hits))

        # prebuild the indexes the armed path needs (one-time)
        for req in self.required:
            for l in req:
                self.containing(l)
        for runs in self.all_literals:
            idx = set()
            for l in runs:
                idx.update(self.containing(l))
            self.literal_any_idx.append(frozenset(idx))
        for req in self.required:
            idx = None
            for l in req:
                c = set(self.containing(l))
                idx = c if idx is None else (idx & c)
            self.all_missing_idx.append(frozenset(idx or ()))
        self.first_char_index()

    @staticmethod
    def _build_text_table(tokenizer):
        pieces = tokenizer.get_id_to_piece_list(include_special_tokens=True)
        sp = any("\u2581" in p for p in pieces[:4096])
        texts, folded = [], []
        if sp:
            # sentencepiece fast path: ▁ -> space, byte pieces -> char,
            # <special> -> "" (verified against decode on the Gemma vocab:
            # only special tokens differ).
            for p in pieces:
                m = _BYTE_PIECE.match(p)
                if m:
                    t = chr(int(m.group(1), 16))
                elif p.startswith("<") and p.endswith(">") and len(p) > 2:
                    t = ""
                else:
                    t = p.replace("\u2581", " ")
                t = t.translate(_APOSTROPHES)
                texts.append(t)
                folded.append(t.lower())
        else:
            for i in range(len(pieces)):
                t = tokenizer.decode(torch.tensor([i])).translate(_APOSTROPHES)
                texts.append(t)
                folded.append(t.lower())
        return texts, folded

    def containing(self, lit):
        key = lit.lower()
        with self._lock:
            idx = self._containing.get(key)
            if idx is None:
                idx = tuple(i for i, f in enumerate(self.folded) if key in f)
                self._containing[key] = idx
            return idx

    def first_char_index(self):
        with self._lock:
            if self._first_char is None:
                d = {}
                for i, f in enumerate(self.folded):
                    if f:
                        d.setdefault(f[0], []).append(i)
                self._first_char = {c: tuple(v) for c, v in d.items()}
            return self._first_char

    def fc_tensor(self, c, vocab):
        """Torch index tensor of tokens starting with char c (cached)."""
        fc = self.first_char_index()    # locks internally -- never nest locks
        with self._lock:
            key = (c, vocab)
            t = self._fc_tensors.get(key)
            if t is None:
                ids = [i for i in fc.get(c, ()) if i < vocab]
                t = torch.tensor(ids, dtype=torch.long)
                self._fc_tensors[key] = t
            return t


_ENGINES = {}
_ENGINES_LOCK = threading.Lock()


def get_engine(tokenizer, patterns):
    key = (id(tokenizer), tuple(patterns))
    with _ENGINES_LOCK:
        eng = _ENGINES.get(key)
        if eng is None:
            eng = _Engine(tokenizer, patterns)
            _ENGINES[key] = eng
        return eng


class RegexBanFilter(ExLlamaV2Filter):
    """Per-job incremental regex-ban state. Feed every emitted token; the mask
    for the next position bans exactly the tokens that would complete a banned
    pattern against the generated tail. `is_ban_filter` marks it for the MTP
    drivers' stateful-precompute fast path (the mask at verify position k
    depends only on the tail + the first k drafts, so it is precomputable)."""

    is_ban_filter = True

    def __init__(self, model, tokenizer, patterns):
        super().__init__(model, tokenizer)
        if isinstance(patterns, str):
            patterns = [patterns]
        patterns = [p for p in patterns if isinstance(p, str) and p]
        self.engine = get_engine(tokenizer, patterns) if patterns else None
        self.buf = ""
        self.fold = ""
        self.base = 0          # absolute stream offset of buf[0]
        n = len(patterns) if self.engine else 0
        self.starts = [[] for _ in range(n)]
        self._probed = [set() for _ in range(n)]
        self._dead = [set() for _ in range(n)]
        self._start_cache = [{} for _ in range(n)]
        self._ban_cache = None
        self._version = 0
        self._violations = 0

    # -- state lifecycle ----------------------------------------------------

    def begin(self, prefix_str):
        # bans apply to GENERATED text only (the reference validates the
        # generated portion); the prompt prefix is not tracked
        self.reset()

    def reset(self):
        self.buf = ""
        self.fold = ""
        self.base = 0
        self.starts = [[] for _ in self.starts]
        self._probed = [set() for _ in self._probed]
        self._dead = [set() for _ in self._dead]
        self._start_cache = [{} for _ in self._start_cache]
        self._version += 1
        self._ban_cache = None

    def clone(self, c=None):
        if c is None:
            c = RegexBanFilter.__new__(RegexBanFilter)
        c.model = self.model
        c.tokenizer = self.tokenizer
        c.engine = self.engine
        c.sequence_str = self.sequence_str
        c.background_result = None
        c.buf = self.buf
        c.fold = self.fold
        c.base = self.base
        c.starts = [list(s) for s in self.starts]
        c._probed = [set(s) for s in self._probed]
        c._dead = [set(s) for s in self._dead]
        c._start_cache = [dict(d) for d in self._start_cache]
        c._ban_cache = self._ban_cache
        c._version = self._version
        c._violations = self._violations
        return c

    def state_clone(self):
        return self.clone()

    # -- incremental match tracking ------------------------------------------

    def _gate_ok(self, pi, pos):
        """Cheap necessary condition for a match starting at relative pos:
        every required literal inside the (known part of the) match window."""
        eng = self.engine
        req = eng.required[pi]
        if not req:
            return True
        win = self.fold[pos:pos + eng.spans[pi]]
        if eng.ordered[pi]:
            p2 = 0
            for l in req:
                j = win.find(l.lower(), p2)
                if j < 0:
                    return False
                p2 = j + len(l)
            return True
        return all(l.lower() in win for l in req)

    def feed(self, token):
        if self.engine is None:
            return
        t = self.engine.texts[int(token)] if 0 <= int(token) < self.engine.vocab else ""
        if not t:
            return
        old_len = len(self.buf)
        self.buf += t
        self.fold += t.lower()
        new_len = len(self.buf)
        eng = self.engine
        for pi, comp in enumerate(eng.patterns):
            req = eng.required[pi]
            span = eng.spans[pi]
            # 1. prune starts with CHEAP sound death conditions only -- no
            #    per-feed regex rechecks (a long-lived loop-prefix start would
            #    cost ~300us per recheck). Dead-but-kept starts are harmless:
            #    the mask-time exact tests reject their candidates.
            kept = []
            dead = self._dead[pi]
            l0 = req[0].lower() if req else None
            d1 = eng.req_dist[pi][0] if req else 0
            for s in self.starts[pi]:
                if s in dead:
                    continue
                pos = s - self.base
                if pos < 0 or pos >= new_len:
                    continue
                if pos + span <= new_len and not self._gate_ok(pi, pos):
                    continue        # match window complete, literals impossible
                if l0 is not None and pos + d1 <= new_len \
                        and l0 not in self.fold[pos:pos + d1]:
                    continue        # first required literal can no longer fit
                kept.append(s)
            # 2. births: every position in the appended text, probed immediately.
            #    The probe scans only the new text (<= token length) -> cheap.
            #    Deferring gate-failing births is UNSOUND: the completing token
            #    itself can supply the missing literals.
            for pos in range(old_len, new_len):
                m = comp.match(self.buf, pos=pos, partial=True)
                if m is not None and m.partial and m.end() == new_len:
                    kept.append(self.base + pos)
                elif m is not None and not m.partial:
                    self._violations += 1
            # 3. one-time widened-prefix death probe once the prefix window is
            #    fully known. Permanent (viability is monotone): keeps only
            #    starts whose prefix can actually match, so ordinary prose does
            #    not accumulate hundreds of live loop-prefix starts.
            pr = eng.prefix_re[pi]
            ps = eng.prefix_span[pi]
            if pr is not None and ps > 0:
                probed = self._probed[pi]
                alive = []
                for s in kept:
                    if s in probed or new_len - (s - self.base) < ps:
                        alive.append(s)
                        continue
                    probed.add(s)
                    if pr.match(self.buf, pos=s - self.base) is not None:
                        alive.append(s)
                kept = alive
            if len(kept) > _MAX_STARTS:
                kept = kept[-_MAX_STARTS:]
            self.starts[pi] = kept
        # trim the window (keep one lead char for \b / lookbehind context)
        if new_len > 2 * eng.window:
            cut = new_len - eng.window - 1
            self.buf = self.buf[cut:]
            self.fold = self.fold[cut:]
            self.base += cut
            self.starts = [[s for s in st if s > self.base] for st in self.starts]
            self._probed = [{s for s in st if s > self.base} for st in self._probed]
            self._dead = [{s for s in st if s > self.base} for st in self._dead]
            self._start_cache = [{s: v for s, v in d.items() if s > self.base}
                                 for d in self._start_cache]
        self._version += 1
        self._ban_cache = None

    # -- mask computation ----------------------------------------------------

    def _missing_literals(self, pi, qfold):
        eng = self.engine
        req = eng.required[pi]
        if not req:
            return []
        if eng.ordered[pi]:
            pos = 0
            missing = []
            for l in req:
                ll = l.lower()
                j = qfold.find(ll, pos)
                if j < 0:
                    missing.append(l)
                else:
                    pos = j + len(ll)
            return missing
        return [l for l in req if l.lower() not in qfold]

    def _split_candidates(self, pi, qfold, lits):
        """Tokens supplying the suffix of a literal split across the tail
        boundary (tail ends with a proper prefix of the literal)."""
        eng = self.engine
        split = set()
        fc = eng.first_char_index()
        for l in lits:
            ll = l.lower()
            sig = eng.sig_map[pi].get(l)
            for k in range(1, len(ll)):
                if qfold.endswith(ll[:k]):
                    suffix = ll[k:]
                    # A boundary-split completion continues the literal IMMEDIATELY,
                    # so the candidate text must START with the suffix -- q already
                    # supplies the prefix. containing(suffix) alone is a vast
                    # superset (suffix "t" from the antislop "it" split matches every
                    # token with a "t" ANYWHERE, ~69k), which exploded the per-token
                    # full-pattern tests. Restrict to suffix-initial tokens, then to
                    # those whose reconstructed literal (prefix+candidate) still
                    # satisfies the literal's mandatory-continuation signature --
                    # both sound (a split completion must form the literal + its
                    # required continuation); other completion paths ride `cand`.
                    cands = [i for i in fc.get(suffix[0], ())
                             if eng.folded[i].startswith(suffix)]
                    if sig is not None:
                        pre = ll[:k]
                        cands = [i for i in cands
                                 if sig.search(pre + eng.folded[i]) is not None]
                    split.update(cands)
        return split

    def _detour_candidates(self, pi):
        """All-present case: tokens that could complete via a detour (engine
        state still before the last required literal, e.g. pending in an
        ANY-loop). Such a completion must supply the LAST required literal +
        its mandatory continuation, or continue structurally through a tail
        literal (e.g. "also "). Pattern-level (start-independent) -> cached
        per ban_indices call."""
        eng = self.engine
        cached = eng._detour_cache.get(pi)
        if cached is not None:
            return cached
        req = eng.required[pi]
        cand = set(eng.literal_any_idx[pi])
        if req and eng.tail_ok[pi]:
            keys = (req[-1:] if eng.ordered[pi] else req) + eng.tail_runs[pi]
            sigs = [eng.sig_map[pi][l] for l in keys if l in eng.sig_map[pi]]
            if sigs:
                cand = {i for i in cand
                        if any(sg.search(eng.folded[i]) for sg in sigs)}
        eng._detour_cache[pi] = frozenset(cand)
        return eng._detour_cache[pi]

    def _candidates_for_start(self, pi, s, cache):
        """(banned_classes, exact_full, exact_tail, r): supersets of the tokens
        completing pattern pi's partial match at absolute offset s. exact_full
        is tested against the full pattern on q+u; exact_tail against the small
        structural tail automaton on r+u (r = q after the last required literal).
        """
        eng = self.engine
        comp = eng.patterns[pi]
        q = self.buf[s - self.base:]
        qfold = self.fold[s - self.base:]
        missing = self._missing_literals(pi, qfold)
        if missing:
            key = (pi, tuple(missing))
            cand = cache.get(key)
            if cand is None:
                cand = eng._missing_cand_cache.get(key)
                if cand is not None:
                    cache[key] = cand
            if cand is None:
                if len(missing) == len(eng.required[pi]):
                    cand = set(eng.all_missing_idx[pi])
                else:
                    cand = None
                    for l in sorted(missing, key=lambda x: len(eng.containing(x))):
                        c = set(eng.containing(l))
                        cand = c if cand is None else (cand & c)
                        if not cand:
                            break
                    cand = cand or set()
                # signature prefilter: the token supplies EVERY missing
                # literal, each followed by its mandatory continuation
                sigs = [eng.sig_map[pi][l] for l in missing if l in eng.sig_map[pi]]
                if sigs:
                    cand = {i for i in cand
                            if all(sg.search(eng.folded[i]) for sg in sigs)}
                cache[key] = cand
                eng._missing_cand_cache[key] = frozenset(cand)
            split = self._split_candidates(pi, qfold, missing)
            return set(), cand | split, set(), None
        # every required literal present
        split = self._split_candidates(pi, qfold, eng.all_literals[pi])
        req = eng.required[pi]
        T = eng.tail_re[pi]
        r = None
        if T is not None and req and eng.ordered[pi]:
            # structural continuation: probe the SMALL tail automaton on the
            # suffix after the last required literal (the full-pattern probe
            # backtracks through the lazy loop for ~10ms per char -- never run
            # it per probe char). Detour completions: pattern-level candidates.
            l_last = req[-1].lower()
            idx = qfold.rfind(l_last)
            if idx >= 0:
                r = q[idx + len(l_last):]
            else:
                T = None
        if T is not None and r is not None:
            exact_full = cache.get(("detour", pi))
            if exact_full is None:
                exact_full = self._detour_candidates(pi)
                cache[("detour", pi)] = exact_full
            # A structural continuation exists ONLY if the tail automaton is
            # partial-pending at r's end. Otherwise the whole per-char probe
            # loop is dead work (hundreds of prose starts pay it otherwise).
            mt = T.match(r, partial=True)
            if mt is None or not mt.partial:
                return set(), exact_full | split, set(), r
            fc = eng.first_char_index()
            banned_chars = set()
            exact_tail = set()
            probe = sorted(eng.tail_chars[pi] | set(r.lower()))
            for c in probe:
                if c not in fc:
                    continue
                m = T.match(r + c, partial=True)
                if m is None:
                    continue
                if not m.partial and m.end() == len(r) + 1:
                    # whole first-char class banned -- kept as a CHAR, applied
                    # vectorized at mask time (materializing 100k+ ids per
                    # mask call costs milliseconds)
                    banned_chars.add(c)
                else:
                    exact_tail.update(fc[c])
            if banned_chars or exact_tail:
                # Reachability guard (only when structural bans exist): the
                # PREFIX through the LAST literal occurrence must fully match
                # (prefix regex pr -- NOT the full pattern, which needs the
                # tail after the literal and would never match here), else the
                # structural path is invalid -> drop it (detour still applies).
                pre = q[:idx + len(l_last)]
                pr = eng.prefix_re[pi]
                if pr is not None:
                    mpre = pr.match(pre)
                    if mpre is None or mpre.end() != len(pre):
                        return set(), exact_full | split, set(), r
            return banned_chars, exact_full | split, exact_tail, r
        # fallback (unordered / no tail automaton): full-pattern char probe.
        # Correct but slow on lazy-loop patterns; exotic shapes only.
        fc = eng.first_char_index()
        if eng.tail_ok[pi]:
            probe = sorted(eng.tail_chars[pi] | set(qfold[-64:]))
        else:
            probe = sorted(fc.keys())
        banned_chars = set()
        exact = set()
        for c in probe:
            if c not in fc:
                continue
            m = comp.match(q + c, partial=True)
            if m is None:
                continue
            if not m.partial and m.end() == len(q) + 1:
                banned_chars.add(c)
            elif c.isalnum() and eng.tail_ok[pi]:
                exact.update(set(fc[c]) & eng.literal_any_idx[pi])
            else:
                exact.update(fc[c])
        for l in req:
            exact.update(eng.containing(l))
        if req and eng.tail_ok[pi]:
            keys = (req[-1:] if eng.ordered[pi] else req) + eng.tail_runs[pi]
            sigs = [eng.sig_map[pi][l] for l in keys if l in eng.sig_map[pi]]
            if sigs:
                exact = {i for i in exact
                         if any(sg.search(eng.folded[i]) for sg in sigs)}
        return banned_chars, exact | split, set(), None

    def ban_spec(self):
        """(ids, chars) banned at the CURRENT tail state: explicit token ids
        plus whole first-character classes (applied vectorized, never
        materialized into id sets on the serving path)."""
        if self.engine is None:
            return (), ()
        if self._ban_cache is not None and self._ban_cache[0] == self._version:
            return self._ban_cache[1]
        eng = self.engine
        banned = set()
        chars = set()
        blen = len(self.buf)
        for pi in range(len(eng.patterns)):
            comp = eng.patterns[pi]
            # matches starting INSIDE the appended token text: decide in
            # context, anchored at the tail end (boundary chars come from buf)
            for i in eng.internal_candidates[pi]:
                m = comp.search(self.buf + eng.texts[i], pos=blen)
                if m is not None and m.end() > blen:
                    banned.add(i)
            cache = {}
            pr = eng.prefix_re[pi]
            dead = self._dead[pi]
            scache = self._start_cache[pi]
            sprefixes = eng.split_prefixes[pi]
            for s in self.starts[pi]:
                if s in dead:
                    continue
                q = self.buf[s - self.base:]
                qlen = len(q)
                # Sound skip for cold starts: missing-case candidates depend
                # on q ONLY through the missing-literal set and tail-split
                # prefixes. Same missing set + previously empty + no literal
                # prefix at the tail -> nothing can have changed.
                qfold = self.fold[s - self.base:]
                missing = self._missing_literals(pi, qfold)
                mkey = tuple(missing)
                sc = scache.get(s)
                if (missing and sc is not None and sc[0] == mkey and not sc[1]
                        and not any(qfold.endswith(p) for p in sprefixes)):
                    continue
                banned_c, exact_full, exact_tail, r = \
                    self._candidates_for_start(pi, s, cache)
                scache[s] = (mkey, bool(exact_full or exact_tail or banned_c))
                # Prefix PARTIAL probe (original pattern prefix, lookaheads
                # kept): no partial match now -> never (viability monotone) ->
                # permanent death. Run only when there is candidate work to
                # prune -- the cheap missing-literal candidate pass above
                # already skips the hundreds of harmless prose starts.
                if exact_full and pr is not None:
                    if pr.match(q, partial=True) is None:
                        dead.add(s)
                        continue
                chars.update(banned_c)
                # Full-pattern recheck for large candidate sets: also a
                # permanent death when the start is no longer partial.
                if len(exact_full) > 32:
                    m = comp.match(q, partial=True)
                    if m is None or not m.partial:
                        dead.add(s)
                        continue
                if len(exact_full) > _MAX_EXACT_TESTS and not eng._exact_test_warned:
                    eng._exact_test_warned = True
                    print(f"[regex-ban] WARNING: {len(exact_full)} exact completion "
                          f"tests for pattern {eng.raw_patterns[pi]!r} (exotic "
                          f"pattern; consider bounded literals)", flush=True)
                for i in exact_full:
                    m = comp.match(q + eng.texts[i])
                    if m is not None and m.end() > qlen:
                        banned.add(i)
                if exact_tail:
                    T = eng.tail_re[pi]
                    rlen = len(r)
                    for i in exact_tail:
                        m = T.match(r + eng.texts[i])
                        if m is not None and m.end() > rlen:
                            banned.add(i)
        out = (tuple(sorted(banned)), tuple(sorted(chars)))
        self._ban_cache = (self._version, out)
        return out

    def ban_indices(self):
        """Materialized banned ids (tests / enumeration fallback). The serving
        path uses apply_ban / allow_mask, which keep char classes vectorized."""
        ids, chars = self.ban_spec()
        if not chars:
            return ids
        eng = self.engine
        s = set(ids)
        fc = eng.first_char_index()
        for c in chars:
            s.update(fc.get(c, ()))
        return tuple(sorted(s))

    # -- ExLlamaV2Filter interface -------------------------------------------

    def can_mask_logits(self):
        return True

    def use_background_worker(self):
        return False

    def prepare_logit_mask(self):
        self.ban_spec()
        return True

    def apply_ban(self, lg):
        """Set banned logits to -1e30 in-place (vocab-sized 1-D tensor)."""
        ids, chars = self.ban_spec()
        V = lg.shape[-1]
        if ids:
            lg[[i for i in ids if i < V]] = -1e30
        for c in chars:
            t = self.engine.fc_tensor(c, V)
            if t.numel():
                lg[t] = -1e30
        return lg

    def mask_logits(self, logits):
        return self.apply_ban(logits)

    def allow_mask(self, vocab):
        """Bool allow-mask for the MTP drivers (None = nothing banned)."""
        ids, chars = self.ban_spec()
        if not ids and not chars:
            return None
        allow = torch.ones(vocab, dtype=torch.bool)
        if ids:
            allow[[i for i in ids if i < vocab]] = False
        for c in chars:
            t = self.engine.fc_tensor(c, vocab)
            if t.numel():
                allow[t] = False
        return allow

    def next(self):
        # enumeration fallback (unused when the can_mask_logits path is taken)
        ban = set(self.ban_indices())
        vocab = self.tokenizer.get_vocab_size()
        return [i for i in range(vocab) if i not in ban], None
