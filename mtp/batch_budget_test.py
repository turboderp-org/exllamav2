"""CPU-only tests for the batch-path reasoning budget (2026-12-09).

Covers: hooks.observe/apply parity, MTPMPBatchDriver._budget_truncate,
MTPMPBatchDriver._force_round (solo-forward forcing window, filter feeds,
position bookkeeping, resume-after-spent). No GPU / model needed.

Run: venv/bin/python exllamav2-Fork/mtp/batch_budget_test.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from types import SimpleNamespace

from exllamav2.generator.hooks import ExLlamaV2ReasoningBudget
from exllamav2.mtp_mp import MTPMPBatchDriver

PASS = 0
FAIL = 0


def check(name, cond):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}")


PIECES = {0: "<|channel>", 1: "<channel|>", 2: "a", 3: "b", 4: "c",
          5: ".", 6: "F", 7: "d0", 8: "d1", 9: "x"}


class FakeTok:
    bos_token_id = None
    eos_token_id = 5

    def decode(self, t, decode_special_tokens=False):
        return "".join(PIECES.get(int(i), "?") for i in t.view(-1).tolist())

    def encode(self, text, encode_special_tokens=False):
        ids = []
        rest = text
        while rest:
            for i, p in PIECES.items():
                if rest.startswith(p):
                    ids.append(i)
                    rest = rest[len(p):]
                    break
            else:
                ids.append(2 + (ord(rest[0]) % 3))
                rest = rest[1:]
        return torch.tensor(ids, dtype=torch.long)


def settings(budget=3, message=""):
    return SimpleNamespace(
        reasoning_budget_tokens=budget,
        reasoning_budget_message=message,
        reasoning_start_tag="<|channel>",
        reasoning_end_tag="<channel|>",
        reasoning_budget_start_open=False,
    )


def test_observe_arms_without_consuming():
    print("observe: arms forcing at the cap WITHOUT consuming forced ids")
    b = ExLlamaV2ReasoningBudget(FakeTok(), settings())
    b.observe(torch.tensor([[0]]))           # opener
    check("in_reasoning", b.in_reasoning)
    for t in (2, 3, 4):                      # 3 thought tokens == budget
        b.observe(torch.tensor([[t]]))
    check("forcing armed", b.forcing)
    check("force_pos untouched", b.force_pos == 0)
    check("force_ids = closer", b.force_ids == [1])


def test_apply_parity_scalar():
    print("apply: scalar semantics unchanged (override returned immediately)")
    b = ExLlamaV2ReasoningBudget(FakeTok(), settings())
    out = [int(b.apply(torch.tensor([[t]])).view(-1)[0]) for t in (0, 2, 3, 4)]
    check("cap token overridden to closer", out == [0, 2, 3, 1])
    check("spent after queue", b.spent)


def test_observe_then_force_round():
    print("_force_round: commits forced tokens one per round, KV position exact")
    tok = FakeTok()
    b = ExLlamaV2ReasoningBudget(tok, settings(message=""))
    b.observe(torch.tensor([[0]]))
    for t in (2, 3, 4):
        b.observe(torch.tensor([[t]]))

    fed = []

    class F:
        def feed(self, t):
            fed.append(int(t))
        def reset(self):
            fed.clear()

    class PG:
        cache = SimpleNamespace(seq_lens=[10])
        def forward_state_row(self, r, ids, last_id_only=True):
            self.cache.seq_lens[r] += int(ids.shape[-1])
            lg = torch.full((1, 1, 10), -10.0)
            lg[0, 0, 6] = 10.0           # argmax -> id 6
            return lg, torch.zeros(1, 1, 4)

    drv = MTPMPBatchDriver.__new__(MTPMPBatchDriver)
    drv.pg = PG()
    # _force_round branches on the drafter kind (DFlash aux re-feed vs plain);
    # the bare driver needs a stub for that attribute (non-DFlash path).
    drv.drafter = SimpleNamespace(is_dflash=False)
    drv.rows = {0: {"budget": b, "forcing": True, "pending": [],
                    "tokens": [0, 2, 3, 4], "n_prompt": 1}}
    drv._first_bonus = lambda lg, s, t, q, ban, filters=None, top_k=0, rng=None: (int(lg.argmax()), None)
    drv._force_round([0], {0: None}, tok, {0: None}, {0: [F()]})
    row = drv.rows[0]
    # Resume bonus is queued for emission alongside the closer (pending_bonus
    # invariant: every seed bonus is already in pending -- else its KV commits
    # next round while the token never reaches the stream).
    check("forced closer + resume bonus emitted", row["pending"] == [1, 6])
    check("position advanced", row["expected_pos"] == 11
          and drv.pg.cache.seq_lens[0] == 11)
    check("forcing cleared (queue empty)", row["forcing"] is False)
    check("bonus sampled from forced logits", row["pending_bonus"] == 6)
    check("filters saw closer + bonus", fed == [1, 6])


def test_force_multi_token_queue():
    print("_force_round: multi-token closer+message queue spans rounds")
    tok = FakeTok()
    b = ExLlamaV2ReasoningBudget(tok, settings(message="F"))
    b.observe(torch.tensor([[0]]))
    for t in (2, 3, 4):
        b.observe(torch.tensor([[t]]))
    check("queue = closer + F", b.force_ids == [1, 6])

    class PG:
        cache = SimpleNamespace(seq_lens=[5])
        def forward_state_row(self, r, ids, last_id_only=True):
            self.cache.seq_lens[r] += int(ids.shape[-1])
            lg = torch.full((1, 1, 10), -10.0)
            lg[0, 0, 9] = 10.0
            return lg, torch.zeros(1, 1, 4)

    drv = MTPMPBatchDriver.__new__(MTPMPBatchDriver)
    drv.pg = PG()
    drv.drafter = SimpleNamespace(is_dflash=False)  # see test_observe_then_force_round
    drv.rows = {0: {"budget": b, "forcing": True, "pending": [],
                    "tokens": [0, 2, 3, 4], "n_prompt": 1}}
    drv._first_bonus = lambda lg, s, t, q, ban, filters=None, top_k=0, rng=None: (int(lg.argmax()), None)
    drv._force_round([0], {0: None}, tok, {0: None}, None)
    row = drv.rows[0]
    check("round 1 commits closer", row["pending"] == [1])
    check("still forcing", row["forcing"] is True and row["pending_bonus"] is None)
    drv._force_round([0], {0: None}, tok, {0: None}, None)
    check("round 2 commits message + resume bonus", row["pending"] == [6, 9])
    check("resume after spent", row["forcing"] is False and row["pending_bonus"] == 9)
    check("position 7", row["expected_pos"] == 7)


def test_budget_truncate():
    print("_budget_truncate: keeps prefix drafts, drops bonus, resets filters")
    hist_fed = []

    class F:
        def feed(self, t):
            hist_fed.append(int(t))
        def reset(self):
            hist_fed.clear()

    drv = MTPMPBatchDriver.__new__(MTPMPBatchDriver)
    row = {"tokens": [100, 101, 2, 3], "n_prompt": 2}   # prompt 2 + emitted 2,3
    vstates = torch.arange(2 * 4 * 4, dtype=torch.float).reshape(2, 4, 4)
    d = [7, 8]
    keep, bonus, st = drv._budget_truncate(row, 1, d, 2, 1, vstates, [F()])
    check("keep 1 draft", keep == 1)
    check("bonus dropped", bonus is None)
    check("state = verify row keep", torch.equal(st, vstates[1:2, 1:2]))
    check("filters re-fed surviving history", hist_fed == [2, 3, 7])
    # cut at the bonus (== m_acc + 1): keep all drafts
    hist_fed.clear()
    keep, bonus, st = drv._budget_truncate(row, 1, d, 2, 3, vstates, [F()])
    check("cut at bonus keeps all drafts", keep == 2 and bonus is None)
    check("history incl all drafts", hist_fed == [2, 3, 7, 8])


def test_natural_close_spends():
    print("observe: model closing the channel itself spends the budget")
    b = ExLlamaV2ReasoningBudget(FakeTok(), settings())
    b.observe(torch.tensor([[0]]))
    b.observe(torch.tensor([[2]]))
    b.observe(torch.tensor([[1]]))           # closer
    check("spent", b.spent and not b.forcing)
    b.observe(torch.tensor([[2]]))
    check("no forcing after spent", not b.forcing)


if __name__ == "__main__":
    for fn in (test_observe_arms_without_consuming, test_apply_parity_scalar,
               test_observe_then_force_round, test_force_multi_token_queue,
               test_budget_truncate, test_natural_close_spends):
        fn()
    print(f"\n{PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)
