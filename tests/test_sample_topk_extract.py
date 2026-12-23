"""CPU regression test for the sample_basic fake-index duplicate bug.

When return_top_tokens > num_candidates (e.g. _dense_probs' exotic path,
return_top_tokens=vocab with top_k=0 / top_p<1), sample_basic filled the
remaining top-k slots with fake prob-0 ids. The scan-and-restart loop reset
k=0 and then ++k skipped index 0 on the rescan, so a used id at position 0
(the top token) was missed whenever fake_idx incremented past a used id at a
later position -- emitting a duplicate fake entry that overwrote the top
token's prob with 0.0 in Python's scatter_ (mass loss, wrong argmax).

Requires the built exllamav2_ext extension; run CPU-only:
    CUDA_VISIBLE_DEVICES= venv/bin/python -m pytest tests/test_sample_topk_extract.py
"""
import torch
import pytest

from exllamav2.generator.sampler import ExLlamaV2Sampler


class _FakeTok:
    def __init__(self, vocab):
        self.vocab = vocab
        self.eos_token_id = 1

    def get_vocab_size(self):
        return self.vocab

    def get_id_to_piece_list(self, include_special_tokens=True):
        return ["t%d" % i for i in range(self.vocab)]

    @property
    def actual_vocab_size(self):
        return self.vocab

    @property
    def extended_id_to_piece(self):
        return {}


def _logits(vocab=2048):
    torch.manual_seed(0)
    lg = torch.randn(1, 1, vocab) * 2.0
    lg[0, 0, 5] += 6
    lg[0, 0, 6] += 5
    lg[0, 0, 7] += 4
    lg[0, 0, 8] += 3
    return lg


def test_topk_extract_unique_and_normalized():
    vocab = 2048
    seq = torch.tensor([[5, 6, 7, 8, 5, 6, 7, 8, 5, 6]])
    settings = ExLlamaV2Sampler.Settings(temperature=0.8, top_p=0.95, top_k=0)
    _, kt, kp, _, _ = ExLlamaV2Sampler.sample(
        _logits(vocab), settings, seq, 0.5, _FakeTok(vocab), None, vocab
    )
    kt_list = kt[0, 0].tolist()
    assert len(set(kt_list)) == len(kt_list), "duplicate top-k token ids"
    assert float(kp.sum()) == pytest.approx(1.0, abs=1e-5)
    p = torch.zeros(vocab)
    p.scatter_(0, kt[0, 0].long(), kp[0, 0].float())
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-5)
    assert int(p.argmax()) == int(kt[0, 0, 0])


def test_dense_probs_exotic_normalized():
    from exllamav2.mtp_mp import MTPMPDriver

    vocab = 2048
    seq = torch.tensor([[5, 6, 7, 8, 5, 6, 7, 8, 5, 6]])
    settings = ExLlamaV2Sampler.Settings(
        temperature=0.8, top_p=0.95, top_k=0, dry_multiplier=0.8
    )
    p = MTPMPDriver._dense_probs(
        _logits(vocab), settings, _FakeTok(vocab), seq, None
    )
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-5)
    assert int(p.argmax()) == 393
