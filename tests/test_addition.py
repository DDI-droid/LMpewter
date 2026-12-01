"""
Tests for the addition dataset and its data loader.

python -m pytest tests/test_addition.py -v
"""

import random

import pytest
import torch

from src.dataset.addition import DIGITS, AdditionDataset, addition_data_loader, to_base


class CharTokenizer:
    """Stand-in for our tokenizer: one token per character, <bos> is the last id."""
    def __init__(self):
        self.vocab = DIGITS + "+="
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.bos = len(self.vocab)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def get_bos_token_id(self):
        return self.bos


def parse(ex, ds):
    """Read operands and sum back out of the text, undoing any reversal."""
    def val(s, reverse):
        return int(s[::-1] if reverse else s, ds.base)
    assert ex.prompt.endswith("=")
    operands = [val(s, ds.reverse_operands) for s in ex.prompt[:-1].split("+")]
    return operands, val(ex.answer, ds.reverse_answer)


@pytest.mark.parametrize("n", [0, 1, 9, 10, 255, 12345678901234567890])
@pytest.mark.parametrize("base", [2, 3, 10, 16, 36])
def test_to_base_roundtrip(n, base):
    assert int(to_base(n, base), base) == n


def test_digits_above_nine_are_capital_letters():
    assert to_base(255, 16) == "FF"
    assert to_base(35, 36) == "Z"
    ds = AdditionDataset(base=16, min_digits=8, max_digits=8)
    rng = random.Random(0)
    text = "".join(ds.sample(rng).prompt for _ in range(100))
    assert not any(c.islower() for c in text)


@pytest.mark.parametrize("kw", [
    dict(),
    dict(base=2, max_digits=20),
    dict(base=16, n_operands=3),
    dict(reverse_answer=True),
    dict(reverse_operands=True, reverse_answer=True, base=7, n_operands=4),
    dict(min_digits=50, max_digits=60),
])
def test_text_is_a_correct_sum(kw):
    ds = AdditionDataset(**kw)
    rng = random.Random(0)
    for _ in range(500):
        ex = ds.sample(rng)
        operands, total = parse(ex, ds)
        assert operands == list(ex.operands)
        assert len(operands) == ds.n_operands
        assert total == sum(operands)


def test_digit_counts_cover_the_range_with_no_leading_zeros():
    ds = AdditionDataset(min_digits=3, max_digits=7)
    rng = random.Random(0)
    seen = set()
    for _ in range(2000):
        ex = ds.sample(rng)
        for s in ex.prompt[:-1].split("+"):
            assert 3 <= len(s) <= 7
            assert s[0] != "0"
            seen.add(len(s))
    assert seen == {3, 4, 5, 6, 7}


def test_one_digit_operands_include_zero():
    ds = AdditionDataset(min_digits=1, max_digits=1)
    rng = random.Random(0)
    values = {x for _ in range(500) for x in ds.sample(rng).operands}
    assert values == set(range(10))


def test_sampling_is_reproducible():
    ds = AdditionDataset()
    a = [ds.sample(random.Random(7)) for _ in range(3)]
    b = [ds.sample(random.Random(7)) for _ in range(3)]
    assert a == b


def test_longest():
    ds = AdditionDataset(max_digits=4)
    ex = ds.longest()
    assert ex.prompt == "9999+9999="
    assert ex.answer == "19998"


@pytest.mark.parametrize("kw", [dict(), dict(reverse_answer=True, base=16, n_operands=3)])
def test_loader_rows(kw):
    tok = CharTokenizer()
    ds = AdditionDataset(min_digits=1, max_digits=5, **kw)
    longest = ds.longest()
    T = 1 + len(longest.prompt) + len(longest.answer)
    loader = addition_data_loader(ds, tok, batch_size=64, device="cpu", seed=0)
    for _ in range(3):
        x, y = next(loader)
        assert x.shape == y.shape == (64, T)
        assert x.dtype == y.dtype == torch.long
        for xi, yi in zip(x.tolist(), y.tolist()):
            assert xi[0] == tok.bos
            # supervised targets are exactly: answer, then <bos>
            sup = [t for t in yi if t != -1]
            assert sup[-1] == tok.bos
            answer = tok.decode(sup[:-1])
            # the input is <bos> prompt answer (then padding)
            n = 1 + xi[1:].index(tok.stoi["="]) + 1 + len(answer)
            prompt = tok.decode(xi[1:n - len(answer)])
            assert prompt.endswith("=")
            ex = ds.render([int(s[::-1] if ds.reverse_operands else s, ds.base)
                            for s in prompt[:-1].split("+")])
            assert ex.answer == answer
            assert tok.decode(xi[n - len(answer):n]) == answer
            # loss starts at the "=" position: target there is the first answer digit
            first = yi.index(sup[0])
            assert xi[first] == tok.stoi["="]
            # targets are inputs shifted left by one wherever supervised
            for j, t in enumerate(yi):
                if t != -1 and j + 1 < n:
                    assert xi[j + 1] == t


def test_loader_seeds_and_ranks(monkeypatch):
    tok = CharTokenizer()
    ds = AdditionDataset()
    first = lambda seed: next(addition_data_loader(ds, tok, 16, device="cpu", seed=seed))[0]
    assert torch.equal(first(0), first(0))
    assert not torch.equal(first(0), first(1))
    rank0 = first(0)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert not torch.equal(rank0, first(0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_loader_cuda_matches_cpu():
    tok = CharTokenizer()
    ds = AdditionDataset()
    x, y = next(addition_data_loader(ds, tok, 32, device="cuda", seed=0))
    torch.cuda.synchronize()
    assert x.is_cuda and y.is_cuda
    cx, cy = next(addition_data_loader(ds, tok, 32, device="cpu", seed=0))
    assert torch.equal(x.cpu(), cx) and torch.equal(y.cpu(), cy)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_batch_runs_through_nanochat_gpt(device):
    from src.nanochat.gpt import GPT, GPTConfig
    tok = CharTokenizer()
    ds = AdditionDataset(max_digits=5)
    x, y = next(addition_data_loader(ds, tok, 8, device=device))
    config = GPTConfig(sequence_len=x.size(1), vocab_size=tok.bos + 1, n_layer=2,
                       n_head=2, n_kv_head=2, n_embd=64, window_pattern="L")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()
