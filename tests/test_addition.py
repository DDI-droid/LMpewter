"""
Tests for the addition dataset and its data loader.

python -m pytest tests/test_addition.py -v
"""

import numpy as np
import pytest
import torch

from src.dataset.addition import (
    DIGITS, AdditionDataset, addition_data_loader, addition_data_loader_with_state,
    digits_to_int, to_base,
)

CONFIGS = [
    dict(),
    dict(base=2, max_digits=20),
    dict(base=16, n_operands=3),
    dict(reverse_answer=True),
    dict(reverse_operands=True, reverse_answer=True, base=7, n_operands=4),
    dict(min_digits=50, max_digits=60, base=36),
]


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


def parse(prompt, answer, ds):
    """Read operands and sum back out of the text with int(), undoing any reversal."""
    def val(s, reverse):
        return int(s[::-1] if reverse else s, ds.base)
    assert prompt.endswith("=")
    return [val(s, ds.reverse_operands) for s in prompt[:-1].split("+")], val(answer, ds.reverse_answer)


# -----------------------------------------------------------------------------
# numbers and text

@pytest.mark.parametrize("n", [0, 1, 9, 10, 255, 12345678901234567890])
@pytest.mark.parametrize("base", [2, 3, 10, 16, 36])
def test_to_base_roundtrip(n, base):
    assert int(to_base(n, base), base) == n
    assert digits_to_int([DIGITS.index(c) for c in reversed(to_base(n, base))], base) == n


def test_digits_above_nine_are_capital_letters():
    assert to_base(255, 16) == "FF"
    assert to_base(35, 36) == "Z"
    ds = AdditionDataset(base=16, min_digits=8, max_digits=8)
    rng = np.random.default_rng(0)
    text = "".join(ds.sample(rng).prompt for _ in range(100))
    assert not any(c.islower() for c in text)


def test_render():
    assert AdditionDataset().render([123, 456]).prompt == "123+456="
    ex = AdditionDataset(reverse_operands=True, reverse_answer=True).render([120, 5])
    assert (ex.prompt, ex.answer) == ("021+5=", "521")


@pytest.mark.parametrize("kw", CONFIGS)
def test_sample_is_a_correct_sum(kw):
    ds = AdditionDataset(**kw)
    rng = np.random.default_rng(0)
    for _ in range(200):
        ex = ds.sample(rng)
        operands, total = parse(ex.prompt, ex.answer, ds)
        assert operands == list(ex.operands)
        assert len(operands) == ds.n_operands
        assert total == sum(operands)


# -----------------------------------------------------------------------------
# digit arrays

@pytest.mark.parametrize("kw", CONFIGS)
def test_sample_digits(kw):
    ds = AdditionDataset(**kw)
    x, xlen, s, slen = ds.sample_digits(np.random.default_rng(0), 512)
    n, D, K = ds.n_operands, ds.max_digits, ds.answer_digits
    assert x.shape == (512, n, D) and xlen.shape == (512, n)
    assert s.shape == (512, K) and slen.shape == (512,)
    assert x.min() >= 0 and x.max() < ds.base and s.min() >= 0 and s.max() < ds.base
    assert xlen.min() >= ds.min_digits and xlen.max() <= ds.max_digits
    for b in range(512):
        ops = []
        for m in range(n):
            L = xlen[b, m]
            assert not x[b, m, L:].any()                  # zero past the length
            assert L == 1 or x[b, m, L - 1] != 0          # no leading zero
            ops.append(digits_to_int(x[b, m, :L], ds.base))
        S = slen[b]
        assert not s[b, S:].any()
        assert S == 1 or s[b, S - 1] != 0
        assert digits_to_int(s[b, :S], ds.base) == sum(ops)


def test_digit_counts_cover_the_range():
    ds = AdditionDataset(min_digits=3, max_digits=7)
    _, xlen, _, _ = ds.sample_digits(np.random.default_rng(0), 2000)
    assert set(xlen.flatten().tolist()) == {3, 4, 5, 6, 7}


def test_one_digit_operands_include_zero():
    ds = AdditionDataset(min_digits=1, max_digits=1)
    x, _, _, _ = ds.sample_digits(np.random.default_rng(0), 500)
    assert set(x.flatten().tolist()) == set(range(10))


def to_digit_arrays(ds, problems, D):
    """Operand tuples -> (x, xlen) digit arrays padded to width D, built with to_base (not the sampler)."""
    x = np.zeros((len(problems), ds.n_operands, D), dtype=np.int64)
    xlen = np.zeros((len(problems), ds.n_operands), dtype=np.int64)
    for r, ops in enumerate(problems):
        for m, v in enumerate(ops):
            s = to_base(v, ds.base)[::-1]
            xlen[r, m] = len(s)
            x[r, m, :len(s)] = [DIGITS.index(c) for c in s]
    return x, xlen


def problems_of(ds, x, xlen):
    return {tuple(digits_to_int(x[b, m, :xlen[b, m]], ds.base) for m in range(ds.n_operands))
            for b in range(len(x))}


def test_splits_are_disjoint_and_sized():
    ds = AdditionDataset(min_digits=1, max_digits=2)      # 100 x 100 = 10,000 problems
    everything = [(a, b) for a in range(100) for b in range(100)]
    key = ds.split_key(*to_digit_arrays(ds, everything, 2))
    in_val = {p for p, k in zip(everything, key) if k >= 0.9}
    assert abs(len(in_val) / len(everything) - 0.1) < 0.01
    rng = np.random.default_rng(0)
    train = problems_of(ds, *ds.sample_digits(rng, 20000, "train")[:2])
    val = problems_of(ds, *ds.sample_digits(rng, 5000, "val")[:2])
    assert not train & val
    assert val <= in_val and not train & in_val


def test_split_key_ignores_padding_width():
    ds = AdditionDataset(n_operands=3, base=16)
    problems = [(0, 0, 0), (1, 2, 3), (255, 4096, 7), (10**9, 1, 0)]
    assert np.array_equal(ds.split_key(*to_digit_arrays(ds, problems, 9)),
                          ds.split_key(*to_digit_arrays(ds, problems, 40)))


def test_custom_splits():
    splits = {"train": 0.5, "val": 0.25, "test": 0.25}
    ds = AdditionDataset(max_digits=6, splits=splits)
    rng = np.random.default_rng(0)
    for name, (lo, hi) in ds.split_ranges.items():
        key = ds.split_key(*ds.sample_digits(rng, 1000, name)[:2])
        assert ((key >= lo) & (key < hi)).all()
    assert ds.split_ranges["test"][1] == 1.0


def test_bad_splits():
    with pytest.raises(AssertionError, match="sum to 1"):
        AdditionDataset(splits={"train": 0.9, "val": 0.2})
    with pytest.raises(AssertionError, match="> 0"):
        AdditionDataset(splits={"train": 1.0, "val": 0.0})
    with pytest.raises(AssertionError, match="unknown split"):
        AdditionDataset().sample_digits(np.random.default_rng(0), 4, "test")


def test_split_with_no_problems_raises():
    ds = AdditionDataset(max_digits=1, base=2, splits={"train": 1 - 1e-9, "val": 1e-9}) # 4 problems in all
    with pytest.raises(ValueError, match="too few problems"):
        ds.sample_digits(np.random.default_rng(0), 4, "val")


def test_longest_sum_fits():
    ds = AdditionDataset(max_digits=4)
    assert ds.answer_digits == 5                          # 9999+9999 = 19998
    assert ds.seq_len == len("<") + len("9999+9999=") + len("19998")


# -----------------------------------------------------------------------------
# data loader

def decode_rows(x, y, tok):
    """Yield (prompt, answer, n) per row, checking the row layout and loss mask on the way."""
    eq = tok.stoi["="]
    for xi, yi in zip(x.tolist(), y.tolist()):
        assert xi[0] == tok.bos
        k = xi.index(eq)                                   # position of "="
        sup = [p for p, t in enumerate(yi) if t != -1]
        assert sup == list(range(k, sup[-1] + 1))          # loss starts at "=" and is contiguous
        assert yi[sup[-1]] == tok.bos                      # and ends by predicting <bos>
        answer = tok.decode(yi[k:sup[-1]])
        n = sup[-1] + 1                                    # inputs are real up to here, then padding
        assert tok.decode(xi[k + 1:n]) == answer           # targets are inputs shifted by one
        assert all(v == tok.bos for v in xi[n:])
        yield tok.decode(xi[1:k + 1]), answer, n


@pytest.mark.parametrize("kw", CONFIGS)
def test_loader_rows(kw):
    tok = CharTokenizer()
    ds = AdditionDataset(**kw)
    loader = addition_data_loader(ds, tok, 64, "train", device="cpu")
    for _ in range(3):
        x, y = next(loader)
        assert x.shape == y.shape == (64, ds.seq_len)
        assert x.dtype == y.dtype == torch.long
        for prompt, answer, _ in decode_rows(x, y, tok):
            operands, total = parse(prompt, answer, ds)
            assert total == sum(operands)
            ex = ds.render(operands)                       # same text as the reference renderer
            assert (ex.prompt, ex.answer) == (prompt, answer)


def test_loader_fills_longest_row_exactly():
    tok = CharTokenizer()
    ds = AdditionDataset(min_digits=6, max_digits=6, base=2)
    x, y = next(addition_data_loader(ds, tok, 256, "train", device="cpu"))
    lengths = [n for _, _, n in decode_rows(x, y, tok)]
    assert max(lengths) == ds.seq_len                     # a carry out of the top digit fills the row


def test_loader_val_rows_are_val_problems():
    tok = CharTokenizer()
    ds = AdditionDataset(max_digits=3)
    x, y = next(addition_data_loader(ds, tok, 256, "val", device="cpu"))
    problems = [tuple(parse(p, a, ds)[0]) for p, a, _ in decode_rows(x, y, tok)]
    key = ds.split_key(*to_digit_arrays(ds, problems, ds.max_digits))
    assert (key >= 0.9).all()


def test_loader_streams():
    tok = CharTokenizer()
    ds = AdditionDataset()
    first = lambda **kw: next(addition_data_loader(ds, tok, 16, device="cpu", **kw))[0]
    assert torch.equal(first(split="train"), first(split="train"))
    assert not torch.equal(first(split="train"), first(split="val"))
    assert not torch.equal(first(split="train"), first(split="train", seed=1))


def test_loader_ranks_differ(monkeypatch):
    tok = CharTokenizer()
    ds = AdditionDataset()
    rank0 = next(addition_data_loader(ds, tok, 16, "train", device="cpu"))[0]
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    rank1 = next(addition_data_loader(ds, tok, 16, "train", device="cpu"))[0]
    assert not torch.equal(rank0, rank1)


def test_resume_is_exact():
    tok = CharTokenizer()
    ds = AdditionDataset()
    loader = addition_data_loader_with_state(ds, tok, 8, "train", device="cpu")
    batches = [next(loader) for _ in range(5)]
    assert [st for _, _, st in batches] == [{"batch": k} for k in range(5)]
    resumed = addition_data_loader_with_state(ds, tok, 8, "train", device="cpu", resume_state_dict=batches[2][2])
    for k in (2, 3, 4):
        x, y, st = next(resumed)
        assert st == {"batch": k}
        assert torch.equal(x, batches[k][0]) and torch.equal(y, batches[k][1])


def test_workers_do_not_change_the_data():
    tok = CharTokenizer()
    ds = AdditionDataset()
    runs = []
    for workers in (0, 1, 3):
        loader = addition_data_loader_with_state(ds, tok, 32, "train", device="cpu", workers=workers,
                                                 resume_state_dict={"batch": 7})
        runs.append([next(loader) for _ in range(6)])
        loader.close()                                     # shuts the thread pool down
    for other in runs[1:]:
        for (x, y, st), (ox, oy, ost) in zip(runs[0], other):
            assert st == ost and torch.equal(x, ox) and torch.equal(y, oy)
    assert [st["batch"] for _, _, st in runs[0]] == list(range(7, 13))


def test_tokenizer_must_be_one_token_per_symbol():
    class Pairs(CharTokenizer):
        def encode(self, text):
            return [0, 0] if text == "+" else super().encode(text)
    with pytest.raises(AssertionError, match="one token"):
        next(addition_data_loader(AdditionDataset(), Pairs(), 4, "train", device="cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_loader_cuda_matches_cpu():
    tok = CharTokenizer()
    ds = AdditionDataset()
    gpu, cpu = (addition_data_loader(ds, tok, 32, "train", device=d) for d in ("cuda", "cpu"))
    for _ in range(3):
        (x, y), (cx, cy) = next(gpu), next(cpu)
        torch.cuda.synchronize()
        assert x.is_cuda and y.is_cuda
        assert torch.equal(x.cpu(), cx) and torch.equal(y.cpu(), cy)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_batch_runs_through_nanochat_gpt(device):
    from src.nanochat.gpt import GPT, GPTConfig
    tok = CharTokenizer()
    ds = AdditionDataset(max_digits=5)
    x, y = next(addition_data_loader(ds, tok, 8, "train", device=device))
    config = GPTConfig(sequence_len=ds.seq_len, vocab_size=tok.bos + 1, n_layer=2,
                       n_head=2, n_kv_head=2, n_embd=64, window_pattern="L")
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    loss = model(x, y)
    assert torch.isfinite(loss)
    loss.backward()
