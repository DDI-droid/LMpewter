"""
Addition dataset, generated on the fly: "123+456=" -> "579".

All numbers are non-negative. Nothing is stored on disk. Every batch is drawn
from its own seeded RNG, so data is reproducible and resuming is exact.

Sampling: each operand independently draws a digit count uniformly from
[min_digits, max_digits], then a number uniformly among those with exactly that
many digits (no leading zeros). Sampling numbers uniformly instead would make
almost every operand max length. Length generalization = train on one digit
range, test on a longer one.

Splits: `splits` maps a name to a fraction, e.g. {"train": 0.9, "val": 0.1}.
Every problem hashes to a fixed key in [0, 1), and the fractions cut that range
into pieces, so the splits are disjoint: a val problem never shows up in
training. The key depends only on the problem (base and operands), not on
settings like max_digits, so a longer-range dataset agrees on the overlap.

The data loader builds (inputs, targets) for GPT.forward with numpy, a whole
batch at a time (no Python loop per problem):
    row     = <bos> prompt answer <bos>
    targets = -1 on <bos> and the prompt, so the loss is only on the answer and
              the closing <bos> (which tells the model where the answer ends;
              nanochat's Engine already stops generating on <bos>)
Rows are right-padded with <bos> to dataset.seq_len, so every batch has the
same shape and torch.compile never recompiles. Background threads build the
next batches while the GPU trains; each batch then goes to the GPU in one
pinned host-to-device copy.
"""

import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from src.nanochat.common import get_dist_info

DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" # digit symbols, so base <= 36


def _mix64(h):
    """splitmix64 finalizer, elementwise on uint64 arrays (wraps mod 2^64)."""
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def to_base(n, base):
    """Non-negative int -> digit string in `base`, most significant digit first."""
    assert n >= 0, "only non-negative numbers"
    out = []
    while True:
        n, r = divmod(n, base)
        out.append(DIGITS[r])
        if n == 0:
            return "".join(reversed(out))


def digits_to_int(digits, base):
    """Little-endian digit values -> int."""
    n = 0
    for d in reversed(digits):
        n = n * base + int(d)
    return n


@dataclass(frozen=True)
class Example:
    operands: tuple  # the numbers being added, as ints
    prompt: str      # e.g. "123+456="
    answer: str      # e.g. "579"


class AdditionDataset:
    """Endless random addition problems. Holds only its settings, no RNG state."""

    def __init__(self, min_digits=1, max_digits=10, n_operands=2, base=10,
                 reverse_operands=False, reverse_answer=False, splits=None):
        assert 1 <= min_digits <= max_digits, f"bad digit range {min_digits}..{max_digits}"
        assert n_operands >= 2, "need at least two operands"
        assert 2 <= base <= len(DIGITS), f"base must be 2..{len(DIGITS)}"
        splits = {"train": 0.9, "val": 0.1} if splits is None else dict(splits)
        assert splits and all(f > 0 for f in splits.values()), f"split fractions must be > 0: {splits}"
        assert abs(sum(splits.values()) - 1) < 1e-9, f"split fractions must sum to 1: {splits}"
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.n_operands = n_operands
        self.base = base
        self.reverse_operands = reverse_operands # write operands least significant digit first
        self.reverse_answer = reverse_answer     # write the sum least significant digit first
        self.splits = splits
        # each split owns the keys in [lo, hi); the last one ends exactly at 1
        edges = np.cumsum([0.0] + list(splits.values()))
        edges[-1] = 1.0
        self.split_ranges = {name: (edges[k], edges[k + 1]) for k, name in enumerate(splits)}
        # most digits a sum can have, and the row length that fits the longest problem:
        # <bos>, n operands each followed by "+" or "=", the answer (the closing <bos> is cut off inputs)
        self.answer_digits = len(to_base(n_operands * (base ** max_digits - 1), base))
        self.seq_len = 1 + n_operands * (max_digits + 1) + self.answer_digits

    def split_key(self, x, xlen):
        """
        Each problem's fixed key in [0, 1), which decides its split. Hashes the base and each
        operand's length and digits (a polynomial in the digits, mod 2^64). Digits past a
        number's length are 0 and add nothing, so the padding width D doesn't matter.
        """
        n, D = x.shape[1], x.shape[2]
        powers = np.cumprod(np.full(D, 0x9E3779B97F4A7C15, dtype=np.uint64))  # P^1..P^D, wrapping mod 2^64
        h = (x.astype(np.uint64) * powers).sum(axis=-1, dtype=np.uint64)      # (N, n)
        tag = xlen.astype(np.uint64) * np.uint64(0xD1B54A32D192ED03) + np.arange(n, dtype=np.uint64) * np.uint64(0x8CB92BA72F3D8DD7)
        h = np.bitwise_xor.reduce(_mix64(h ^ tag), axis=1)
        h = _mix64(h ^ np.uint64(self.base))
        return (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53

    def _draw(self, rng, N):
        """N random problems from the whole space: digits x (N, n, D) as uint8, lengths xlen (N, n)."""
        n, D, base = self.n_operands, self.max_digits, self.base
        xlen = rng.integers(self.min_digits, D + 1, size=(N, n))
        x = rng.integers(0, base, size=(N, n, D), dtype=np.uint8)
        b, m = np.nonzero(xlen > 1) # leading digit is never 0, except for 1-digit numbers
        x[b, m, xlen[b, m] - 1] = rng.integers(1, base, size=b.size, dtype=np.uint8)
        x *= np.arange(D) < xlen[..., None] # zero past the length
        return x, xlen

    def _add(self, x):
        """Sum digits s (N, K) and sum lengths slen (N,), adding column by column with carries."""
        N, K, D, base = x.shape[0], self.answer_digits, self.max_digits, self.base
        col = np.zeros((K, N), dtype=np.int64) # one row per place, so each step reads contiguous memory
        col[:D] = x.sum(axis=1, dtype=np.int64).T
        s = np.empty((K, N), dtype=np.uint8)
        carry = np.zeros(N, dtype=np.int64)
        for k in range(K):
            total = col[k] + carry
            carry = total // base
            s[k] = total - carry * base
        s = np.ascontiguousarray(s.T)
        nonzero = s != 0
        slen = np.where(nonzero.any(axis=1), K - np.argmax(nonzero[:, ::-1], axis=1), 1)
        return s, slen

    def sample_digits(self, rng, B, split="train"):
        """
        B random problems from `split`, as little-endian digit arrays, drawn with `rng` (a numpy Generator).
        Returns x (B, n, D) operand digits, xlen (B, n) operand lengths,
        s (B, K) sum digits, slen (B,) sum length. Digits past a number's length are 0.
        Problems from other splits are thrown away and redrawn.
        """
        assert split in self.split_ranges, f"unknown split {split!r}, have {list(self.splits)}"
        lo, hi = self.split_ranges[split]
        if (lo, hi) == (0.0, 1.0):
            x, xlen = self._draw(rng, B)
        else:
            xs, lens, have = [], [], 0
            draw = min(int(B / (hi - lo) * 1.1) + 16, 16 * B + 1024) # capped, so a tiny split can't blow up memory
            for _ in range(100):
                x, xlen = self._draw(rng, draw)
                key = self.split_key(x, xlen)
                keep = (key >= lo) & (key < hi)
                xs.append(x[keep])
                lens.append(xlen[keep])
                have += int(keep.sum())
                if have >= B:
                    break
            else:
                raise ValueError(f"split {split!r} has too few problems in digits {self.min_digits}..{self.max_digits}")
            x, xlen = np.concatenate(xs)[:B], np.concatenate(lens)[:B]
        s, slen = self._add(x)
        return x, xlen, s, slen

    def render(self, operands):
        """Format a list of non-negative ints as an Example."""
        def fmt(n, reverse):
            s = to_base(n, self.base)
            return s[::-1] if reverse else s
        prompt = "+".join(fmt(x, self.reverse_operands) for x in operands) + "="
        answer = fmt(sum(operands), self.reverse_answer)
        return Example(tuple(operands), prompt, answer)

    def sample(self, rng, split="train"):
        """One random problem from `split` as an Example (for evals and inspection)."""
        x, xlen, _, _ = self.sample_digits(rng, 1, split)
        return self.render([digits_to_int(x[0, k, :xlen[0, k]], self.base) for k in range(self.n_operands)])


def addition_data_loader_with_state(dataset, tokenizer, B, split, device="cuda", seed=0,
                                    resume_state_dict=None, workers=1):
    """
    Endless (inputs, targets, state_dict) batches of shape (B, dataset.seq_len), on `device`.
    `workers` background threads build batches ahead of time (0 = build each batch on demand).

    `tokenizer` needs nanochat's interface (encode(str) -> list[int], get_bos_token_id())
    and must map every digit, "+" and "=" to exactly one token.

    `split` is one of dataset.splits; only that split's problems are drawn.
    Batch k on a given rank is drawn from an RNG seeded by (seed, split, rank, k), so
    each rank, split and seed gets its own stream. state_dict = {"batch": k} for the
    batch just yielded. base_train saves it before training on that batch, so
    resuming from it yields batch k again, then k+1, ... exactly as before.
    """
    assert split in dataset.splits, f"unknown split {split!r}, have {list(dataset.splits)}"
    split_id = zlib.crc32(split.encode()) # stable across runs, unlike hash()
    _, rank, _, _ = get_dist_info()

    def token_id(symbol):
        ids = tokenizer.encode(symbol)
        assert len(ids) == 1, f"tokenizer must map {symbol!r} to one token, got {ids}"
        return ids[0]
    digit_ids = np.array([token_id(c) for c in DIGITS[:dataset.base]], dtype=np.int64)
    plus, equals, bos = token_id("+"), token_id("="), tokenizer.get_bos_token_id()

    n, D, K, T = dataset.n_operands, dataset.max_digits, dataset.answer_digits, dataset.seq_len
    W = n * D + K                    # src columns per row: operand digits, sum digits, then "+", "=", <bos>
    PLUS, EQUALS, BOS = W, W + 1, W + 2
    t = np.arange(T + 1, dtype=np.int32)
    use_cuda = torch.device(device).type == "cuda"

    def make_batch(k):
        """Batch k as one (2, B, T) int64 CPU tensor [inputs, targets], pinned when on CUDA."""
        rng = np.random.default_rng([seed, split_id, rank, k])
        x, xlen, s, slen = dataset.sample_digits(rng, B, split)
        xlen, slen = xlen.astype(np.int32), slen.astype(np.int32)
        src = np.empty((B, W + 3), dtype=np.int64)
        src[:, :n * D] = digit_ids[x.reshape(B, n * D)]
        src[:, n * D:W] = digit_ids[s]
        src[:, W:] = (plus, equals, bos)
        # idx[b, t] = the src column that goes at position t of row b (one gather builds the rows)
        idx = np.full((B, T + 1), BOS, dtype=np.int32) # <bos> also fills the closing slot and the padding
        start = np.ones((B, 1), dtype=np.int32)       # operand 0 starts right after <bos>
        for m in range(n):
            L = xlen[:, m:m + 1]
            p = t - start                             # offset inside operand m
            digit = p if dataset.reverse_operands else L - 1 - p
            idx = np.where((p >= 0) & (p < L), m * D + digit, idx)
            idx = np.where(p == L, EQUALS if m == n - 1 else PLUS, idx)
            start = start + L + 1
        S = slen[:, None]
        p = t - start                                 # offset inside the answer, which starts after "="
        digit = p if dataset.reverse_answer else S - 1 - p
        idx = np.where((p >= 0) & (p < S), n * D + digit, idx)
        row = np.take_along_axis(src, idx, axis=1)
        out = torch.empty((2, B, T), dtype=torch.long, pin_memory=use_cuda)
        o = out.numpy()
        o[0] = row[:, :-1]
        # loss only where p is -1 .. slen-1: those positions predict the answer digits, then <bos>
        p = p[:, :-1]
        np.copyto(o[1], np.where((p >= -1) & (p < S), row[:, 1:], -1))
        return out

    batch = resume_state_dict["batch"] if resume_state_dict is not None else 0
    if workers == 0:
        while True:
            both = make_batch(batch).to(device, non_blocking=use_cuda) # one host-to-device copy
            yield both[0], both[1], {"batch": batch}
            batch += 1
    # background threads build the next batches while training runs (numpy releases the GIL);
    # each batch depends only on its index, so the output is the same as workers=0
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="addition-loader")
    try:
        pending = deque(pool.submit(make_batch, batch + i) for i in range(2 * workers))
        while True:
            cpu = pending.popleft().result()
            pending.append(pool.submit(make_batch, batch + 2 * workers))
            both = cpu.to(device, non_blocking=use_cuda) # one host-to-device copy
            yield both[0], both[1], {"batch": batch}
            batch += 1
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def addition_data_loader(*args, **kwargs):
    """Same as addition_data_loader_with_state, without the state_dict."""
    for inputs, targets, _ in addition_data_loader_with_state(*args, **kwargs):
        yield inputs, targets
