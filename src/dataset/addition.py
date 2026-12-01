"""
Addition dataset, generated on the fly: "123+456=" -> "579".

Nothing is stored on disk. A seeded RNG makes every stream reproducible.

Sampling: each operand independently draws a digit count uniformly from
[min_digits, max_digits], then a number uniformly among those with exactly that
many digits (no leading zeros). Sampling numbers uniformly instead would make
almost every operand max length. Length generalization = train on one digit
range, test on a longer one.

The data loader turns examples into (inputs, targets) for GPT.forward:
    row     = <bos> prompt answer <bos>
    targets = -1 on <bos> and the prompt, so the loss is only on the answer and
              the closing <bos> (which tells the model where the answer ends;
              nanochat's Engine already stops generating on <bos>)
Rows are right-padded to one fixed length, so every batch has the same shape
and torch.compile never recompiles.
"""

import random
from dataclasses import dataclass

import torch

from src.nanochat.common import get_dist_info

DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" # digit symbols, so base <= 36


def to_base(n, base):
    """Non-negative int -> digit string in `base`, most significant digit first."""
    if base == 10:
        return str(n)
    out = []
    while True:
        n, r = divmod(n, base)
        out.append(DIGITS[r])
        if n == 0:
            return "".join(reversed(out))


@dataclass(frozen=True)
class Example:
    operands: tuple  # the numbers being added, as ints
    prompt: str      # e.g. "123+456="
    answer: str      # e.g. "579"


class AdditionDataset:
    """Endless random addition problems. Holds only its settings, no RNG state."""

    def __init__(self, min_digits=1, max_digits=10, n_operands=2, base=10,
                 reverse_operands=False, reverse_answer=False):
        assert 1 <= min_digits <= max_digits, f"bad digit range {min_digits}..{max_digits}"
        assert n_operands >= 2, "need at least two operands"
        assert 2 <= base <= len(DIGITS), f"base must be 2..{len(DIGITS)}"
        self.min_digits = min_digits
        self.max_digits = max_digits
        self.n_operands = n_operands
        self.base = base
        self.reverse_operands = reverse_operands # write operands least significant digit first
        self.reverse_answer = reverse_answer     # write the sum least significant digit first

    def render(self, operands):
        """Format a list of ints as an Example."""
        def fmt(n, reverse):
            s = to_base(n, self.base)
            return s[::-1] if reverse else s
        prompt = "+".join(fmt(x, self.reverse_operands) for x in operands) + "="
        answer = fmt(sum(operands), self.reverse_answer)
        return Example(tuple(operands), prompt, answer)

    def sample(self, rng):
        """One random Example, drawn with `rng` (a random.Random)."""
        operands = []
        for _ in range(self.n_operands):
            d = rng.randint(self.min_digits, self.max_digits)
            lo = 0 if d == 1 else self.base ** (d - 1)
            operands.append(rng.randrange(lo, self.base ** d))
        return self.render(operands)

    def longest(self):
        """The Example with the longest prompt and answer: every digit at its max."""
        return self.render([self.base ** self.max_digits - 1] * self.n_operands)


def addition_data_loader(dataset, tokenizer, batch_size, device="cuda", seed=0):
    """
    Endless (inputs, targets) batches of shape (batch_size, T), on `device`.

    `tokenizer` needs nanochat's interface: encode(str) -> list[int] and
    get_bos_token_id(). T is fixed by dataset.longest(). Each DDP rank draws
    from its own stream; use different seeds for train and val.
    """
    _, rank, _, _ = get_dist_info()
    rng = random.Random(f"addition-{seed}-{rank}")
    bos = tokenizer.get_bos_token_id()
    longest = dataset.longest()
    T = 1 + len(tokenizer.encode(longest.prompt)) + len(tokenizer.encode(longest.answer))
    use_cuda = torch.device(device).type == "cuda"
    while True:
        inputs, targets = [], []
        for _ in range(batch_size):
            ex = dataset.sample(rng)
            prompt = tokenizer.encode(ex.prompt)
            row = [bos] + prompt + tokenizer.encode(ex.answer) + [bos]
            pad = T - (len(row) - 1)
            assert pad >= 0, f"row longer than T={T}: {ex}"
            p = len(prompt)
            inputs.append(row[:-1] + [bos] * pad)
            targets.append([-1] * p + row[p + 1:] + [-1] * pad)
        x = torch.tensor(inputs, dtype=torch.long, pin_memory=use_cuda)
        y = torch.tensor(targets, dtype=torch.long, pin_memory=use_cuda)
        yield x.to(device, non_blocking=use_cuda), y.to(device, non_blocking=use_cuda)
