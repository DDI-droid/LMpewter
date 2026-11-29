# Length generalization in learned addition: where things stand

Checked against each paper's arXiv abstract on 2026-11-29. Most core results were also checked against the paper's main results. "EM" means exact match, the whole answer correct. "Train → test" is the operand length, in digits unless noted.

## Papers

| Paper | Key trick | Train → test | Result | Main caveat |
|---|---|---|---|---|
| [Neural GPU](https://arxiv.org/abs/1511.08228), Kaiser & Sutskever 2015 | Convolutional GRU, parameter-sharing relaxation | 20 → 2000 bits (binary + and ×) | No errors on tested inputs | Not a transformer. Only a few of 729 models got there |
| [Extensions and limitations of the Neural GPU](https://arxiv.org/abs/1611.00736), Price et al. 2016 | Curriculum (base 2→4→10), bigger model | ≤20 → 100 digits | >99% on random inputs | Breaks on long carry chains |
| [Limitations of transformers on simple arithmetic](https://arxiv.org/abs/2102.13019), Nogueira et al. 2021 | Position tokens in the number's written form | In-distribution, up to 60 digits | Learns 60-digit + and − | No extrapolation, at any model or data size |
| [Exploring length generalization in LLMs](https://arxiv.org/abs/2207.04901), Anil et al. 2022 | Fine-tuning vs. scratchpad + in-context examples | — | Fine-tuning fails at every scale | Pretrained LLMs, not addition-specific |
| [Neural networks and the Chomsky hierarchy](https://arxiv.org/abs/2207.02098), Delétang et al. 2022 | 20,910 models, 15 tasks | ≤40 → 41–500 | Transformers fail binary + and × | Only memory-augmented RNNs solve the harder tasks |
| [Length generalization in arithmetic transformers](https://arxiv.org/abs/2306.15400), Jelassi et al. 2023 | Relative position encoding; "priming" with a few long examples | +: 5 → 15; ×: 5×3 → 35×3 | Works | × needs priming, so the model does see some long examples |
| [Teaching arithmetic to small transformers](https://arxiv.org/abs/2307.03381), Lee et al. 2023 | Reversed output, scratchpad formats | In-distribution | Big gains in accuracy and sample efficiency | Struggles beyond training lengths |
| [Positional encoding and length generalization](https://arxiv.org/abs/2305.19466), Kazemnejad et al. 2023 | Compares 5 position encodings in decoder-only models | — | No position encoding (NoPE) does best | No addition-specific fix |
| [Randomized positional encodings](https://arxiv.org/abs/2305.16843), Ruoss et al. 2023 | Randomized position encodings | ≤40 → 41–500 | +12% on average across tasks | Binary + reaches 64.5%. Encoder-only |
| [What algorithms can transformers learn? (RASP-L)](https://arxiv.org/abs/2310.16028), Zhou et al. 2023 | Index hints, balanced carries | ~40 → 50 | Most runs perfect (reversed order) | Normal-order addition is not expressible in RASP-L |
| [Attention bias calibration](https://arxiv.org/abs/2310.11984), Duan, Shi & Xu 2023 | Attention bias calibration | 6 → 60 | 99.8% | Encoder-decoder, reversed output |
| [Length generalization, but not robustly](https://arxiv.org/abs/2402.09371), Zhou et al. 2024 | FIRE position encoding + randomized positions + reversed format + index hints | 40 → 100 | >98% (best of 10 seeds) | Large variance across seeds and data order |
| [Abacus embeddings](https://arxiv.org/abs/2405.17399), McLeish et al. 2024 | Embedding of each digit's place value; looped layers | 20 → 100 (up to 120) | Up to 99% at 100 digits | Reversed digits. × only in-distribution |
| [Position coupling](https://arxiv.org/abs/2405.20671), Cho et al. 2024 | Digits of the same place value share a position ID | 1–30 → 200 | >95% EM (median of 8 runs) | Hand-designed for each task |
| [Operand length and count](https://arxiv.org/abs/2410.15787), Cho et al. 2024 | Scratchpad + multi-level position coupling | +: up to 10 numbers of 10 digits → 30 numbers of 30 digits | Median EM ≥90% | About 2–3× only |
| [Turing programs](https://arxiv.org/abs/2407.03310), Hou et al. 2024 | Chain of thought that mimics a Turing machine | +: 50 → 100 | 98% | About 2×. Varies across seeds |
| [Structural symmetry](https://arxiv.org/abs/2406.01895), Sabbaghi et al. 2024 | Reversed format + relative position encoding | +: ≤5 → 50 | Generalizes | Encoder-only. × only with a short multiplier |
| [Looped transformers](https://arxiv.org/abs/2409.15647), Fan et al. 2024 | Looped model, number of steps adapts to input length | Binary +: <20 → 30 bits | ≈100% | Training needs the step count. Short test range |
| [Self-improving transformers](https://arxiv.org/abs/2502.01612), Lee et al. 2025 | Trains on its own filtered outputs, one length longer each round | +: 10 → 100 | No apparent saturation | Model does see longer lengths, through its own outputs. Needs filtering |
| [Transformer as a full adder](https://arxiv.org/abs/2406.00075), Patriota 2024 | 2-layer decoder acts as a full adder; outer loop feeds digit pairs | 1-digit pairs → 1000 digits | All tested sums correct | The loop is hand-written, not learned |
| [Randomized loop counts](https://arxiv.org/abs/2606.29983), Kuo et al. 2026 | Random loop counts, learned stopping | Binary + and others | Lower variance on longer inputs | Looped models are still unreliable across runs |

## What LLMs do instead

- [Arithmetic without algorithms](https://arxiv.org/abs/2410.21272), Nikankin et al. 2024: LLMs add with a "bag of heuristics" spread across neurons.
- [Fourier features](https://arxiv.org/abs/2406.03445), T. Zhou et al. 2024: MLPs track magnitude, attention does modular sums. Pretrained embeddings are crucial.
- [Helix and "Clock"](https://arxiv.org/abs/2502.00873), Kantamneni & Tegmark 2025: numbers sit on a helix, and addition rotates around it.

## Status

**Solved, under conditions**
- Two-number decimal addition in small decoder-only models trained from scratch: 2.5–6.7× past training length at ≥95–99% EM. It needs a task-specific position scheme, reversed digits and one token per digit.

**Partly solved**
- **Robustness:** results vary with seed and data order, and long carry chains break models that score well on random inputs.
- **Many numbers at once, and multiplication:** about 2–3× past training.
- **Looped and adaptive-depth models:** they help, but knowing when to stop is unreliable.
- **Generic position encodings** (NoPE, randomized): they help but don't solve it.

**Open**
- More than 10× past training with a standard decoder and no hand-made position IDs.
- Length generalization for n×n multiplication.
- Showing that the trained model runs a carry algorithm rather than heuristics.

## Is "unbounded" addition even well defined?

Not for one fixed model with finite precision. Expressivity is not the bottleneck. Log-precision transformers sit inside uniform TC⁰ ([Merrill & Sabharwal](https://arxiv.org/abs/2207.00729)), and n-digit addition is in AC⁰, which is a smaller class.

The real limit is one set of weights working for every length. Known constructions have a horizon. Position coupling's 1-layer construction covers lengths of about 2^((d−17)/2), where d is the embedding width. Under finite precision, attention reduces to a hard argmax ([Izzo et al.](https://arxiv.org/abs/2510.27015)).

Learning theory guarantees only eventual success: some tasks length-generalize in the limit ([Huang et al.](https://arxiv.org/abs/2410.02140)), but the training length needed can be very large ([Yang et al.](https://arxiv.org/abs/2603.02238)). Behavior that is truly unbounded needs computation that grows with the input, such as looping or chain of thought.

So the honest claim to aim for is: **exact on adversarial carry chains up to length *L*, across seeds**, with *L* stated.
