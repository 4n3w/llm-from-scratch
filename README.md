# Building an LLM From Scratch — A Study Guide

> "Someone asked what I'd do if I were 17. I'd learn how to build LLMs from scratch,
> and then train ones as powerful as I could with whatever hardware I could get
> access to." — Paul Graham

This guide is for someone who can already write production code but is rusty on
the ML-specific parts (backprop, PyTorch, why attention works), and who has one
consumer GPU (a 3090/4090-class card) rather than a cluster. That's a real
constraint, not a limitation to apologize for — everything here is scoped so a
single GPU is enough to *build and train something real*, not just read about it.

**Philosophy:** code is the spine. Every module ends with something you build
and run yourself. Each module opens with just enough theory to understand what
you're about to implement — not a full course, just the concept load-bearing for
that step. Every module also has an optional "go deeper" list of the actual
papers/lectures, for whenever you want to stop taking my summary's word for it.
None of it is mandatory before you're allowed to code.

## How to use this

- Go in order the first time — each module leans on the last (autograd → language
  modeling → attention → tokenization → training → scaling → post-training → eval).
- "Go deeper" links are optional side quests, not prerequisites. Skip them, or
  come back to them after the capstone.
- Each module has a **milestone**: a concrete, checkable "you're done when X runs
  and does Y." If you can't hit the milestone, that's the signal to slow down,
  not a signal you're bad at this.
- Rough pace estimates assume a few focused hours a week; compress freely if
  you're doing this full-time.

## Before you start

- Install a CUDA-enabled PyTorch build and confirm your GPU is visible:
  `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- You'll be cloning and modifying several small repos below — have git ready.
- If matrix/vector math or the chain rule feel genuinely shaky rather than just
  rusty, 3Blue1Brown's *Essence of Linear Algebra* and *Neural Networks* series
  are the fastest way to re-ground that before Module 1. If you can already
  explain what a gradient is, skip straight in.

---

## Module 0 — The whole thing in miniature (half a day)

**Goal:** see the entire arc — tokenizer, model, training loop, sampling — in one
sitting, before spending weeks building each piece for real. This is the trailer,
not the movie.

**Build:** run Karpathy's `microgpt` — a ~200-line, dependency-light script that
implements a full tiny GPT and trains it on CPU in about a minute.
- Gist: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
- Overview: https://karpathy.ai/microgpt.html

Run it top to bottom. Read it top to bottom. Don't worry about fully
understanding every line — just notice the shape: data → tokenizer → model →
loss → optimizer step → sample.

**Milestone:** you've run it, it produced output, and you can point at the file
and say roughly where "the model" ends and "the training loop" begins.

---

## Module 1 — Backprop & autograd from scratch (~1 week)

**Theory:** a neural net is a computational graph; backprop is the chain rule
applied mechanically to that graph. That's genuinely most of the idea.

**Build:** implement `micrograd` — Karpathy's ~100-line scalar-valued autograd
engine — by following the video, then close the video and rebuild it from memory.
- Repo: https://github.com/karpathy/micrograd
- Video (part of *Neural Networks: Zero to Hero*): https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ

**Go deeper:** CS231n's backprop notes; 3Blue1Brown's backprop episode if the
gradient flow still feels like magic.

**Milestone:** your own from-scratch autograd engine can train a tiny MLP on a
toy dataset (e.g. binary classification on a few dozen points) without you
importing PyTorch.

---

## Module 2 — Language modeling basics (~1 week)

**Theory:** a language model just predicts the next token given previous ones.
Cross-entropy loss, softmax, and embedding lookup are the three ideas that carry
you from "bigram counting" to "neural net that predicts text."

**Build:** work through the `makemore` series — bigram model → MLP → deeper nets
— on a list of names, predicting the next character each time.
- Repo: https://github.com/karpathy/makemore
- Videos: same *Zero to Hero* playlist as above.

**Go deeper:** the original word2vec papers, if embeddings feel unmotivated.

**Milestone:** you have a from-scratch (PyTorch is fine now) character-level
model that generates plausible-looking fake names, and you can explain why the
bigram version plateaus and the MLP version doesn't.

---

## Module 3 — Attention & the Transformer (~1–2 weeks)

**Essential reading (not optional for this module):**
- *Attention Is All You Need*: https://arxiv.org/abs/1706.03762
- *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/

Read the blog post first, the paper second — the post gives you the picture the
paper's notation is describing.

**Theory:** self-attention lets every token look at every other token and decide
how much to weight them, in parallel, without recurrence. Multi-head attention
runs several of these "attention patterns" at once; the transformer block is
attention + a small MLP + residual connections + normalization, stacked.

**Build:** implement scaled dot-product self-attention and a full transformer
block from scratch (no `nn.MultiheadAttention`), then wire it into a GPT that
trains on tiny Shakespeare. This is Karpathy's "Let's build GPT" video, which
lives in the same playlist and directly sets up the next module.

**Milestone:** you can derive the attention formula
(`softmax(QK^T / sqrt(d_k)) V`) on a whiteboard and explain what each term is
for, and your from-scratch transformer block trains and produces
Shakespeare-flavored gibberish that's clearly better than Module 2's output.

---

## Module 4 — Tokenization (~2–4 days)

**Theory:** models don't see characters or words, they see tokens from a fixed
vocabulary built by Byte Pair Encoding (BPE) — repeatedly merging the most
frequent adjacent byte pair. Tokenization quirks explain a surprising fraction
of weird LLM behavior (bad arithmetic, bad spelling tasks, non-English
inefficiency).

**Build:** implement your own BPE tokenizer from scratch — train it on a text
corpus, encode, decode, verify round-trips.
- Repo + lecture notes: https://github.com/karpathy/minbpe

**Milestone:** your own tokenizer, trained on a corpus of your choosing,
correctly encodes and decodes arbitrary text (including one weird edge case you
tried on purpose, like emoji or a long number).

---

## Module 5 — Assembling and training your own GPT (~2–3 weeks)

This is the module your single GPU is for.

**Build:** follow `build-nanogpt`, which reproduces `nanoGPT` commit-by-commit
so you see *why* each piece of code exists, then train your own small GPT
(roughly 10M–125M parameters, depending on patience) on your GPU.
- Step-by-step repo + video: https://github.com/karpathy/build-nanogpt
- Reference implementation: https://github.com/karpathy/nanoGPT

**Dataset choice** (pick based on how fast you want to iterate):
- `tinyshakespeare` — smallest, fastest smoke test, ships with nanoGPT.
- TinyStories (`roneneldan/TinyStories` on Hugging Face) — small vocabulary,
  simple stories; tiny models produce coherent-looking text fast, which is
  motivating.
- A subset of FineWeb-Edu (`HuggingFaceFW/fineweb-edu`) — closer to "real"
  pretraining data, if you want the full-size experience at a manageable slice.

**Theory (single-GPU practicalities — this is where most from-scratch attempts
stall, so don't skip it):** mixed precision, gradient accumulation (to simulate
a bigger batch than fits in memory), Flash Attention via PyTorch's
`scaled_dot_product_attention`, and `torch.compile`.
- https://huggingface.co/docs/transformers/v4.42.0/perf_train_gpu_one
- https://sebastianraschka.com/blog/2023/llm-grad-accumulation.html

**Go deeper:** `llm.c` (https://github.com/karpathy/llm.c) — the same training
loop written in raw C/CUDA, for when you want to see what PyTorch is doing for
you under the hood.

**Milestone:** a model you trained yourself, end to end, on your own GPU,
produces text that's clearly modeling structure beyond bigrams (grammar,
topical coherence over a sentence or two) — and you can state its parameter
count, training time, and final loss from memory.

---

## Module 6 — Scaling laws & data (~1 week, theory-forward)

**Theory:** loss falls predictably as a power law in model size, data size, and
compute — which is *why* "just make it bigger" has worked, and why compute
allocation between model size and data size matters.
- Kaplan et al., *Scaling Laws for Neural Language Models*:
  https://arxiv.org/abs/2001.08361
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla):
  https://arxiv.org/abs/2203.15556
- A 2024 replication attempt that questions some of Chinchilla's fitted
  constants — good for calibrating how much to trust any single scaling-law
  paper: https://arxiv.org/abs/2404.10102

**Optional build (ties the theory back to code):** train 3–4 sizes of your
Module 5 GPT on the same data, plot final loss against parameter count on a
log-log axis, and see your own tiny scaling curve.

**Milestone:** you can explain, in your own words, why a compute-optimal model
trained on too little data underperforms a smaller model trained on more —
which is the mistake GPT-3-era models made and Chinchilla corrected.

---

## Module 7 — Post-training: instruction tuning & preference optimization (~1–2 weeks)

**Theory:** a base model just continues text; instruction tuning (supervised
fine-tuning on instruction/response pairs) makes it follow instructions;
preference optimization further shapes *which* correct-ish response it prefers.
- InstructGPT: https://arxiv.org/abs/2203.02155
- DPO (Direct Preference Optimization): https://arxiv.org/abs/2305.18290

**Build:** take your Module 5 model, supervised-fine-tune it on a small
instruction dataset, then run DPO on a small preference dataset. Hugging Face's
TRL library has a maintained `DPOTrainer` you can point at your own model
checkpoint — check its current docs at fine-tuning time, since API details
shift between versions.

**Milestone:** your base model's default behavior (continue-the-text) visibly
changes after SFT (it now tries to answer instructions), and changes again
after DPO (its answers shift toward whichever side of your preference pairs you
favored).

---

## Module 8 — Evaluation (~3–5 days)

**Theory:** what a benchmark number actually measures, and where it lies to you
— a 10–100M-parameter model won't do well on standard LLM benchmarks, and that's
expected, not a bug in your training run.

**Build:** run EleutherAI's `lm-evaluation-harness` against your model for at
least one standard task, and separately build a small qualitative eval of your
own (a fixed list of prompts you read the outputs of by hand every time you
retrain) — the second one will teach you more at this scale than the first.
- https://github.com/EleutherAI/lm-evaluation-harness

**Milestone:** you have both a benchmark number and a set of qualitative
samples for your model, and can articulate what each does and doesn't tell you.

---

## Module 9 — Capstone

Put it together: your own tokenizer, your own transformer implementation,
trained from scratch on your own GPU, instruction-tuned, preference-optimized,
and evaluated both quantitatively and qualitatively. Write up what you built —
architecture, dataset, training time, final loss, what surprised you, what
you'd do differently at 10x the compute. This writeup is worth more to your
own understanding than the model checkpoint is.

---

## Extended track (optional — for after the capstone, or in parallel if you want more rigor)

- **Stanford CS336, "Language Modeling from Scratch"** — a full academic course
  covering everything above plus systems-level detail (efficient training,
  more architecture variants). Re-offered Spring 2026; lectures and assignments
  public.
  Site: https://stanford-cs336.github.io/spring2025/
- **Sebastian Raschka, *Build a Large Language Model (From Scratch)*** — a
  book-length, single-GPU-friendly walk through the same territory as Modules
  1–7, in a more traditional textbook format. Good as an alternate spine if you
  prefer reading a book to stitching together videos, or as a second
  explanation of anything above that didn't click the first time.
  Book: https://sebastianraschka.com/llms-from-scratch/
  Code: https://github.com/rasbt/LLMs-from-scratch
- **`nanochat`** — Karpathy's minimal full ChatGPT-clone pipeline (Nov 2025).
  Its default scale assumes a rented 8×H100 box, not a single consumer GPU, so
  treat it as a read-through for "how a real minimal pipeline is structured
  end to end" rather than something to run as-is — unless you want the exercise
  of scaling it down yourself.
  https://github.com/karpathy/nanochat

## Suggested pace

| Module | Focus | Rough time |
|---|---|---|
| 0 | Preview the whole pipeline | half a day |
| 1 | Backprop & autograd | 1 week |
| 2 | Language modeling basics | 1 week |
| 3 | Attention & Transformers | 1–2 weeks |
| 4 | Tokenization | 2–4 days |
| 5 | Train your own GPT | 2–3 weeks |
| 6 | Scaling laws | 1 week |
| 7 | Instruction tuning & DPO | 1–2 weeks |
| 8 | Evaluation | 3–5 days |
| 9 | Capstone writeup | ongoing |

That's roughly 10–14 weeks at a few hours a week — compress or stretch freely.
The point isn't the calendar, it's that by the end you'll have built, not just
read about, every layer between "matrix multiply" and "model that follows
instructions."
