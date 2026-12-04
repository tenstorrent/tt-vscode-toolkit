---
id: bounty-program
title: 'Bounty Program: Model Bring-Up'
description: >-
  Learn how to contribute to the Tenstorrent Bounty Program by bringing up new
  models on TT-Metalium. Follows the Phi-3-mini bring-up (issue #19416), including
  how it reached main, with paths and commands taken from the tt-metal v0.83.0
  source tree.
category: deeper
tags:
  - model
supportedHardware:
  - n150
  - n300
  - t3k
  - p100
  - p150
  - galaxy
status: validated
estimatedMinutes: 10
---

# Bounty Program: Model Bring-Up from Scratch

Every model `tt serve` can run was first brought up in tt-metal by someone.
This is that work.

This lesson walks through a model bring-up bounty, using the **Phi-3-mini-128k-instruct** bounty (issue #19416) as the case study. It follows the history of that issue as it happened, including the parts that did not go smoothly.

> **Versions and sources.** Paths, commands and class names below were checked against the tt-metal **v0.83.0** source tree. In v0.82.0 and later the TT-Transformers code lives in `models/ttt_compat/`. Before v0.82.0 it was `models/tt_transformers/`, which is now an import shim with no files in it. On an older checkout, replace `ttt_compat` with `tt_transformers` in every path. Facts about GitHub issues and pull requests were checked on 2026-12-03 and will change.

---

## What is the Bounty Program?

Tenstorrent posts bounties as GitHub issues on `tenstorrent/tt-metal`, with a dollar amount in the title. A model bring-up bounty asks for four things:

1. **Functionality.** The model compiles and runs end-to-end inference on the target hardware.
2. **Performance.** Throughput reaches a stated fraction of the theoretical maximum.
3. **Accuracy.** Output is compared against a CPU baseline. In the Phi-3 issue the bar is top-1 above 80% and top-5 above 95%.
4. **Documentation.** Someone else can build, install and run it from your instructions.

Read the bounty terms before you start: [Bounty Program Terms](https://docs.tenstorrent.com/bounty_terms.html).

### Difficulty and reward

Each issue carries `bounty_difficulty/easy`, `medium` or `hard` labels. For model bring-up the difficulty is set by throughput. The Phi-3 issue states:

| Tier | Reward | Throughput target | On Phi-3 (48 t/s/u maximum) |
|------|--------|-------------------|------------------------------|
| Easy | $500 | at least 25% of the theoretical maximum | about 12 t/s/u |
| Medium | $1,500 | at least 50% | about 24 t/s/u |
| Hard | $2,500 | at least 70% | about 34 t/s/u |

Other bounties use other measures. Always take the numbers from the issue you pick.

### What is open now

On 2026-12-03 the open issues with the `bounty` label were an OpenVLA fix (#65437) and two sharded-softmax fixes (#64647, #64575). They are op-level and model-correctness tasks. The LLM bring-up bounties used as examples here (phi-1, phi-1.5, phi-3-mini, phi-4) are closed. The workflow below applies to a new model bring-up whenever one is posted. Check the current list before you plan around it:

```bash
# Open bounties
gh issue list --repo tenstorrent/tt-metal --label bounty --state open
```

---

## Case Study: Phi-3-mini-128k-instruct (Issue #19416)

- **Model**: microsoft/Phi-3-mini-128k-instruct (3.8B parameters)
- **Hardware**: N150 / N300 (the issue also names LoudBox)
- **Theoretical maximum**: 48 tokens/second/user
- **Requirement from the issue**: use the TT-Transformers base in `models/tt_transformers` and reuse its modules with minimal changes. The issue marks this as strict, and says PRs that copy whole codebases will not be accepted.

### What happened

```text
2025-05-02  Issue assigned to the contributor (ign-msati)
2025-05-29  Contributor opens PR #22716
2025-08-22  Contributor opens a rebased PR, #27289
2025-08-27  A Tenstorrent engineer (mtairum) opens PR #27508, built on that work
2025-09-02  #27508 merges: "Phi-3-mini-128k-instruct model bringup"
2025-09-19  Issue #19416 closed
```

Both of the contributor's PRs were closed without merging. The work reached `main` through #27508, whose description says "Original author: @ign-msati" and links the earlier PR. The engineer ran the demo, attention, MLP, decoder and model tests on N150 and N300 before merging.

Two things follow for you. A bounty PR is a starting point that reviewers may finish or fold into their own PR, so keep your commits clean and credit-worthy, and keep talking on the issue thread. And "tests pass on my machine" is judged on the maintainers' hardware, so say exactly which device and tt-metal commit you used.

### What the merged change touched

PR #27508 changed 13 files. The ones that carry the model-specific work:

| File (path as of that PR) | Change | Why |
|---|---|---|
| `tt/rope.py` | +48 | `Phi3RotaryEmbedding`: picks `long_factor` or `short_factor` by sequence length |
| `tt/common.py` | +15 / -2 | A `longrope` scaling type and a `RopeScalingPhi3` config with `long_factor` and `short_factor` |
| `tt/load_checkpoints.py` | +69 / -1 | `fuse_mlp_meta` and `fuse_qkv_meta`: Phi-3 checkpoints ship fused gate/up and QKV weights |
| `tt/model_config.py` | +106 / -38 | Model name, tokenizer fallback, `<\|end\|>` as the end token, rope scaling, and the maximum prefill chunk size per device |
| `demo/simple_text_demo.py` | +15 / -3 | Demo parameters for the model |
| `tests/reference_outputs/Phi-3-mini-128k-instruct.refpt` | new | Reference tokens for the accuracy test |
| `tests/test_*.py` (5 files) | small | Test support for the new model |
| `README.md`, `PERF.md` | +1, +14 | Supported-model row and measured performance |

Most of the model is reused from the Llama implementation. The changes are about how this model stores its weights, how it scales RoPE, and per-device settings.

---

## Step-by-Step: Bringing Up a Model

### Phase 1: Setup and preparation

#### 1.1 Find a bounty and get assigned

Browse the `bounty` label (button at the end of this lesson), read the issue's requirements, and comment that you want it. Wait for an assignment before you open a PR. The assignment rules are in the issue and the bounty terms.

#### 1.2 Build tt-metal and a Python environment

If you do not have a tt-metal checkout, start with the [Build TT-Metal](command:tenstorrent.lesson.show?["build-tt-metal"]) lesson. On a TT-QuietBox 2 there is no `~/tt-metal` by default. The short version:

```bash
git clone https://github.com/tenstorrent/tt-metal.git ~/tt-metal --recurse-submodules
cd ~/tt-metal
./install_dependencies.sh     # system packages, needs sudo
./build_metal.sh              # the Tracy profiler is on by default
./create_venv.sh              # creates python_env with the development requirements
source python_env/bin/activate
export TT_METAL_HOME=$PWD
export PYTHONPATH=$PWD
```

Check that the device is visible:

```bash
tt-smi
```

#### 1.3 Run a reference demo

Run a model the framework already supports. If this fails, fix it before you touch your model.

```bash
export HF_MODEL=meta-llama/Llama-3.2-1B-Instruct   # small, quick to download
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-1"
```

The first run downloads the weights and builds kernel and weight caches, so it is slow. `MESH_DEVICE` is optional and lets you use fewer devices than are visible. `HF_MODEL` is required: the demo stops with "Please set HF_MODEL" without it.

---

### Phase 2: Baseline validation

#### 2.1 Run the reference model on CPU

Confirm the Hugging Face model gives sensible output before you debug anything on a chip.

```python
# validate_reference.py
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

name = "microsoft/Phi-3-mini-128k-instruct"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(name)

inputs = tokenizer("What is the capital of France?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

torch.save(outputs, "reference_token_ids.pt")   # the generated token ids
```

```bash
python3 validate_reference.py
```

#### 2.2 Check the architecture against what the framework supports

```bash
hf download microsoft/Phi-3-mini-128k-instruct config.json --local-dir ~/models/Phi-3
cat ~/models/Phi-3/config.json
```

The `architectures` field names the model class. The TT-Transformers README (`models/ttt_compat/README.md`) lists the architectures known to work: `LlamaForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, `MistralForCausalLM`, `Mistral3ForConditionalGeneration`, `Phi3ForCausalLM` and `Exaone4_5_ForConditionalGeneration` (text decoder only). A model in that list usually needs configuration, not new code.

Also check:

1. **Dimensions.** Tile-aligned sizes (multiples of 32) lay out best. The README describes `PAD_MLP_CORES` for hidden sizes that do not.
2. **Head counts.** Attention is split across devices by head, so the number of heads must divide by the number of devices (the README's example: 14 heads cannot run on more than 2 chips). The [Architecture Basics](command:tenstorrent.lesson.show?["ct7-architecture-basics"]) lesson explains why `num_groups` matters here.
3. **RoPE style.** `llama3`, `yarn` and `none` are supported. Phi-3 uses `longrope`, which is why it needed new code.
4. **Fit.** A Wormhole card has 12 GB of DRAM, roughly enough for a 12B-parameter model in BFP8. A 3.8B model fits on an n150.

---

### Phase 3: Component-wise bring-up

Test small pieces before the full model. The tt-metal bring-up guide (`models/docs/model_bring_up.md`) gives this order: decode stage modules first, each module on its own, then a decoder layer, then the full model, then prefill.

#### 3.1 Find the closest existing model

```bash
ls models/ttt_compat/model_params/
```

Each directory holds that model's `config.json`, `params.json` and `tensor_states.json`. For Phi-3 the closest model is Llama, because the framework is Llama-shaped.

#### 3.2 Test each module against PyTorch

The framework already ships a unit test per module in `models/ttt_compat/tests/`: `test_embedding.py`, `test_mlp.py`, `test_attention.py`, `test_decoder.py`, `test_lm_head.py`, `test_model.py`. They read `HF_MODEL`, so the same tests run against your model. This is the end of `test_mlp.py`:

```python
from models.common.utility_functions import comp_allclose, comp_pcc

pcc_required = 0.99
passing, pcc_message = comp_pcc(reference_output, tt_output_torch, pcc_required)

logger.info(comp_allclose(reference_output, tt_output_torch))
logger.info(f"PCC: {pcc_message}")
assert passing, f"MLP output does not meet PCC requirement {pcc_required}: {pcc_message}."
```

PCC is the Pearson correlation between the PyTorch output and the on-device output. Run the module tests with your model:

```bash
export HF_MODEL=microsoft/Phi-3-mini-128k-instruct
pytest models/ttt_compat/tests/test_mlp.py
pytest models/ttt_compat/tests/test_attention.py
pytest models/ttt_compat/tests/test_decoder.py
```

The classes under test are `MLP` (`tt/mlp.py`), `TransformerBlock` (`tt/decoder.py`), the rotary embedding classes (`tt/rope.py`) and `RMSNorm` (`models/common/rmsnorm.py`).

#### 3.3 Make the model-specific changes

Expect the small list from the case study table: a rope class, a scaling config, checkpoint-loading changes, and `model_config.py` entries. Two examples, from the current tree.

RoPE scaling for Phi-3 picks a factor list by sequence length (`tt/rope.py`):

```python
def apply_scaling(self, freqs: torch.Tensor) -> torch.Tensor:
    if self.max_seq_len_cached > self.orig_context_len:
        ext_factors = torch.tensor(self.long_factor, dtype=torch.float32)
    else:
        ext_factors = torch.tensor(self.short_factor, dtype=torch.float32)
    assert freqs.shape[-1] == ext_factors.shape[-1]
    return freqs / ext_factors
```

Per-model settings live in `tt/model_config.py`. `get_max_prefill_chunk_size` has a table of the largest prefill chunk per device, in thousands of tokens. For Phi-3-mini it is 32 on N150, 64 on N300 and 128 on T3K. Search for `Phi-3-mini` in that file to see the other places a model is special-cased.

Keep these changes small. The issue rejects PRs that copy the framework.

---

### Phase 4: Full model and accuracy

#### 4.1 Run the full demo

```bash
export HF_MODEL=microsoft/Phi-3-mini-128k-instruct
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-1"
```

Read the output. It should be coherent text for the prompt. The decode stage runs with batch 32 and the prefill stage with batch 1. The bring-up guide explains why.

#### 4.2 Measure accuracy with teacher forcing

The framework measures accuracy by exact token matching with teacher forcing. At each step the previous token is replaced by the reference token, so one wrong token does not corrupt the rest of the sequence. The demo reports it with:

```bash
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-1" --token_accuracy True
```

The pass thresholds come from `models/model_targets.yaml`, keyed by model, device, batch size and sequence length. For Phi-3-mini the file has `top1: 89` and `top5: 99` at batch 1, sequence length 512, on both `wh_n150` and `wh_n300`. If your model and device have no entry, the demo stops with `ValueError: Could not find centralized accuracy targets for <model> on <device>`. In tt-metal v0.83.0 that is what happens with Llama-3.2-1B on a P300. Add an entry for your model before you run this test.

The CI version of this test is `-k ci-token-matching`. It needs reference tokens for your model. The README says to generate them with `tests/generate_reference_hf.py`:

```bash
python3 models/ttt_compat/tests/generate_reference_hf.py \
  --model microsoft/Phi-3-mini-128k-instruct \
  --total_length 1024 \
  --output_file models/ttt_compat/tests/reference_outputs/Phi-3-mini-128k-instruct.refpt
```

Existing reference files, including `Phi-3-mini-128k-instruct.refpt`, sit in that directory; name yours the same way. Check the issue's bar (top-1 above 80%, top-5 above 95% for Phi-3) against what the test prints.

---

### Phase 5: Performance

#### 5.1 Measure

```bash
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-32"
```

Record time to first token and tokens per second per user (t/s/u), and compare them with the tier table in your issue. Expected values for supported models are in `models/model_targets.yaml`, and measured values are in `models/ttt_compat/PERF.md`.

#### 5.2 Tune precision and fidelity

Precision and math fidelity are set through `--optimizations`:

```bash
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-32" \
  --optimizations 'precision_cfg = {ff1_3: bfp4, ff2: bfp4, wqkv: bfp8, wo: bfp8}'
```

`tt/model_config.py` lists the supported keys. For different settings per decoder, pass `--decoder_config_file` with a JSON file (the repo has an example at `demo/config_16_decoders.json`). To make overrides permanent for one model, put `performance_decoder_config.json` or `accuracy_decoder_config.json` in its `model_params/<model-name>/` directory. Anything a file leaves unspecified falls back to the baseline configuration.

Other levers, covered in the [Advanced Performance Optimizations](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md) report: Metal Trace, multiple command queues, and sharding choices.

#### 5.3 Trace region size

Traced decode needs a trace region sized for the model. Sizes are declared in `models/model_trace_region_sizes.yaml`. A model with no entry falls back to dynamic allocation, and a model that needs a fixed region needs an entry. In October 2026 the Phi-3-mini and Mistral-7B N150 entries had to be raised for batch-32 decode (tt-metal #61573), so check this on every device you claim.

#### 5.4 Profile

The Tracy profiler is built by default in current tt-metal (`build_metal.sh --disable-profiler` turns it off). See `tech_reports/MetalProfiler` for how to capture and read a profile. Profile early so that you know where the time goes before you pick an optimization.

---

### Phase 6: Tests and CI

A bring-up touches several places that CI reads. For the Phi-3 PR these were the reference tokens, the test updates listed above, the demo parameters, and the README and PERF rows. In the current tree also look at:

- `models/model_targets.yaml`: expected performance and accuracy per device. The `phi-3-mini` entry is a short one to copy the format from. The accuracy test reads its thresholds here (see Phase 4).
- `models/ttt_compat/tests/test_ci_dispatch.py`: the list of models run in the nightly fast-dispatch tests on N150 and N300.
- The `ci-1`, `ci-32`, `ci-token-matching` and `ci-eval-*` test ids in `demo/simple_text_demo.py`.

Ask the issue thread or the reviewer which of these your model needs. Run the tests that apply on every device you claim.

Models need upkeep after they merge. For example, `model_config.py` carries a note that Phi-3's remote code leaves most weights randomly initialized on Hugging Face Transformers 5.x, so it is not forced; fixing Phi-3 checkpoint loading on 5.x took its own change (#60343).

---

### Phase 7: Documentation and submission

#### 7.1 Document

Add your model to the supported-models table in `models/ttt_compat/README.md` (the Phi-3 row lists the hardware and the `HF_MODEL` string), and add measured rows to `models/ttt_compat/PERF.md`. Fill in your own numbers:

```markdown
## <Model> on Tenstorrent hardware

- Model: <org/name> (<N>B parameters)
- Hardware: <device list>
- tt-metal commit: <hash>

### Run
export HF_MODEL=<org/name>
pytest models/ttt_compat/demo/simple_text_demo.py -k "performance and batch-1"

### Performance
| Device | Batch | t/s/u | Time to first token |
|--------|-------|-------|---------------------|
| <dev>  | <n>   | <measured> | <measured> |

### Accuracy
Top-1: <measured>   Top-5: <measured>   (<tokens> tokens, teacher forcing)
```

#### 7.2 Open the pull request

The issue's own checklist is the PR checklist:

- Model functionality verified
- Post-commit CI passes
- Model regression CI passes (if applicable)
- Device performance regression CI passes (if applicable)
- New or existing tests cover the change
- A demo script shows the inference output

Use `Closes #<issue>` in the description, say which devices and tt-metal commit you tested on, and list the files you changed and why. The issue notes that work may span several PRs, for example model code and tests first, then performance tests, then the demo. If the change is large, ask the issue thread how they want it split.

#### 7.3 Review

The issue sets the review bar: reuse the framework, keep CI green, and cover the change with tests. Answer review comments on the PR and the issue. As the case study shows, a maintainer may take your branch over, so keep your history readable.

---

## Applying This to Other Bounties

- **Transformer LLMs** in the supported-architecture list: the workflow above, with `model_config.py` entries and a RoPE or checkpoint-loading change if the model needs one.
- **Other transformer-like models** (vision transformers, CLIP, SAM): start from the most similar directory under `models/`, as the bring-up guide says. Reuse attention and normalization modules.
- **Diffusion models**: look at the existing Stable Diffusion implementations under `models/`.
- **New architectures** (state-space models, recurrent hybrids): these may need new TT-NN ops and more contact with the maintainers. Say so early on the issue.
- **Op-level bounties** (like the sharded softmax issues open today): the same discipline applies. Write a failing test for the bug first, then fix it.

---

## Tips from this case study

1. **Start with an easy bounty** to learn the workflow.
2. **Post updates on the issue** every few days. Nobody can help with what they cannot see.
3. **Reuse the framework.** The issue treats code duplication as a reason to reject a PR.
4. **Test each module as you go.** A PCC failure in one module is much easier to find than one in the full model.
5. **Measure performance early,** so that you know your tier before you invest in optimization.
6. **Validate the reference model first.** If the PyTorch output is wrong, no amount of work on the device fixes it.
7. **State your hardware and commit.** Results from other devices or other tt-metal versions do not carry over.

---

## Resources

### Documentation
- [Model Bring-Up Guide](https://github.com/tenstorrent/tt-metal/blob/main/models/docs/model_bring_up.md)
- [LLMs Bring-up in TT-NN](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/LLMs/llms.md)
- [Advanced Performance Optimizations](https://github.com/tenstorrent/tt-metal/blob/main/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md)
- [TT-NN Documentation](https://docs.tenstorrent.com/tt-metal/latest/ttnn/)
- [TT-Metalium Docs](https://docs.tenstorrent.com/tt-metal/latest/tt-metalium/index.html)
- [Bounty Program Terms](https://docs.tenstorrent.com/bounty_terms.html)

### The Phi-3 case study
- Issue [#19416](https://github.com/tenstorrent/tt-metal/issues/19416)
- Contributor PRs [#22716](https://github.com/tenstorrent/tt-metal/pull/22716) and [#27289](https://github.com/tenstorrent/tt-metal/pull/27289) (closed)
- Merged PR [#27508](https://github.com/tenstorrent/tt-metal/pull/27508)

### Community
- [Tenstorrent Discord](https://discord.gg/tenstorrent)
- [GitHub Discussions](https://github.com/tenstorrent/tt-metal/discussions)

---

## Next Steps

[🚀 Browse Open Bounties on GitHub](command:tenstorrent.bounty.browseOpen)

[📋 Copy Bounty Workflow Checklist](command:tenstorrent.bounty.copyChecklist)

---

## Summary

- How bounty issues are structured: functionality, performance tier, accuracy against a CPU baseline, documentation.
- How Phi-3-mini actually landed: two contributor PRs closed, one maintainer PR merged with the author credited.
- A seven-phase workflow: setup, baseline validation, component tests, full model and accuracy, performance, CI, submission. Each phase uses the commands and files that exist in tt-metal v0.83.0.
- Where model-specific changes go: RoPE, checkpoint loading, `model_config.py`, reference tokens, README and PERF rows.

The Tenstorrent community welcomes first contributions. Start small, test each module, reuse the framework, and keep the issue thread current.
