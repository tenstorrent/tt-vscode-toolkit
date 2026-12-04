#!/usr/bin/env python3
"""Compare greedy decode speed with host sampling and with device sampling.

Loads tt-chat-direct.py as a module (so the numbers come from the template's own helpers),
loads the model once, then times N decode steps in each mode, alternating, three runs each,
after one warm-up run per mode. It also checks that both modes produce the same tokens.

Usage (from a tt-metal checkout, under a chip lease):
    export HF_MODEL=unsloth/Llama-3.2-1B-Instruct PYTHONPATH=$PWD TT_METAL_HOME=$PWD
    gozer run --chips 1 --who you --reason "sampling bench" -- \
        python3 /path/to/scripts/bench-direct-sampling.py content/templates/tt-chat-direct.py

Measured 2026-12-03 on a Blackhole p300c (two chips visible, mesh 1x2), tt-metal v0.83.0,
Llama-3.2-1B-Instruct, tracing off, 96 tokens: host 16.02 ms/token (62.4 tok/s), device
11.91 ms/token (84.0 tok/s), identical tokens. One model, one board, tracing off: treat it
as evidence for that setup, and re-run it for a larger model or with tracing on.
"""
import importlib.util, os, statistics, sys, time
import torch

tpl = sys.argv[1]
spec = importlib.util.spec_from_file_location("tpl", tpl)
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
SamplingParams = t.Generator.decode_forward.__globals__["SamplingParams"]

N = int(os.environ.get("BENCH_TOKENS", "96"))
PROMPT = "Write a short story about a robot who learns to paint."

mesh, fabric = t.open_mesh()
try:
    generator, model_args, model, page_table, kv, _ = t.prepare_generator(mesh, max_generated_tokens=N + 8)

    def run(mode):
        toks, pos, dpos, plens = t.preprocess_inputs_prefill(
            [PROMPT], model_args.tokenizer, [model_args], instruct=True, max_generated_tokens=N, max_prefill_len=2048)
        pt = torch.stack(toks).view(1, -1)
        logits = generator.prefill_forward_text(pt, page_table=page_table, kv_cache=[kv], prompt_lens=dpos)
        out_tok = torch.argmax(logits, dim=-1)
        cur = torch.tensor([dpos[0]])
        out = [int(out_tok[0])]
        sp = SamplingParams(temperature=0.0, top_k=-1, top_p=1.0)
        t0 = time.perf_counter()
        for i in range(N):
            if mode == "host":
                lg = t.decode_step(generator, out_tok, cur, page_table, kv)
                _, out_tok = t.sample_host(lg, temperature=0.0, top_p=0.9, on_host=True)
            else:
                res, _ = generator.decode_forward(
                    out_tok, cur, enable_trace=False, page_table=page_table, kv_cache=[kv],
                    sampling_params=sp, prompt_tokens=pt, output_tokens=out_tok,
                    reload_inputs=True, reload_page_table=False,
                    reload_sampling_params=True, reset_sampling_state=(i == 0))
                out_tok = res.unsqueeze(1) if res.dim() == 1 else res
            out.append(int(out_tok[0].item()))
            cur += 1
        return out, time.perf_counter() - t0

    run("host")  # warm-up: compile kernels
    run("device")
    res = {"host": [], "device": []}; outs = {}
    for rep in range(3):
        for mode in ("host", "device"):
            o, secs = run(mode); res[mode].append(secs / N * 1000); outs[mode] = o
    for m in res:
        print(f"RESULT {m}: ms/token per run {[round(x,2) for x in res[m]]} median {statistics.median(res[m]):.2f} ms = {1000/statistics.median(res[m]):.1f} tok/s")
    same = outs["host"] == outs["device"]
    first_diff = next((i for i,(a,b) in enumerate(zip(outs["host"], outs["device"])) if a != b), None)
    print(f"RESULT identical_tokens={same} first_diff_index={first_diff} N={N}")
finally:
    t.close_mesh(mesh, fabric)
