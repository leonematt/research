#!/usr/bin/env python3
"""Tests that run anywhere: no GPU, no vLLM, no torch.

Unit tests cover the pure logic (argument merging, run sizing, metrics, adaptive repeats, trace
parsing, anomaly detection). The end-to-end test runs the real orchestrator against the stand-in
`vllm` CLI in tests/fake_vllm and a synthetic PyTorch worker (LLMBENCH_FAKE_TORCH=1), with injected
noise, a failing workload and a flag the "engine" rejects, then checks every CSV and that the
anomaly walk caught and retried what it should.

    python3 tests/run_tests.py            # everything (~2-3 min)
    python3 tests/run_tests.py unit       # unit tests only (seconds)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILS: list[str] = []


def check(cond: bool, what: str) -> None:
    print(("  ok    " if cond else "  FAIL  ") + what)
    if not cond:
        FAILS.append(what)


def unit() -> None:
    from llmbench import anomalies, profiling, sampling
    from llmbench.configs import merge_args, pytorch_catalog, vllm_catalog
    from llmbench.metrics import summarize
    from llmbench.taxonomy import CATEGORIES, all_comparisons
    from llmbench.workloads import build_workloads, make_prompts, num_prompts_for, output_lengths

    print("unit: configs")
    m = merge_args(["--enforce-eager", "--max-num-batched-tokens", "8192"],
                   ["--compilation-config", '{"cudagraph_mode": "NONE"}'],
                   ["--compilation-config", '{"pass_config": {"fuse_norm_quant": false}}', "-O1"], ["-O3"],
                   ["--enable-prefix-caching"], ["--no-enable-prefix-caching"])
    check(m.count("-O3") == 1 and "-O1" not in m, "merge_args keeps only the last -O level")
    cc = json.loads(m[m.index("--compilation-config") + 1])
    check(cc == {"cudagraph_mode": "NONE", "pass_config": {"fuse_norm_quant": False}}, "compilation-config deep-merged")
    check("--no-enable-prefix-caching" in m and "--enable-prefix-caching" not in m, "later --no-x overrides --x")

    print("unit: workloads")
    check(num_prompts_for(1, 256) == 8 and num_prompts_for(32, 256) == 128, "num_prompts: max(8, 4*C)")
    check(num_prompts_for(128, 1024) == 256, "num_prompts: output-token budget caps long outputs (>= 2*C)")
    wls = build_workloads("standard", 16384, quiet=True)
    labels = [w.label for w in wls]
    check(len(labels) == len(set(labels)), "no duplicate workloads (reference is a grid point)")
    mixed = next(w for w in wls if w.kind == "mixed")
    outs = output_lengths(mixed, 200, 42)
    check(min(outs) < mixed.output_len < max(outs) and abs(sum(outs) / 200 - mixed.output_len) < 0.15 * mixed.output_len,
          "mixed workload spreads output lengths around the mean")
    a = make_prompts(mixed, 10, list(range(100, 1000)), 7)
    b = make_prompts(mixed, 10, list(range(100, 1000)), 7)
    check(a.ids == b.ids and a.out_lens == b.out_lens, "prompts are deterministic (same ids for both engines)")

    print("unit: metrics + sampling")
    reqs = [dict(submit=0, first=0.1, token_times=[0.1, 0.2, 0.3], end=0.3, n_in=10, n_out=3)] * 4
    s = summarize(reqs, 1.0, {"ttft": 50, "tpot": 200})
    check(abs(s["median_ttft_ms"] - 100) < 1e-6 and abs(s["median_tpot_ms"] - 100) < 1e-6, "TTFT / TPOT")
    check(s["output_throughput"] == 12 and s["request_goodput"] == 0, "throughput and SLO goodput")
    p = sampling.Policy(2, 4, 0.05)
    quiet = [dict(output_throughput=100.0), dict(output_throughput=101.0)]
    noisy = [dict(output_throughput=100.0), dict(output_throughput=130.0)]
    check(not sampling.need_more(quiet, 2, p), "adaptive: quiet pair stops at min repeats")
    check(sampling.need_more(noisy, 2, p), "adaptive: noisy pair gets another repeat")
    check(not sampling.need_more(noisy + noisy, 4, p), "adaptive: stops at max repeats")
    check(sampling.need_more([dict(bench_rc=1.0)], 1, p), "adaptive: a failed repeat doesn't count")

    print("unit: profiling")
    tmp = Path(tempfile.mkdtemp())
    (tmp / "rank0.trace.json").write_text(json.dumps({"traceEvents": [
        {"ph": "X", "cat": "kernel", "name": "sm90_xmma_gemm_bf16bf16", "ts": 0, "dur": 600},
        {"ph": "X", "cat": "kernel", "name": "flash_fwd_splitkv_kernel", "ts": 600, "dur": 300},
        {"ph": "X", "cat": "kernel", "name": "ncclDevKernel_AllReduce", "ts": 900, "dur": 100},
    ]}))
    bd = profiling.breakdown(profiling.find_traces(tmp)[0], window_s=0.002)
    check(set(bd["classes"]) == {"gemm", "attention", "communication"}, "kernel classes")
    check(abs(bd["classes"]["gemm"]["pct"] - 60) < 1e-6 and abs(bd["gpu_busy_pct"] - 50) < 1e-6, "pct + GPU busy")

    print("unit: taxonomy covers all 11 categories")

    class Ctx:
        model, tp, max_model_len, gpu_mem, weights_gib = "Qwen/Qwen3-30B-A3B", 1, 16384, 0.9, 57.0
        spec_config = eagle_config = w4a16_model = None
    from llmbench.hardware import Hardware
    hw = Hardware(gpus=[dict(name="H100", total_gib=80, cc=9.0, smi_index=None)] * 2, unified=False,
                  mem_total_gib=512, source="fake")
    os.environ["LLMBENCH_VLLM_VERSION"] = "0.31"
    v, _ = vllm_catalog(Ctx, hw)
    pt, _ = pytorch_catalog()
    names = [c.name for c in v + pt if not c.skip]
    cats = {c.category for c in all_comparisons(names, 1)}
    missing = [c for c, _ in CATEGORIES if c not in cats]
    check(not missing, f"every category has comparisons on a 2-GPU MoE box (missing: {missing})")

    print("unit: card tailoring")
    from llmbench import tailor
    from llmbench.configs import Config
    os.environ["LLMBENCH_KV_BYTES_PER_TOKEN"] = "147456"          # Qwen3-4B: 36 layers x 8 KV heads x 128 x 2 x bf16

    class Small:
        model, tp, gpu_mem, weights_gib = "Qwen/Qwen3-4B", 1, 0.79, 7.45
    hw16 = Hardware(gpus=[dict(name="RTX 5070 Ti", total_gib=15.4, cc=12.0, smi_index=None)], unified=False,
                    mem_total_gib=64, source="fake")
    card = tailor.profile(Small, hw16)
    check(card.tier == "small" and card.tight and 20000 < card.kv_tokens_est < 27000, "16 GB card: small tier, ~23k KV tokens")
    spec = Config("spec_draft", "vllm", "component", [], "", args=["--speculative-config",
                  '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 4}'])
    plain = Config("vllm_default", "vllm", "default", [], "")
    tailor.apply_headroom([spec, plain], Small, card, quiet=True)
    frac = float(spec.args[spec.args.index("--gpu-memory-utilization") + 1])
    check(0.70 <= frac <= 0.73 and "--gpu-memory-utilization" not in plain.args,
          "draft config reserves only the post-profiling warmup (~1 GiB), default untouched")
    check(tailor.oom_kind("ValueError: No available memory for the cache blocks") == "starved"
          and tailor.oom_kind("torch.OutOfMemoryError: CUDA out of memory") == "device", "memory failures classified")
    sc = Config("x", "vllm", "component", [], "", args=["--gpu-memory-utilization", "0.62"])
    check(tailor.lower_gpu_mem(sc, 0.78, raise_=True) == 0.66, "cache-starved retry raises the fraction")
    from llmbench.configs import Config
    from llmbench.workloads import Workload as _W
    _plain = Config("x", "vllm", "component", [], "k")
    _spec = Config("s", "vllm", "component", [], "k", args=["--speculative-config", "{}"])
    _p = sampling.Policy(1, 1, 0.05)
    check(sampling.cell_policy(_p, _plain, _W("a", 256, 64, 8, 8)).min_repeats == 2
          and sampling.cell_policy(_p, _plain, _W("b", 256, 64, 2, 8)).min_repeats == 3
          and sampling.cell_policy(_p, _spec, _W("c", 256, 64, 8, 8)).min_repeats == 3,
          "repeat floors: 2 per cell, 3 at c<=2 and for speculative configs")
    kept, dropped = tailor.fit_workloads(build_workloads("standard", 8192, quiet=True), card, 4.0, quiet=True,
                                         drop_grid=True)
    keep_all, none = tailor.fit_workloads(build_workloads("standard", 8192, quiet=True), card, 4.0, quiet=True)
    check(not none and any(w.concurrency == 128 for w in keep_all), "by default every grid shape stays in the plan")
    check(any(w.concurrency == 128 for w in dropped) and any(w.kind == "reference" for w in kept),
          "shapes far beyond KV capacity dropped, reference kept")
    kinds = {w.kind for w in kept}
    check({"prefix", "mixed"} <= kinds, "shared-prefix and mixed workloads are never dropped")
    pfx = next(w for w in kept if w.kind == "prefix")
    check(pfx.concurrency == 32, "shared prefix counted once in KV demand (fits at c=32)")
    mx = next(w for w in kept if w.kind == "mixed")
    check(mx.concurrency < 64 and tailor.kv_demand(mx) <= 4 * card.kv_tokens_est, "mixed concurrency scaled to fit")
    check(tailor.lower_gpu_mem(plain, 0.79) == 0.75 and tailor.lower_gpu_mem(plain, 0.79) == 0.71, "OOM retry steps down")
    del os.environ["LLMBENCH_KV_BYTES_PER_TOKEN"]

    print("unit: context fit for draft-model configs")
    log = "ValueError: To serve at least one request with the model's max seq len (8192), (2.0 GiB KV cache is needed"
    check(tailor.oom_kind(log) == "starved", "context-starved error recognized")
    sd = Config("spec_draft", "vllm", "component", [], "", args=["--speculative-config",
                '{"model": "Qwen/Qwen3-0.6B", "num_speculative_tokens": 4}'])
    wl = build_workloads("standard", 8192, quiet=True)
    small = [w for w in wl if w.kind in ("reference", "text")]
    tailor.fit_context([sd, Config("vllm_default", "vllm", "default", [], "")], lambda c: small, 8192, card, quiet=True)
    check(sd.args[sd.args.index("--max-model-len") + 1] == "2048", "draft config's context fitted to its workloads (2048)")
    check(tailor.shrink_context(sd, 8192, tailor.context_needed(small)) is None, "context never shrinks below what workloads need")
    big = Config("x", "vllm", "component", [], "")
    check(tailor.shrink_context(big, 8192, 2048) == 4096 and tailor.shrink_context(big, 8192, 2048) == 2048
          and tailor.shrink_context(big, 8192, 2048) is None, "starved retry halves the context down to the floor")

    print("unit: sweep stops at the card's limit")
    from llmbench import sweep
    from llmbench.workloads import Workload
    ws = [Workload(f"c{c}", 1024, 256, c, 8) for c in (1, 2, 4, 8, 16, 32, 64, 128)]
    by = {w.name: w for w in ws}
    ok = lambda thr, pre=0: [dict(output_throughput=thr, preemptions=pre)]
    rows = {"c1": ok(90), "c2": ok(170), "c4": ok(320), "c8": ok(500), "c16": ok(800), "c32": ok(835, 21)}
    check(sweep.skip_reason(by["c64"], rows, by) and sweep.skip_reason(by["c128"], rows, by)
          and "saturated" in sweep.skip_reason(by["c64"], rows, by), "vLLM: flat throughput + preemptions -> skip larger")
    rows2 = {"c1": ok(90), "c2": ok(170), "c4": ok(320), "c8": ok(500), "c16": ok(800), "c32": ok(1400, 5)}
    check(sweep.skip_reason(by["c64"], rows2, by) is None, "still scaling -> keep going even with some preemption")
    cb = lambda thr: [dict(output_throughput=thr, preemptions=float("nan"))]      # transformers CB: no counter
    check("saturated" in (sweep.skip_reason(by["c128"], {"c16": cb(560), "c32": cb(640), "c64": cb(654)}, by) or ""),
          "continuous batching without a preemption counter: flat throughput alone -> skip")
    st = lambda thr: [dict(output_throughput=thr, preemptions=float("nan"), batches_measured=4.0)]   # generate()
    check(sweep.skip_reason(by["c4"], {"c1": st(60), "c2": st(29)}, by) is None,
          "static batching: a falling step is the kernel at that batch size, not saturation -> keep going")
    check(sweep.skip_reason(by["c64"], {"c16": cb(400), "c32": cb(640)}, by) is None, "...but not while still scaling")
    tmpd = Path(tempfile.mkdtemp())
    (tmpd / "x__w__r0.row.json").write_text("")
    from llmbench.util import read_row
    check(read_row(tmpd / "x__w__r0.row.json") is None and (tmpd / "corrupt" / "x__w__r0.row.json").exists(),
          "empty row file (power loss) is set aside, not fatal")
    shutil.rmtree(tmpd)
    oom = [dict(bench_rc=1.0, bench_error="OOM: CUDA out of memory", oom_v=sweep.OOM_TAG)]
    rows3 = {"c1": ok(20), "c2": ok(38), "c4": ok(70), "c8": oom}
    check("c=8 ran out of memory" in (sweep.skip_reason(by["c16"], rows3, by) or ""), "PyTorch: OOM at c=8 -> skip c>=16")
    old_oom = [dict(bench_rc=1.0, bench_error="OOM: CUDA out of memory")]          # from before the leak fix
    check(sweep.skip_reason(by["c16"], {"c8": old_oom}, by) is None, "untrusted (pre-fix) OOMs don't stop the sweep")

    print("unit: retry repeats supersede suspect ones")
    import pandas as pd
    from llmbench.results import aggregate
    rd = Path(tempfile.mkdtemp()); (rd / "raw").mkdir()
    import json as _j
    for rep, thr, retry in ((0, 150.0, 0), (1, 600.0, 0), (2, 160.0, 0), (3, 434.0, 1), (4, 422.0, 1), (5, 436.0, 1)):
        (rd / "raw" / f"c__w__r{rep}.row.json").write_text(_j.dumps(dict(
            config="c", workload="w", repeat=rep, output_throughput=thr, bench_rc=0.0, retry=float(retry))))
    aggregate(rd)
    agg = pd.read_csv(rd / "results.csv").iloc[0]
    check(agg["output_throughput"] == 434.0 and agg["n_repeats"] == 3 and agg["superseded_repeats"] == 3
          and agg["cv_output_throughput"] < 0.02, "median/CV come from the 3 consistent retry repeats only")
    for rep, pre in ((0, 0.0), (1, 5.0), (2, 0.0)):
        (rd / "raw" / f"p__w__r{rep}.row.json").write_text(_j.dumps(dict(
            config="p", workload="w", repeat=rep, output_throughput=100.0, bench_rc=0.0, preemptions=pre)))
    aggregate(rd)
    agg = pd.read_csv(rd / "results.csv").set_index("config")
    check(agg.loc["p", "preemptions"] == 0 and agg.loc["p", "max_preemptions"] == 5,
          "max_preemptions keeps a preempted repeat the median hides")
    shutil.rmtree(rd)

    print("unit: anomaly walk")
    import pandas as pd
    run = Path(tempfile.mkdtemp())
    rows = []
    for cfg, thr in (("vllm_default", [1000, 2000, 1200, 3000]), ("enforce_eager", [500, 900, 1700, 2100])):
        for c, t in zip([1, 8, 32, 128], thr):
            rows.append(dict(config=cfg, workload=f"w{c}", workload_label=f"in1/out1/c{c}", kind="grid", input_len=1,
                             output_len=1, prefix_len=0, concurrency=c, status="ok", n_repeats=2, n_failed=0,
                             output_throughput=t, median_ttft_ms=10, median_e2el_ms=100, median_tpot_ms=1,
                             cv_output_throughput=0.2 if (cfg, c) == ("enforce_eager", 8) else 0.01, engine="vllm",
                             completed=8, num_prompts=8, preemptions=0))
    pd.DataFrame(rows).to_csv(run / "results.csv", index=False)
    (run / "summary.json").write_text(json.dumps({"ladders": {}, "server_facts": {}}))
    found = anomalies.detect(run)
    checks = {(f["config"], f["workload"], f["check"]) for f in found}
    check(("vllm_default", "w32", "dip") in checks and ("vllm_default", "w8", "dip") in checks, "dip flags both points")
    check(("enforce_eager", "w8", "noisy") in checks, "noisy repeats flagged")
    plan = anomalies.plan_retries(found, max_pairs=2)
    check(sum(len(w) for w in plan.get("vllm", {}).values()) == 2, "retry budget respected")
    # preempted points: KV demand is c x 2 tokens here; enforce_eager's cache holds 100 tokens
    (run / "summary.json").write_text(json.dumps({
        "ladders": {}, "server_facts": {"vllm_default": {"kv_cache_tokens": 10_000},
                                        "enforce_eager": {"kv_cache_tokens": 100}},
        "workloads": [dict(name=f"w{c}", kind="grid", input_len=1, output_len=1, concurrency=c, num_prompts=8)
                      for c in (1, 8, 32, 128)]}))
    df = pd.read_csv(run / "results.csv")
    df["max_preemptions"] = 3.0                                # one preempted repeat, median still 0
    df.loc[(df["config"] == "vllm_default") & (df["workload"] == "w32"), "status"] = "oom"
    df = pd.concat([df, df[df["workload"] == "w1"].assign(config="gpu_mem_low")])
    df.to_csv(run / "results.csv", index=False)
    pre = {(f["config"], f["workload"]) for f in anomalies.detect(run) if f["check"] == "preempted"}
    check(not pre, "preempted points not flagged without --retry-preempted")
    pre = {(f["config"], f["workload"]): f["action"]
           for f in anomalies.detect(run, preempted=True) if f["check"] == "preempted"}
    retry = {k for k, v in pre.items() if v == "retry"}
    check(retry == {("vllm_default", "w1"), ("vllm_default", "w8"), ("enforce_eager", "w1"), ("enforce_eager", "w8"),
                    ("enforce_eager", "w32")}, "--retry-preempted retries preempted points that fit, not gpu_mem_low")
    check(pre.get(("vllm_default", "w128")) == "report", "no retry at/after a concurrency that OOMed")
    check(pre.get(("enforce_eager", "w128")) == "report", "no retry when KV demand exceeds the cache (256 > 0.9 x 100)")
    # ladder: an enabler step (pt_static) losing to the step before it is expected, a real step is not
    lad = []
    for cfg, thr in (("pt_eager", 100), ("pt_sdpa", 200), ("pt_static", 100), ("pt_compile_nograph", 50)):
        lad.append(dict(config=cfg, workload="w8", workload_label="in1/out1/c8", kind="grid", input_len=1, output_len=1,
                        prefix_len=0, concurrency=8, status="ok", n_repeats=2, n_failed=0, output_throughput=thr,
                        median_ttft_ms=10, median_e2el_ms=100, median_tpot_ms=1, cv_output_throughput=0.01,
                        engine="pytorch", completed=8, num_prompts=8, preemptions=0))
    pd.DataFrame(lad).to_csv(run / "results.csv", index=False)
    (run / "summary.json").write_text(json.dumps({"server_facts": {}, "ladders": {"pytorch_static": [
        dict(config=c, added=c, category="") for c in ("pt_eager", "pt_sdpa", "pt_static", "pt_compile_nograph")]}}))
    why = {f["detail"] for f in anomalies.detect(run) if f["check"] == "ladder"}
    check(why == {"pytorch_static: pt_static 100 -> pt_compile_nograph 50 tok/s"},
          "ladder check skips the pt_static enabler step but still flags real regressions")
    from llmbench.results import _ladder_comparisons
    cmp_ = {(c["off"], c["on"]) for c in _ladder_comparisons(json.loads((run / "summary.json").read_text())["ladders"],
                                                              {r["config"] for r in lad})}
    check(("pt_sdpa", "pt_static") not in cmp_ and ("pt_static", "pt_compile_nograph") in cmp_,
          "enabler step left out of the category comparisons")
    shutil.rmtree(run)
    shutil.rmtree(tmp)

    print("unit: attribution (NOOP / UNVERIFIED / reference choice)")
    from llmbench import attribution as at
    base = {"cfg_cudagraph_mode": "FULL_AND_PIECEWISE", "attention_backend": "FLASH_ATTN attention", "status": "ok",
            "gpu_mem_used": 0.8, "cfg_quantization": "None", "cfg_kv_cache_dtype": "auto"}
    cfgs = [dict(name="vllm_default", engine="vllm", tier="default", args=[]),
            dict(name="attn_fa", engine="vllm", tier="component", args=["--attention-backend", "FLASH_ATTN"],
                 verify=[["attention_backend", "has", "flash", "fa"]]),
            dict(name="bs32", engine="vllm", tier="component", args=["--block-size", "32"]),
            dict(name="bs64", engine="vllm", tier="component", args=["--block-size", "64"]),
            dict(name="pw", engine="vllm", tier="component", args=["--compilation-config", "{}"], verify=[["x"]]),
            dict(name="o1", engine="vllm", tier="component", args=["-O1"])]
    facts = {c["name"]: dict(base) for c in cfgs}
    facts["attn_fa"]["attention_backend"] = "FLASH_ATTN"            # same backend, other log line
    facts["pw"]["cfg_cudagraph_mode"] = facts["o1"]["cfg_cudagraph_mode"] = "PIECEWISE"
    pairs = at.config_pairs({"configs": cfgs, "server_facts": facts})
    st = lambda a, b: at.comparison_status(a, b, pairs)[0]  # noqa: E731
    check(st("vllm_default", "attn_fa") == "NOOP", "flag that resolves to the default's state is NOOP")
    check(st("vllm_default", "bs32") == "UNVERIFIED" and st("bs32", "bs64") == "UNVERIFIED",
          "unreadable flag is UNVERIFIED, and differing values of it are not NOOP")
    check(st("o1", "vllm_default") == "NOOP" and st("vllm_default", "pw") == "verified",
          "a config equal to another (verified) config's state is NOOP against third configs")
    df = pd.DataFrame([dict(config=c, workload=f"w{k}", workload_label=f"in1/out1/c{k}", kind="grid", status="ok",
                            engine="vllm", input_len=1, output_len=1, concurrency=k,
                            max_preemptions=(3.0 if k == 32 and c != "fp8" else 0.0))
                       for c in ("vllm_default", "bs32", "fp8") for k in (8, 16, 32)])
    facts["fp8"] = dict(base, cfg_quantization="fp8")
    ref = at.choose_reference(df, {"configs": cfgs + [dict(name="fp8", engine="vllm", tier="component", args=[])],
                                   "server_facts": facts, "reference": [1, 1, 32], "reference_label": "in1/out1/c32"})
    check(ref["label"] == "in1/out1/c16", "reference = largest workload with no bf16 preemptions (FP8 ignored)")


def e2e() -> None:
    print("e2e: fake vLLM + synthetic PyTorch, injected anomalies")
    out = Path(tempfile.mkdtemp(prefix="llmbench_e2e_"))
    env = dict(os.environ, PATH=f"{ROOT / 'tests' / 'fake_vllm'}{os.pathsep}{os.environ['PATH']}",
               LLMBENCH_ROOT=str(ROOT), LLMBENCH_FAKE_TORCH="1",
               LLMBENCH_FAKE_HW='{"name": "NVIDIA H100 80GB HBM3", "gib": 80, "n": 1, "cc": 9.0, "no_smi": true}',
               FAKE_VLLM_SLOW="--block-size", FAKE_VLLM_REJECT="--no-enable-chunked-prefill",
               LLMBENCH_FAKE_FAIL="pt_cb:mixed", PYTHONPATH=str(ROOT), FAKE_VLLM_STARVE_BELOW="0.90",
               LLMBENCH_QUALITY_N="8", LLMBENCH_FAKE_GSM="1")
    env.pop("LLMBENCH_VLLM_VERSION", None)
    cmd = [sys.executable, "-m", "llmbench", "run", "--preset", "check", "--min-repeats", "2", "--max-repeats", "4",
           "--retry-rounds", "1", "--profile", "--out", str(out), "--port", "18099", "--settle-s", "0",
           "--startup-timeout", "30", "--no-plots", "--configs",
           "vllm_default,vllm_minimal,vllm_lad_prefix,vllm_optimized,block_size_32,no_prefix_cache,enforce_eager,"
           "vllm_static_waves,spec_ngram,spec_draft,pt_eager,pt_static,pt_cb,pt_compile,pt_cb_noprefix"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    log = r.stdout + r.stderr
    (out / "e2e.log").write_text(log)
    check(r.returncode == 0, f"run exits 0 (log: {out / 'e2e.log'})")
    runs = [d for d in out.iterdir() if d.is_dir()]
    check(len(runs) == 1, "one run directory")
    if not runs:
        return
    rd = runs[0]
    import pandas as pd
    for f in ("results_long.csv", "optimizations.csv", "category_summary.csv", "headline.csv", "ladder.csv",
              "kernel_breakdown.csv", "anomalies.csv", "report.md", "dashboard.html"):
        check((rd / f).exists() and (rd / f).stat().st_size > 50, f"{f} written")
    check("[rebuild] vllm_minimal" in log, "composite rebuilt after a rejected flag")
    sd = s_ = json.loads((rd / "summary.json").read_text())["server_facts"].get("spec_draft", {})
    check(sd.get("status") == "ok" and sd.get("oom_retries"), "cache-starved spec config recovered by raising its fraction")
    s = json.loads((rd / "summary.json").read_text())
    vm = next(c for c in s["configs"] if c["name"] == "vllm_minimal")
    check("mnbt_max_model_len" in vm["components"] and "rebuilt" in vm["note"], "vllm_minimal uses the fallback component")
    an = pd.read_csv(rd / "anomalies.csv")
    got = set(zip(an["config"], an["check"]))
    check(("pt_cb", "partial") in got, "failed repeat flagged as partial")
    check(an[(an["config"] == "pt_cb")]["outcome"].eq("resolved").all(), "pt_cb retry resolved it")
    res = pd.read_csv(rd / "results.csv")
    # adaptive rule: a workload whose first two repeats differ by > 5% gets more (the stub's noise is
    # random, so check the rule itself rather than assume a particular draw was noisy)
    import statistics
    allr = pd.read_csv(rd / "results_all.csv")
    ok_rule = True
    for _, g in allr[(allr["config"] == "block_size_32") & (allr["status"] == "ok")].groupby("workload"):
        thr = list(g.sort_values("repeat")["output_throughput"])
        floor = 3 if 0 < g["concurrency"].iloc[0] <= 2 else 2       # sampling.cell_policy floors
        ok_rule &= len(thr) >= floor
        if len(thr) >= floor:
            spread = statistics.stdev(thr[:floor]) / statistics.fmean(thr[:floor])
            ok_rule &= (len(thr) > floor) == (spread > 0.05) or len(thr) >= 4
    check(ok_rule, "adaptive repeats follow the CV rule on a noisy config")
    check((rd / "raw" / "retired").exists(), "failed repeats retired, not deleted")
    long = pd.read_csv(rd / "results_long.csv")
    check({"engine", "tier", "categories", "metric", "value", "unit"} <= set(long.columns), "long CSV has labels")
    cs = pd.read_csv(rd / "category_summary.csv")
    for cat in ("prefix_caching", "continuous_batching", "speculative_decoding", "cuda_graphs", "paged_attention"):
        check(cat in set(cs["category"]), f"category_summary has {cat}")
    sp = cs[cs["comparison"] == "no_prefix_cache -> vllm_default"]
    check(len(sp) == 1 and sp["ttft_x_focus"].iloc[0] > 1.2, "prefix caching cuts TTFT on the shared-prefix workload")
    kb = pd.read_csv(rd / "kernel_breakdown.csv")
    check(set(kb["kernel_class"]) >= {"gemm", "attention"}, "kernel breakdown classified")
    dash = (rd / "dashboard.html").read_text() if (rd / "dashboard.html").exists() else ""
    check("/*__DATA__*/null" not in dash and '"views"' in dash and '"points"' in dash, "dashboard has its data embedded")
    # rebuild from raw files
    r2 = subprocess.run([sys.executable, "-m", "llmbench", "report", rd.name, "--out", str(out), "--no-plots"],
                        cwd=ROOT, env=env, capture_output=True, text=True)
    check(r2.returncode == 0, "report rebuilds from raw/")
    check((rd / "engine_matrix.csv").exists(), "engine_matrix.csv written")
    check('"matrix"' in dash, "dashboard carries the 2x2 matrix")
    r3 = subprocess.run([sys.executable, "-m", "llmbench", "report", rd.name, "--out", str(out)],
                        cwd=ROOT, env=env, capture_output=True, text=True)
    pngs = {p.name for p in (rd / "plots").glob("*.png")} if (rd / "plots").exists() else set()
    check(r3.returncode == 0 and "skipped" not in r3.stdout and "frontier_vllm.png" in pngs
          and "frontier_vllm_first_vs_last.png" in pngs and "stages_vllm.png" in pngs,
          f"static images written (got {sorted(pngs)}; {r3.stdout[-300:]})")
    if not FAILS:
        shutil.rmtree(out)


def unit_arch() -> None:
    print("unit: architecture-dependent choices (sm_86 vs sm_120)")
    from llmbench.checklist import _fusion
    from llmbench.hardware import arch_choices, vllm_quant_label
    from llmbench.torch_worker import pt_quant_name
    a86, a120 = arch_choices(8.6), arch_choices(12.0)
    check(not a86["fp8_compute"] and "Marlin" in a86["vllm_fp8_expected"] and "NOOP" in a86["fp8_nofuse"],
          "sm_86: FP8 is weight-only (Marlin), fp8_nofuse NOOP")
    check(a120["fp8_compute"] and a120["vllm_fp8_expected"] == "FP8 W8A8" and a120["fusion_probe"],
          "sm_120: FP8 W8A8, fusion probe on")
    check(pt_quant_name("fp8", 12.0) == "Float8DynamicActivationFloat8WeightConfig"
          and pt_quant_name("fp8", 8.9) == "Float8DynamicActivationFloat8WeightConfig", "pt_optimized: torchao FP8 on sm_89+")
    check(pt_quant_name("fp8", 8.6) == "Int8DynamicActivationInt8WeightConfig" and pt_quant_name("int4", 12.0)
          == "Int4WeightOnlyConfig", "pt_optimized: int8 W8A8 below sm_89; int4 stays int4")
    check(vllm_quant_label(dict(linear_kernel="MarlinFP8ScaledMMLinearKernel", cfg_quantization="fp8"))
          == "FP8 weight-only (Marlin, W8A16)", "Marlin kernel labeled weight-only")
    check(vllm_quant_label(dict(linear_kernel="CutlassFP8ScaledMMLinearKernel", cfg_quantization="fp8",
                                cfg_kv_cache_dtype="fp8", attention_backend="FLASHINFER"))
          == "FP8 W8A8 (Cutlass) + FP8 KV cache (FLASHINFER)", "Cutlass kernel labeled W8A8, FP8 KV with its backend")
    ok, why = _fusion(dict(quant_path="FP8 weight-only (Marlin, W8A16)"), {})
    check(ok is False and "nothing to fuse" in why, "fp8_nofuse evidence: weight-only path -> NOOP")
    ok, _ = _fusion(dict(quant_path="FP8 W8A8 (Cutlass)", fusion_quant_matches=0),
                    {"fp8_online": dict(fusion_quant_matches=108)})
    check(ok is True, "fp8_nofuse evidence: W8A8 with matches only when fusion is on -> verified")
    ok, _ = _fusion(dict(quant_path="FP8 W8A8 (Cutlass)", fusion_quant_matches=0),
                    {"fp8_online": dict(fusion_quant_matches=0)})
    check(ok is False, "fp8_nofuse evidence: W8A8 but no matches either way -> NOOP")
    from llmbench.attribution import FLOOR_MIN
    check(FLOOR_MIN["output_throughput"] >= 0.03, "throughput floor never below 3%")
    from llmbench.quality import paired_acc_ci, sign_test_p
    d, lo, hi = paired_acc_ci(40, 10, 1315)
    check(d < 0 and hi < 0 and sign_test_p(40, 10) < 0.05, "paired CI and sign test flag a real drop")
    d, lo, hi = paired_acc_ci(10, 5, 1315)
    check(lo < 0 < hi and sign_test_p(10, 5) > 0.05, "...and not a noise-sized one")
    from llmbench.quality import paired_ppl_ci
    import random as _r
    rng = _r.Random(1)
    base = [(rng.uniform(50, 400), n) for n in (rng.randint(40, 400) for _ in range(300))]
    cfg_ = [(s * (1.02 + rng.gauss(0, 0.01)) * (1.5 if n > 300 else 1.0), n) for s, n in base]
    p, lo, hi = paired_ppl_ci(cfg_, base)
    import math as _m
    corpus = (_m.exp(sum(s for s, _ in cfg_) / sum(n for _, n in cfg_) - sum(s for s, _ in base) / sum(n for _, n in base)) - 1) * 100
    check(lo <= p <= hi and abs(p - corpus) < 1e-6, "perplexity CI brackets the corpus perplexity ratio (token-weighted)")
    check(a86["pt_quant_candidates"] == ["Int8DynamicActivationInt8WeightConfig", "Int8WeightOnlyConfig"]
          and a120["pt_quant_candidates"][0] == "Float8DynamicActivationFloat8WeightConfig",
          "pt quant candidates: arch first choice, int8 weight-only fallback")


def e2e_sm120() -> None:
    print("e2e: fake RTX 5070 Ti (sm_120): FP8 W8A8 labels, fusion probe, torchao FP8, backend twins, drift, capacity")
    out = Path(tempfile.mkdtemp(prefix="llmbench_sm120_"))
    env = dict(os.environ, PATH=f"{ROOT / 'tests' / 'fake_vllm'}{os.pathsep}{os.environ['PATH']}",
               LLMBENCH_ROOT=str(ROOT), LLMBENCH_FAKE_TORCH="1", PYTHONPATH=str(ROOT),
               LLMBENCH_FAKE_HW='{"name": "NVIDIA GeForce RTX 5070 Ti", "gib": 16, "n": 1, "cc": 12.0, "no_smi": true}',
               LLMBENCH_QUALITY_N="12", LLMBENCH_FAKE_GSM="1")
    env.pop("LLMBENCH_VLLM_VERSION", None)
    cmd = [sys.executable, "-m", "llmbench", "check", "--out", str(out), "--port", "18098", "--settle-s", "0",
           "--startup-timeout", "30", "--no-plots", "--drift-every", "3", "--capacity-runs", "--kv-pool-tokens", "120000", "--configs",
           "vllm_default,fp8_online,fp8_nofuse,kv_fp8,attn_flashinfer,vllm_lad_fp8,vllm_optimized,"
           "pt_eager,pt_compile,pt_optimized"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    log = r.stdout + r.stderr
    (out / "sm120.log").write_text(log)
    check(r.returncode == 0, f"check exits 0 (log: {out / 'sm120.log'})")
    runs = [d for d in out.iterdir() if d.is_dir()]
    if not runs:
        return
    rd = runs[0]
    import pandas as pd
    s = json.loads((rd / "summary.json").read_text())
    f = s["server_facts"]
    ar = s.get("arch") or {}
    check(ar.get("compute_capability") == 12.0 and ar.get("fp8_compute") and
          ar.get("pt_quant") == "Float8DynamicActivationFloat8WeightConfig", "summary.json records the sm_120 choices")
    check("W8A8" in str(f.get("fp8_online", {}).get("quant_path")) and "W8A8" in str(f.get("vllm_optimized", {}).get("quant_path")),
          f"FP8 labeled W8A8 (got {f.get('fp8_online', {}).get('quant_path')})")
    check(f.get("fp8_online", {}).get("fusion_quant_matches", 0) > 0 and f.get("fp8_nofuse", {}).get("fusion_quant_matches") == 0,
          "fp8_nofuse probe ran: matches with the passes, none without")
    an = json.loads((rd / "analysis.json").read_text())
    check((an.get("evidence") or {}).get("fp8_nofuse", [None])[0] is True
          and "fp8_nofuse" not in an["pairs"]["noop_configs"], "fp8_nofuse is verified, not NOOP, on sm_120")
    check(f.get("pt_optimized", {}).get("quant_config") == "Float8DynamicActivationFloat8WeightConfig",
          "pt_optimized selects torchao FP8")
    check(bool(an.get("pt_optimized_rule")), "pt_optimized c>=2 rule evaluated")
    from llmbench.vllm_runner import backend_of
    tw = {(t["off"], t["on"]): t for t in s.get("backend_twins", [])}
    check(backend_of(f.get("kv_fp8")) == "FLASHINFER"
          and tw.get(("vllm_default", "kv_fp8"), {}).get("twin") == "attn_flashinfer",
          "kv_fp8 switches to FLASHINFER and pairs with attn_flashinfer")
    check(tw.get(("vllm_lad_fp8", "vllm_optimized"), {}).get("twin") == "vllm_lad_fp8@flashinfer"
          and f.get("vllm_lad_fp8@flashinfer", {}).get("status") == "ok"
          and backend_of(f.get("vllm_lad_fp8@flashinfer")) == "FLASHINFER",
          "ladder step FP8 weights -> FP8 KV gets a measured same-backend twin")
    opt = pd.read_csv(rd / "optimizations.csv")
    comps = set(opt["comparison"])
    check({"vllm_lad_fp8 -> vllm_lad_fp8@flashinfer", "vllm_lad_fp8@flashinfer -> vllm_optimized",
           "attn_flashinfer -> kv_fp8"} <= comps, "backend-switching comparisons split into +backend and +knob")
    sw = opt[opt["comparison"] == "vllm_default -> kv_fp8"]
    check(len(sw) and not sw["attributable"].any(), "the cross-backend comparison itself is not attributed")
    lad = pd.read_csv(rd / "ladder.csv")
    check("vllm_lad_fp8@flashinfer" in set(lad["config"]), "ladder carries the backend step")
    q = pd.read_csv(rd / "quality.csv")
    kq = q[q["config"] == "kv_fp8"]
    check(len(kq) and kq["same_backend_base"].iloc[0] == "attn_flashinfer" and kq["flag_vs"].iloc[0] == "attn_flashinfer",
          "kv_fp8 quality gated against bf16 on the same backend")
    check(kq["sb_ppl_source"].astype(str).str.contains("chunked").any(), "FP8-KV perplexity from chunked prefill")
    check(len(s.get("drift") or []) >= 2 and all(p.get("n") for p in s["drift"]), "drift probes ran")
    check(bool(s.get("capacity_runs", {}).get("vllm_default")) and (rd / "capacity.csv").exists(),
          "capacity runs at the natural pool, reported apart")
    res = pd.read_csv(rd / "results.csv")
    check(not res["config"].astype(str).str.contains("drift|capacity").any()
          and len(res[res["config"] == "vllm_default"]) == len(set(res[res["config"] == "vllm_default"]["workload"])),
          "drift and capacity rows never enter results.csv")
    gate = (rd / "gate.md").read_text() if (rd / "gate.md").exists() else ""
    check("| PASS | vLLM FP8 labeled by the path taken" in gate and "| PASS | fp8_nofuse probe ran" in gate
          and "| PASS | every backend-switching comparison" in gate and "| PASS | drift re-measure exercised" in gate,
          "handoff gate prints PASS lines for the sm_120 items")
    rep_ = (rd / "report.md").read_text()
    check("Architecture-dependent choices" in rep_ and "compute capability **12.0**" in rep_, "report header has the arch")
    if not FAILS:
        shutil.rmtree(out)


if __name__ == "__main__":
    unit()
    unit_arch()
    if sys.argv[1:] != ["unit"]:
        e2e_sm120()
        e2e()
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
