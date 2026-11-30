import json, hashlib, os, shutil, sys

EVAL = "/home/yixiongh/geak/refactor/exp/musespark_tp4_c4_1127/geak/e2e_Muse-Spark-Open-816B-A42B-Quark-MXFP4_20261129T021115371971_11ab7023Z"
CKPT_DIR = os.path.join(EVAL, "overlay", "candidate_decode_unified_attention_c0_kf_attn_stage_fold")
ASSETS_DIR = os.path.join(CKPT_DIR, "checkpoint_assets")
TARGET = os.path.join(CKPT_DIR, "e2e_validation.json")

TEAM = os.path.join(EVAL, "kernels/_exp/team_kf_attn_stage_fold_20261129_135300_443047_18664/kf_attn_stage_fold")

# (source_abs, rel_path_under_checkpoint_assets, role)
ASSET_SPECS = [
    (os.path.join(EVAL, "bench_e2e.sh"),
     "bench_e2e.sh",
     "e2e bench / server-launch script (shared replay harness)"),
    (os.path.join(EVAL, "overlay/cand_decode_unified_attention/integrate_result.json"),
     "overlay/cand_decode_unified_attention/integrate_result.json",
     "integrator engagement-probe result (engagement_hits=0, static control-flow proof against installed RadixAttention; isolated 1.2605x against UT _AttnCore stub)"),
    (os.path.join(EVAL, "kernel_fusion/handback/kf_attn_stage_fold/kernel_src/seam.py"),
     "candidate/seam.py",
     "candidate fused seam under test (_prologue_fold_applicable guard requires 8 self.attn handles absent on live RadixAttention; dead fast path)"),
    (os.path.join(TEAM, "final_patch.diff"),
     "candidate/final_patch.diff",
     "candidate patch (fused _fused_qk_norm_rope_cache_kernel prologue fold); content source for candidate_digest"),
    (os.path.join(EVAL, "tasks/kf_attn_stage_fold/meta.json"),
     "candidate/meta.json",
     "task contract manifest (live_seam_callable MuseSpark1xAttention.forward, candidate_bind_live rebind); config source for candidate_digest"),
    (os.path.join(EVAL, "tasks/kf_attn_stage_fold/_cand_overlay/_overlay_manifest.json"),
     "candidate/_overlay_manifest.json",
     "candidate_bind overlay manifest (UT rebind kf_region_dispatch:region_forward)"),
]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

# --- materialize checkpoint_assets ---
if os.path.isdir(ASSETS_DIR):
    shutil.rmtree(ASSETS_DIR)
os.makedirs(ASSETS_DIR, exist_ok=True)

checkpoint_assets = []
for src, rel, role in ASSET_SPECS:
    if not os.path.isfile(src):
        print("MISSING ASSET:", src, file=sys.stderr)
        sys.exit(2)
    dst = os.path.join(ASSETS_DIR, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    checkpoint_assets.append({
        "path": os.path.join("checkpoint_assets", rel),
        "source": src,
        "sha256": sha256_file(dst),
        "bytes": os.path.getsize(dst),
        "role": role,
    })

# --- build checkpoint from the computed intent (verbatim), filling the open slots ---
ckpt = {
    "schema_version": 2,
    "checkpoint_type": "e2e_validation",
    "committed": False,
    "eval_dir": EVAL,
    "phase": "Overlay",
    "validation_level": "integrator",
    "gate": "rejected",
    "validation_status": "incomplete",
    "integration_result": {
        "short_name": "decode_unified_attention",
        "provenance_ok": True,
        "isolated_speedup": 1.2605,
        "pct_gpu_time": 11.9738,
        "gate": "rejected",
        "reason": "no_engagement / no_rebind_seam — the fused _fused_qk_norm_rope_cache_kernel is dead code on the live serving path. The candidate seam's fast path is gated by _prologue_fold_applicable(self), which requires self.attn to expose k_cache,v_cache,slot_mapping,ks,vs,seqlen,window,block_table. Verified this retry against the INSTALLED sglang source (not inferred, not blocked by GPU contention): MuseSpark1xAttention sets self.attn = RadixAttention(...); RadixAttention sets NONE of those 8 handles anywhere in the class and its forward receives KV via forward_batch, never exposing them on the layer. So the guard returns False on every live call and MuseSpark1xAttention.forward falls to the verbatim stock 3-launch chain; engagement_hits=0 by construction. Cheap engagement pre-gate per role requirement 2: REJECT before the (expensive) throughput A/B — it is moot because the candidate leg would execute byte-identical code to the reference on the live path, and the serving set GPU=0,1,2,3 is foreign-saturated (~286/309GB per GPU) so a live server probe was also impossible. The 1.2605x isolated win is real but was measured against the UT _AttnCore stub that exposes the handles; the authored live activation contract is structurally unsatisfiable on the real RadixAttention. Carry previous config unchanged.",
        "ab_complete": True,
        "output_parity": "not_run",
        "parity_kind": "none",
        "e2e_throughput_tok_s": 106.096,
        "e2e_delta_pct": 0,
        "accepted_overlay": "",
        "measurement_evidence": {
            "measurement_id": "",
            "candidate_digest": "c885073835457c2c621bebd688816d9ed9fb05ad8cdb9c63930d0dea8e1c86a3",
            "reference_digest": "aaa79a3c5c959832bec7341b379406bd3076a7a6478b932e2f34590a99617c40",
            "workload_digest": "b509e407b187b036d77c7c16b16ebf4c63996285f66a8dc09904867c2b8780ad",
            "protocol_digest": "",
            "ref_summary": "",
            "cand_summary": "",
            "ref_replicas": 0,
            "cand_replicas": 0,
            "fresh_pair": False,
            "configs_matched": False,
            "workload_matched": False,
            "note": "No throughput A/B run: rejected at the cheap engagement pre-gate (fused kernel structurally cannot activate on live RadixAttention). Digests derived from patch+config content for provenance only.",
        },
    },
    "baseline_throughput_tok_s": 0,
    "final_throughput_tok_s": 106.096,
    "throughput_speedup": 0,
    "baseline_config": {"flags": "", "env": ""},
    "accepted_config": {"flags": "", "env": ""},
    "accepted_kernels": [],
    "accepted_heads": [],
    "final_patch": [],
    "final_overlay": {"path": ""},
    "final_launch_script": {"path": os.path.join(EVAL, "bench_e2e.sh")},
    "bench_script": {"path": os.path.join(EVAL, "bench_e2e.sh")},
    "measurement": {
        "measurement_mode": "warm_server",
        "metric_basis": "aggregate_output_tok_s",
        "legs": [],
        "workload": {
            "isl": 1024,
            "osl": 1024,
            "conc": 4,
            "shape_provenance": "agentx_pending_baseline",
            "kind": "agentx_trace_replay",
            "spec": {
                "kind": "agentx_trace_replay",
                "scenario": "agentx",
                "corpus": "semianalysis_cc_traces_weka_062126_256k",
                "canonical_corpus": "semianalysis_cc_traces_weka_062126_256k",
                "num_entries": 393,
                "duration_s": 3600,
                "concurrency": 4,
                "metric_basis": "p90_intvty_inferencex",
                "warmup_requests_per_lane": 10,
                "warmup_grace_period_s": 1800,
                "failed_request_threshold": 0.1,
                "aiperf_bin": "/home/yixiongh/geak/refactor/exp/musespark_tp4_c4_1127/runtime/agentx/venv/bin/aiperf",
            },
        },
        "source_artifact": os.path.join(EVAL, "overlay"),
        "acceptance": {"gain_exceeds_noise": False, "correctness_passed": True},
    },
    "stack": {"kernel_slots": []},
    "replay": {
        "asset_paths": [os.path.join(EVAL, "bench_e2e.sh")],
        "commands": [],
        "note": "No replay commands recorded: candidate rejected at the cheap engagement pre-gate before any throughput leg ran. Engagement was determined by installed-source static control-flow analysis of the candidate fused seam (_prologue_fold_applicable) against sglang RadixAttention. Snapshotted reproduction assets (bench harness, engagement-probe result, candidate fused seam, patch, contract manifest, overlay manifest) are listed under integrity.checkpoint_assets.",
    },
    "integrity": {"checkpoint_assets": checkpoint_assets},
}

def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

# checkpoint_sha256 computed over canonical JSON EXCLUDING that field
digest = hashlib.sha256(canon(ckpt).encode("ascii")).hexdigest()
ckpt["checkpoint_sha256"] = digest
payload = canon(ckpt).encode("ascii")

# atomic write: temp -> fsync -> os.replace -> fsync parent dir
tmp = TARGET + ".tmp"
fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
try:
    os.write(fd, payload)
    os.fsync(fd)
finally:
    os.close(fd)
os.replace(tmp, TARGET)
dfd = os.open(CKPT_DIR, os.O_RDONLY)
try:
    os.fsync(dfd)
finally:
    os.close(dfd)

print(json.dumps({"written": True, "path": TARGET, "checkpoint_sha256": digest,
                  "n_assets": len(checkpoint_assets)}))
