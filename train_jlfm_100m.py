%%writefile /kaggle/working/train_jlfm_100m.py
import os

# Prevent Rust tokenizer rayon threads from contending with PyTorch/DDP
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import sys
import math
import time
import json
import queue
import shutil
import signal
import random
import hashlib
import threading
import subprocess
import contextlib
import unicodedata
from datetime import timedelta
from dataclasses import dataclass, asdict, fields
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download, get_token

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    HAS_SDPA_CTX = True
except Exception:
    HAS_SDPA_CTX = False


# ==========================================
# 0. Stage Selector & Hugging Face Credentials
#    NOTE: Store your write token in Kaggle Secrets as "HF_TOKEN" instead of hardcoding.
#          Keep your Kaggle notebook PRIVATE if a real token is ever pasted here.
# ==========================================
TRAINING_STAGE = "stage1_1k"   # "stage1_1k" (resume now) | "stage2_4k" | "stage2_8k" | "stage2_16k" | "stage2_32k"

HF_TOKEN = "hf_YOUR_WRITE_TOKEN_HERE"
HF_REPO_ID = "VenkataRamanaKurumallajaddangi/jlfm-100m-base"
_PLACEHOLDER_TOKEN = "hf_YOUR_WRITE_TOKEN_HERE"
AUTO_LAUNCH_DDP = True


# ==========================================
# 1. JLFM-100M Configuration (106.61M Params)
# ==========================================
DEFAULT_CKPT_DIR = (
    "/kaggle/working/jlfm_100m_ckpts"
    if os.path.isdir("/kaggle/working")
    else "jlfm_100m_ckpts"
)

# Original 4 prompts kept intact for apples-to-apples samples.jsonl history,
# plus 1 non-docstring body prompt to track actual Python logic.
EVAL_PROMPTS: List[Tuple[str, str]] = [
    ("English",  "<|en|>\nThe future of artificial intelligence"),
    ("Telugu",   "<|te|>\nభారతదేశంలో తెలుగు భాష"),
    ("Hindi",    "<|hi|>\nभारत में विज्ञान और तकनीक"),
    ("Code",     "<|code|>\ndef merge_sort(arr):\n"),
    ("CodeBody", "<|code|>\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, n):\n        "),
]

# Presets keep Global Eff Batch = 65,536 tok/step on 2x T4.
# Stage-2 presets automatically write to a NEW repo & local folder so Stage-1 stays untouched.
STAGE_PRESETS: Dict[str, dict] = {
    "stage1_1k": {},
    "stage2_4k": {
        "hf_repo_id": "VenkataRamanaKurumallajaddangi/jlfm-100m-4k",
        "source_repo_id": HF_REPO_ID,
        "source_ckpt_file": "jlfm_100m_best.pt",
        "max_seq_len": 4096,
        "orig_max_seq_len": 1024,
        "rope_mode": "yarn",
        "batch_size": 2,
        "global_grad_accum_steps": 8,
        "use_grad_checkpoint": False,
        "chunk_ce_size": 1024,
        "max_steps": 2500,
        "warmup_steps": 125,
        "learning_rate": 1.0e-4,
        "weight_decay": 0.05,
        "min_doc_tokens_long_ctx": 2048,
        "val_seqs_per_domain": 8,
        "eval_every": 250,
        "save_every": 250,
        "hf_upload_every": 500,
        "hf_squash_every": 1500,
        "stream_seed": 20261230,
    },
    "stage2_8k": {
        "hf_repo_id": "VenkataRamanaKurumallajaddangi/jlfm-100m-8k",
        "source_repo_id": HF_REPO_ID,
        "source_ckpt_file": "jlfm_100m_best.pt",
        "max_seq_len": 8192,
        "orig_max_seq_len": 1024,
        "rope_mode": "yarn",
        "batch_size": 1,
        "global_grad_accum_steps": 8,
        "use_grad_checkpoint": False,
        "chunk_ce_size": 1024,
        "max_steps": 2500,
        "warmup_steps": 125,
        "learning_rate": 1.0e-4,
        "weight_decay": 0.05,
        "min_doc_tokens_long_ctx": 2048,
        "val_seqs_per_domain": 4,
        "eval_every": 250,
        "save_every": 250,
        "hf_upload_every": 500,
        "hf_squash_every": 1500,
        "stream_seed": 20261231,
    },
    "stage2_16k": {
        "hf_repo_id": "VenkataRamanaKurumallajaddangi/jlfm-100m-16k",
        "source_repo_id": HF_REPO_ID,
        "source_ckpt_file": "jlfm_100m_best.pt",
        "max_seq_len": 16384,
        "orig_max_seq_len": 1024,
        "rope_mode": "yarn",
        "batch_size": 1,
        "global_grad_accum_steps": 4,
        "use_grad_checkpoint": True,
        "chunk_ce_size": 1024,
        "max_steps": 2000,
        "warmup_steps": 100,
        "learning_rate": 7.5e-5,
        "weight_decay": 0.05,
        "min_doc_tokens_long_ctx": 4096,
        "val_seqs_per_domain": 2,
        "eval_every": 250,
        "save_every": 250,
        "hf_upload_every": 500,
        "hf_squash_every": 1500,
        "stream_seed": 20261232,
    },
    "stage2_32k": {
        "hf_repo_id": "VenkataRamanaKurumallajaddangi/jlfm-100m-32k",
        "source_repo_id": HF_REPO_ID,
        "source_ckpt_file": "jlfm_100m_best.pt",
        "max_seq_len": 32768,
        "orig_max_seq_len": 1024,
        "rope_mode": "yarn",          # Or switch to "abf" + rope_theta=1_000_000.0
        "batch_size": 1,
        "global_grad_accum_steps": 2,
        "use_grad_checkpoint": True,
        "chunk_ce_size": 1024,
        "max_steps": 2000,
        "warmup_steps": 100,
        "learning_rate": 5.0e-5,
        "weight_decay": 0.05,
        "min_doc_tokens_long_ctx": 4096,
        "val_seqs_per_domain": 2,
        "eval_every": 250,
        "save_every": 250,
        "hf_upload_every": 500,
        "hf_squash_every": 1500,
        "stream_seed": 20261233,
    },
}


@dataclass
class JLFMConfig:
    # Stage tracking (metadata only; model parameter keys stay identical across stages)
    stage_name: str = "stage1_1k"
    source_repo_id: str = ""                      # Stage-2 init repo (empty for Stage-1)
    source_ckpt_file: str = "jlfm_100m_best.pt"

    # Model architecture (exact match to existing JLFM-100M checkpoints)
    vocab_size: int = 32768
    d_model: int = 768
    num_layers: int = 12                          # 8 ShortConv + 4 GQA (33.3% attention)
    attn_layers: Tuple[int, ...] = (2, 5, 8, 11)  # 1-indexed; ShortConv at final layer
    num_heads: int = 12                           # head_dim = 64
    num_kv_heads: int = 3                         # 4x KV cache savings
    conv_kernel_size: int = 3
    max_seq_len: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0
    use_grad_checkpoint: bool = False             # Set True for 16K/32K on 16GB T4

    # Long-context RoPE / memory controls (no-op defaults in Stage 1)
    orig_max_seq_len: int = 1024
    rope_mode: str = "standard"                   # "standard" | "yarn" | "abf"
    yarn_alpha: float = 1.0
    yarn_beta: float = 32.0
    yarn_mscale: float = 1.0                      # Auto-set when rope_mode == "yarn"
    chunk_ce_size: int = 0                        # 0 = full CE (fast at 1K); 1024 for 4K–32K
    use_efficient_sdpa: bool = True               # EFFICIENT_ATTENTION + MATH fallback on T4

    # Tokenizer
    tokenizer_repo: str = "VenkataRamanaKurumallajaddangi/jlfm-32k-tokenizer"

    # Training hyperparameters (global batch = 65,536 tokens/step)
    batch_size: int = 8
    global_grad_accum_steps: int = 8
    prefetch_batches: int = 16
    max_steps: int = 32000
    warmup_steps: int = 600
    learning_rate: float = 5e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    use_compile: bool = False                     # Leave False on T4
    seed: int = 42

    # Streaming shuffle & resume safety (fixes repeated shard 0 & slow skip stalls)
    stream_seed: int = 20261222                   # New seed -> escapes Session 1/2 unshuffled shards
    shuffle_buffer_size: int = 2000               # 2000 starts fast (~150MB RAM/rank); 0 = sequential
    use_native_shard: bool = True                 # ds.shard(world, rank) -> ~2x less download/CPU
    reset_stream_on_seed_change: bool = True      # Resets old unshuffled offsets when stream_seed changes
    reshuffle_on_resume: bool = True              # Avoids slow buffered ds.skip() on future resumes
    max_buffered_skip: int = 2000                 # Rotate epoch instead of stalling on large buffered skip
    exclude_val_hashes: bool = True               # Prevents val_cache docs leaking into shuffled training

    # Optional long-document bias (Stage 2 only; 0 = disabled in Stage 1)
    min_doc_tokens_long_ctx: int = 0
    short_replay_prob: float = 0.25
    max_long_doc_skips: int = 60

    # Data mix (sums to 1.0)
    en_weight: float = 0.35
    te_weight: float = 0.30
    hi_weight: float = 0.20
    code_weight: float = 0.15
    require_permissive_code: bool = True
    use_wikipedia_fallback: bool = False

    # Validation, sample generation, logging & checkpointing
    val_seqs_per_domain: int = 64
    log_every: int = 25
    first_eval_step: int = 0
    eval_every: int = 200
    enable_eval_generation: bool = True
    eval_gen_max_new_tokens: int = 64
    eval_gen_temperature: float = 0.70
    eval_gen_top_k: int = 40
    eval_gen_repetition_penalty: float = 1.10
    save_every: int = 200
    ckpt_dir: str = DEFAULT_CKPT_DIR
    val_cache_path: str = ""
    val_hashes_path: str = ""
    latest_ckpt: str = ""
    best_ckpt: str = ""
    metrics_log: str = ""
    samples_log: str = ""
    config_json_path: str = ""

    # Kaggle + Hugging Face Hub Auto-Sync Settings (Rank 0 only)
    push_to_hf: bool = True
    pull_from_hf_on_start: bool = True
    hf_repo_id: str = HF_REPO_ID
    hf_private: bool = False                      # Public avoids the 100GB private cap
    hf_upload_every: int = 1000                   # Heavy .pt upload every 1000 steps (+ stop/end)
    hf_upload_logs_every_eval: bool = True        # Tiny metrics/samples/README every eval_every
    hf_squash_every: int = 5000                   # Keeps public repo well under ~300GB (0 disables)
    hf_max_retries: int = 3
    max_session_hours: float = 10.5

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self):
        if not self.val_cache_path:
            self.val_cache_path = os.path.join(self.ckpt_dir, "val_cache.pt")
        if not self.val_hashes_path:
            self.val_hashes_path = os.path.join(self.ckpt_dir, "val_hashes.json")
        if not self.latest_ckpt:
            self.latest_ckpt = os.path.join(self.ckpt_dir, "jlfm_100m_latest.pt")
        if not self.best_ckpt:
            self.best_ckpt = os.path.join(self.ckpt_dir, "jlfm_100m_best.pt")
        if not self.metrics_log:
            self.metrics_log = os.path.join(self.ckpt_dir, "metrics.jsonl")
        if not self.samples_log:
            self.samples_log = os.path.join(self.ckpt_dir, "samples.jsonl")
        if not self.config_json_path:
            self.config_json_path = os.path.join(self.ckpt_dir, "config.json")


def build_stage_config(stage: str) -> JLFMConfig:
    if stage not in STAGE_PRESETS:
        raise ValueError(f"Unknown TRAINING_STAGE {stage!r}. Choose from: {list(STAGE_PRESETS)}")
    overrides = dict(STAGE_PRESETS[stage])
    if stage != "stage1_1k":
        ckpt_dir = (
            f"/kaggle/working/jlfm_100m_ckpts_{stage}"
            if os.path.isdir("/kaggle/working")
            else f"jlfm_100m_ckpts_{stage}"
        )
        overrides["stage_name"] = stage
        overrides["ckpt_dir"] = ckpt_dir
    return JLFMConfig(**overrides)


PERMISSIVE_CODE_LICENSES = {
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
    "isc", "unlicense", "cc0-1.0",
}

REQUIRED_SPECIAL_TOKENS = [
    "<|endoftext|>", "<|pad|>", "<|unk|>",
    "<|en|>", "<|te|>", "<|hi|>", "<|code|>",
]


# ==========================================
# 2. Distributed Helpers & Auto-DDP Launcher
# ==========================================
def maybe_relaunch_with_torchrun() -> None:
    if not AUTO_LAUNCH_DDP:
        return
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return
    script_path = globals().get("__file__")
    if not script_path or not os.path.isfile(script_path):
        return
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus < 2:
        return

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={n_gpus}",
        os.path.abspath(script_path),
        *sys.argv[1:],
    ]
    print(f"[Auto-DDP] Detected {n_gpus} GPUs — relaunching via torchrun...", flush=True)
    try:
        rc = subprocess.call(cmd)
    except KeyboardInterrupt:
        rc = 130
    sys.exit(rc)


def init_distributed() -> Tuple[bool, int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            backend = "nccl"
        else:
            backend = "gloo"
        if world_size > 1:
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=60))
            return True, rank, local_rank, world_size
        return False, 0, local_rank, 1
    return False, 0, 0, 1


def cleanup_distributed(is_distributed: bool) -> None:
    if is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def barrier(is_distributed: bool, local_rank: int = 0) -> None:
    if not is_distributed:
        return
    if torch.cuda.is_available() and dist.get_backend() == "nccl":
        try:
            dist.barrier(device_ids=[local_rank])
            return
        except TypeError:
            pass
    dist.barrier()


def log_r0(msg: str, is_main: bool) -> None:
    if is_main:
        print(msg, flush=True)


def unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        if hasattr(model, "module"):
            model = model.module
        elif hasattr(model, "_orig_mod"):
            model = model._orig_mod
    return model


def strip_prefixes(state_dict: dict) -> dict:
    cleaned = {}
    for k, v in state_dict.items():
        while k.startswith("module.") or k.startswith("_orig_mod."):
            if k.startswith("module."):
                k = k[len("module."):]
            elif k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
        cleaned[k] = v
    return cleaned


def reduce_scalar(
    val: float, device: str, is_distributed: bool, op=dist.ReduceOp.SUM
) -> float:
    if not is_distributed:
        return val
    t = torch.tensor([val], dtype=torch.float64, device=device)
    if op == dist.ReduceOp.AVG and dist.get_backend() == "gloo":
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t.item() / dist.get_world_size()
    dist.all_reduce(t, op=op)
    return t.item()


def broadcast_int(val: int, device: str, is_distributed: bool, src: int = 0) -> int:
    if not is_distributed:
        return val
    t = torch.tensor([val], dtype=torch.int64, device=device)
    dist.broadcast(t, src=src)
    return int(t.item())


def broadcast_obj(obj, is_distributed: bool, src: int = 0):
    if not is_distributed:
        return obj
    holder = [obj]
    dist.broadcast_object_list(holder, src=src)
    return holder[0]


def get_sources(cfg: JLFMConfig) -> List[dict]:
    if cfg.use_wikipedia_fallback:
        te_src = {"name": "Telugu", "tag": "<|te|>", "repo": "wikimedia/wikipedia", "name_arg": "20231101.te", "data_dir": None, "split": "train", "col": "text", "weight": cfg.te_weight, "is_code": False}
        hi_src = {"name": "Hindi",  "tag": "<|hi|>", "repo": "wikimedia/wikipedia", "name_arg": "20231101.hi", "data_dir": None, "split": "train", "col": "text", "weight": cfg.hi_weight, "is_code": False}
    else:
        te_src = {"name": "Telugu", "tag": "<|te|>", "repo": "ai4bharat/sangraha", "name_arg": None, "data_dir": "verified/tel", "split": "train", "col": "text", "weight": cfg.te_weight, "is_code": False}
        hi_src = {"name": "Hindi",  "tag": "<|hi|>", "repo": "ai4bharat/sangraha", "name_arg": None, "data_dir": "verified/hin", "split": "train", "col": "text", "weight": cfg.hi_weight, "is_code": False}

    return [
        {"name": "English", "tag": "<|en|>",   "repo": "HuggingFaceFW/fineweb-edu", "name_arg": "sample-10BT", "data_dir": None, "split": "train", "col": "text",    "weight": cfg.en_weight,   "is_code": False},
        te_src,
        hi_src,
        {"name": "Code",    "tag": "<|code|>", "repo": "codeparrot/codeparrot-clean", "name_arg": None, "data_dir": None, "split": "train", "col": "content", "weight": cfg.code_weight, "is_code": True},
    ]


def get_source_signature(sources: List[dict]) -> List[str]:
    return [
        f"{s['name']}|{s['repo']}|{s['name_arg']}|{s['data_dir']}|{s['col']}"
        for s in sources
    ]


def _doc_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


# ==========================================
# 3. Hugging Face Auth, Write Check, Auto-Sync & History Squash
# ==========================================
def get_hf_token(is_main: bool = True) -> Optional[str]:
    raw = (HF_TOKEN or "").strip()
    if raw and raw != _PLACEHOLDER_TOKEN:
        log_r0("[HF Auth] Using hardcoded HF_TOKEN.", is_main)
        return raw

    env_tok = (os.environ.get("HF_TOKEN") or "").strip()
    if env_tok:
        log_r0("[HF Auth] Loaded HF_TOKEN from environment.", is_main)
        return env_tok

    try:
        from kaggle_secrets import UserSecretsClient
        secret = (UserSecretsClient().get_secret("HF_TOKEN") or "").strip()
        if secret:
            log_r0("[HF Auth] Loaded HF_TOKEN from Kaggle Secrets.", is_main)
            return secret
    except Exception:
        pass

    cached = get_token()
    if cached:
        log_r0("[HF Auth] Loaded HF_TOKEN from local cache.", is_main)
        return cached
    return None


def verify_hf_write_access(cfg: JLFMConfig, token: str) -> set:
    api = HfApi(token=token)
    info = api.whoami()
    user = info.get("name", "unknown")
    role = info.get("auth", {}).get("accessToken", {}).get("role", "unknown")
    print(f"[HF Verify] User: '{user}' | Token role: {role}", flush=True)
    if role == "read":
        raise PermissionError(
            "HF_TOKEN is read-only. Create a Write (or write-scoped fine-grained) token."
        )
    api.create_repo(
        repo_id=cfg.hf_repo_id,
        repo_type="model",
        private=cfg.hf_private,
        exist_ok=True,
    )
    remote_files = set(api.list_repo_files(repo_id=cfg.hf_repo_id, repo_type="model"))
    print(
        f"[HF Verify] Repo ready -> https://huggingface.co/{cfg.hf_repo_id} "
        f"({len(remote_files)} files | private={cfg.hf_private})",
        flush=True,
    )
    return remote_files


def pull_checkpoints_from_hf(
    cfg: JLFMConfig, token: Optional[str], remote_files: Optional[set] = None
) -> bool:
    val_name = os.path.basename(cfg.val_cache_path)
    val_cache_on_hub = bool(remote_files and val_name in remote_files)

    if not cfg.pull_from_hf_on_start:
        return val_cache_on_hub
    if not token and cfg.hf_private:
        return val_cache_on_hub

    files_to_pull = [
        val_name,
        os.path.basename(cfg.latest_ckpt),
        os.path.basename(cfg.best_ckpt),
        os.path.basename(cfg.metrics_log),
        os.path.basename(cfg.samples_log),
    ]
    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    print(f"[HF Pull] Checking {cfg.hf_repo_id} for existing checkpoints...", flush=True)

    for fname in files_to_pull:
        dst = os.path.join(cfg.ckpt_dir, fname)
        if os.path.exists(dst):
            continue
        if remote_files is not None and fname not in remote_files:
            continue
        try:
            cached_path = hf_hub_download(
                repo_id=cfg.hf_repo_id,
                filename=fname,
                repo_type="model",
                token=token,
            )
            tmp = dst + ".tmp"
            shutil.copy2(cached_path, tmp)
            os.replace(tmp, dst)
            size_mb = os.path.getsize(dst) / (1024 ** 2)
            print(f"  [HF Pull] Downloaded {fname} ({size_mb:.1f} MB)", flush=True)
            if fname == val_name:
                val_cache_on_hub = True
        except Exception as e:
            msg = str(e)
            ename = type(e).__name__
            if (
                "404" in msg
                or "Not Found" in msg
                or "not exist" in msg.lower()
                or "EntryNotFound" in ename
                or "RepositoryNotFound" in ename
            ):
                continue
            print(f"  [HF Pull WARN] Could not pull {fname}: {e}", flush=True)

    return val_cache_on_hub


def read_last_jsonl(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    last = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    last = json.loads(line)
    except Exception:
        return None
    return last


def generate_model_card(
    cfg: JLFMConfig, step: int, tokens_seen: int, best_val_loss: float,
    total_params: int, world_size: int,
    latest_metrics: Optional[dict], latest_samples: Optional[dict],
) -> str:
    dom_rows = ""
    if latest_metrics and latest_metrics.get("val_domains"):
        rows = "\n".join(
            f"| {k} | {v:.4f} |" for k, v in latest_metrics["val_domains"].items()
        )
        pos_line = ""
        if latest_metrics.get("val_early_0_1k") is not None and latest_metrics.get("val_late_1k_end") is not None:
            pos_line = (
                f"\n- **Position buckets:** `0-1K: {latest_metrics['val_early_0_1k']:.4f}` | "
                f"`1K-end: {latest_metrics['val_late_1k_end']:.4f}`\n"
            )
        dom_rows = (
            "\n## Latest Per-Domain Validation Loss\n"
            "| Domain | Val Loss |\n"
            "| :--- | :---: |\n"
            f"{rows}\n"
            f"{pos_line}"
        )

    samples_section = ""
    if latest_samples and latest_samples.get("samples"):
        s_step = latest_samples.get("step", step)
        blocks = [f"\n## Latest Generated Samples (Step {s_step:,})"]
        for item in latest_samples["samples"]:
            dom = item.get("domain", "Sample")
            lang = "python" if dom.lower().startswith("code") else "text"
            text = f"{item.get('prompt', '')}{item.get('completion', '')}"
            fence = "````" if "```" in text else "```"
            blocks.append(f"### {dom}\n{fence}{lang}\n{text}\n{fence}\n")
        samples_section = "\n".join(blocks) + "\n"

    best_str = f"{best_val_loss:.4f}" if math.isfinite(best_val_loss) else "N/A"
    return (
        "---\n"
        "license: mit\n"
        "language:\n"
        "- en\n"
        "- te\n"
        "- hi\n"
        "tags:\n"
        "- jlfm\n"
        "- hybrid\n"
        "- gqa\n"
        "- shortconv\n"
        "- telugu\n"
        "- hindi\n"
        "- python\n"
        "- pretraining\n"
        "---\n\n"
        "# JLFM-100M Base (Hybrid Gated ShortConv + GQA Decoder)\n\n"
        "Custom hybrid language model combining double-gated causal **ShortConv** blocks "
        "with **Grouped-Query Attention (GQA + RoPE + QK-Norm)** and **SwiGLU** FFNs, "
        "trained from scratch on English, Telugu, Hindi, and permissively licensed Python code.\n\n"
        "## Training Status\n"
        f"- **Stage:** `{cfg.stage_name}`\n"
        f"- **Step:** `{step:,} / {cfg.max_steps:,}`\n"
        f"- **Tokens seen:** `{tokens_seen / 1e6:,.1f}M`\n"
        f"- **Best avg val loss:** `{best_str}`\n"
        f"- **Parameters:** `{total_params / 1e6:.2f}M` (weight-tied)\n"
        f"- **Context / RoPE:** `{cfg.max_seq_len:,}` tokens (`rope_mode={cfg.rope_mode}`, `mscale={cfg.yarn_mscale:.4f}`)\n"
        f"- **Stream seed:** `{cfg.stream_seed}` (`shuffle_buffer={cfg.shuffle_buffer_size}`)\n"
        f"- **World size (DDP):** `{world_size}`\n"
        f"- **Tokenizer:** [`{cfg.tokenizer_repo}`](https://huggingface.co/{cfg.tokenizer_repo})\n"
        "- **License:** MIT\n"
        f"{dom_rows}"
        f"{samples_section}"
        "## Architecture\n"
        f"- `d_model={cfg.d_model}`, `num_layers={cfg.num_layers}` "
        f"(GQA at layers `{list(cfg.attn_layers)}`, ShortConv elsewhere)\n"
        f"- `num_heads={cfg.num_heads}`, `num_kv_heads={cfg.num_kv_heads}`, "
        f"`max_seq_len={cfg.max_seq_len}`, `vocab_size={cfg.vocab_size:,}`\n\n"
        "## Files\n"
        "- `jlfm_100m_best.pt`: Best validation unwrapped model weights + config dict\n"
        "- `jlfm_100m_latest.pt`: Full resumable checkpoint (weights, optimizer, scaler, RNG & stream state)\n"
        "- `val_cache.pt`: Fixed per-domain validation cache\n"
        "- `metrics.jsonl`: Evaluation loss history\n"
        "- `samples.jsonl`: Generated sample history across English, Telugu, Hindi, and Python\n"
        "- `config.json`: Training configuration (no tokens/secrets)\n"
    )


def upload_bundle_to_hf(
    cfg: JLFMConfig, token: Optional[str], step: int, tokens_seen: int,
    best_val_loss: float, total_params: int, world_size: int,
    include_latest: bool = True, include_best: bool = False,
    include_val_cache: bool = False, reason: str = "scheduled",
) -> bool:
    if not cfg.push_to_hf:
        return False
    if not token:
        print("[HF Upload] Skipped (no valid HF_TOKEN found).", flush=True)
        return False

    latest_metrics = read_last_jsonl(cfg.metrics_log)
    latest_samples = read_last_jsonl(cfg.samples_log)
    readme_path = os.path.join(cfg.ckpt_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            generate_model_card(
                cfg, step, tokens_seen, best_val_loss, total_params,
                world_size, latest_metrics, latest_samples,
            )
        )

    with open(cfg.config_json_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    if len(token) >= 8:
        for p in (readme_path, cfg.config_json_path, cfg.samples_log):
            if os.path.exists(p) and os.path.getsize(p) < 5 * 1024 * 1024:
                with open(p, "r", encoding="utf-8") as f:
                    if token in f.read():
                        raise RuntimeError(f"Secret leak detected in {p}; aborting HF upload.")

    ops: List[CommitOperationAdd] = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_path),
        CommitOperationAdd(path_in_repo="config.json", path_or_fileobj=cfg.config_json_path),
    ]
    if os.path.exists(cfg.metrics_log):
        ops.append(CommitOperationAdd(path_in_repo=os.path.basename(cfg.metrics_log), path_or_fileobj=cfg.metrics_log))
    if os.path.exists(cfg.samples_log):
        ops.append(CommitOperationAdd(path_in_repo=os.path.basename(cfg.samples_log), path_or_fileobj=cfg.samples_log))
    if include_val_cache and os.path.exists(cfg.val_cache_path):
        ops.append(CommitOperationAdd(path_in_repo=os.path.basename(cfg.val_cache_path), path_or_fileobj=cfg.val_cache_path))
    if include_best and os.path.exists(cfg.best_ckpt):
        ops.append(CommitOperationAdd(path_in_repo=os.path.basename(cfg.best_ckpt), path_or_fileobj=cfg.best_ckpt))
    if include_latest and os.path.exists(cfg.latest_ckpt):
        ops.append(CommitOperationAdd(path_in_repo=os.path.basename(cfg.latest_ckpt), path_or_fileobj=cfg.latest_ckpt))

    file_names = ", ".join(op.path_in_repo for op in ops)
    commit_msg = f"JLFM-100M [{cfg.stage_name}] step {step:,} ({tokens_seen/1e6:.1f}M tok) [{reason}]"
    print(f"[HF Upload] Pushing [{file_names}] -> {cfg.hf_repo_id} ...", flush=True)

    api = HfApi(token=token)
    for attempt in range(1, cfg.hf_max_retries + 1):
        try:
            t0 = time.time()
            api.create_repo(
                repo_id=cfg.hf_repo_id,
                repo_type="model",
                private=cfg.hf_private,
                exist_ok=True,
            )
            api.create_commit(
                repo_id=cfg.hf_repo_id,
                repo_type="model",
                operations=ops,
                commit_message=commit_msg,
            )
            print(f"[HF Upload] Done in {time.time() - t0:.1f}s -> [https://huggingface.co/](https://huggingface.co/){cfg.hf_repo_id}", flush=True)
            return True
        except Exception as e:
            if attempt >= cfg.hf_max_retries:
                print(f"[HF Upload WARN] Failed after {attempt} attempts: {e}", flush=True)
                return False
            wait = 5 * (3 ** (attempt - 1))
            print(f"[HF Upload WARN] Attempt {attempt} failed ({e}); retrying in {wait}s...", flush=True)
            time.sleep(wait)
    return False


def squash_hf_history(cfg: JLFMConfig, token: Optional[str], step: int) -> None:
    if not token:
        return
    try:
        api = HfApi(token=token)
        api.super_squash_history(
            repo_id=cfg.hf_repo_id,
            repo_type="model",
            branch="main",
        )
        print(f"[HF Cleanup] Squashed repo history at step {step:,} -> {cfg.hf_repo_id}", flush=True)
    except Exception as e:
        print(f"[HF Cleanup WARN] Squash failed at step {step:,}: {e}", flush=True)


# ==========================================
# 4. Tokenizer Loading & Verification
# ==========================================
def load_and_verify_tokenizer(
    repo_id: str, token: Optional[str] = None,
    local_files_only: bool = False, is_main: bool = True
):
    tok = AutoTokenizer.from_pretrained(
        repo_id, token=token, local_files_only=local_files_only
    )
    unk_id = tok.convert_tokens_to_ids("<|unk|>")
    for s in REQUIRED_SPECIAL_TOKENS:
        tid = tok.convert_tokens_to_ids(s)
        if tid is None or (s != "<|unk|>" and tid == unk_id):
            raise ValueError(f"Special token {s} missing or mapped to UNK in {repo_id}")
    log_r0(
        f"[Tokenizer] Loaded {repo_id} | Vocab: {len(tok):,} | "
        f"EOS({tok.eos_token}): {tok.eos_token_id}",
        is_main,
    )
    return tok


def build_penalty_exclusions(tokenizer) -> Dict[str, Set[int]]:
    special_ids: Set[int] = set()
    for tok_str in REQUIRED_SPECIAL_TOKENS:
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and tid >= 0:
            special_ids.add(tid)

    code_extra: Set[int] = set()
    for ws in ["\n", "\n\n", " ", "  ", "    "]:
        ids = tokenizer.encode(ws, add_special_tokens=False)
        if len(ids) == 1:
            code_extra.add(ids[0])

    return {
        "prose": special_ids,
        "code": special_ids | code_extra,
    }


# ==========================================
# 5. JLFM Hybrid Architecture (Exact Stage-1 Keys + YaRN/ABF + Chunked CE)
# ==========================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        hidden_dim = ((int(d_model * 8 / 3) + 63) // 64) * 64
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w3(F.silu(self.w1(x)) * self.w2(x)))


def build_rope_cache(cfg: JLFMConfig) -> Tuple[torch.Tensor, torch.Tensor, float]:
    head_dim = cfg.d_model // cfg.num_heads
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    mscale = 1.0

    if cfg.rope_mode == "yarn" and cfg.max_seq_len > cfg.orig_max_seq_len:
        scale = cfg.max_seq_len / float(cfg.orig_max_seq_len)
        wavelengths = 2.0 * math.pi / inv_freq
        ratio = cfg.orig_max_seq_len / wavelengths
        denom = max(cfg.yarn_beta - cfg.yarn_alpha, 1e-6)
        gamma = ((ratio - cfg.yarn_alpha) / denom).clamp(0.0, 1.0)
        # NTK-by-parts: keep high frequencies unscaled, interpolate low frequencies by 1/scale
        inv_freq = (1.0 - gamma) * (inv_freq / scale) + gamma * inv_freq
        mscale = 0.1 * math.log(scale) + 1.0

    t = torch.arange(cfg.max_seq_len).float()
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[None, None, :, :] * mscale
    sin = freqs.sin()[None, None, :, :] * mscale
    return cos, sin, mscale


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    T = q.size(2)
    c = cos[:, :, :T, :].float()
    s = sin[:, :, :T, :].float()

    def rotate(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x1, x2 = xf[..., ::2], xf[..., 1::2]
        out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
        return out.to(x.dtype)

    return rotate(q), rotate(k)


class JLFMShortConv(nn.Module):
    """Double-gated causal depthwise 1D short convolution (left-only padding)."""
    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.0):
        super().__init__()
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        b_gate, c_gate, h = self.in_proj(x).chunk(3, dim=-1)
        h = (b_gate * h).transpose(1, 2)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.conv(h)[:, :, :T].transpose(1, 2)
        return self.dropout(self.out_proj(c_gate * h))


class JLFMGQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, and T4-safe causal SDPA."""
    def __init__(
        self, d_model: int, num_heads: int, num_kv_heads: int,
        dropout: float = 0.0, use_efficient_sdpa: bool = True,
    ):
        super().__init__()
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.n_rep = num_heads // num_kv_heads
        self.dropout = dropout
        self.use_efficient_sdpa = use_efficient_sdpa

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        dp = self.dropout if self.training else 0.0
        ctx = (
            sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
            if (self.use_efficient_sdpa and HAS_SDPA_CTX and q.is_cuda)
            else contextlib.nullcontext()
        )
        with ctx:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=True)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, C))


class JLFMBlock(nn.Module):
    def __init__(self, cfg: JLFMConfig, use_attention: bool = False):
        super().__init__()
        self.use_attention = use_attention
        self.norm1 = RMSNorm(cfg.d_model)
        if use_attention:
            self.mixer = JLFMGQAAttention(
                cfg.d_model, cfg.num_heads, cfg.num_kv_heads,
                cfg.dropout, use_efficient_sdpa=cfg.use_efficient_sdpa,
            )
        else:
            self.mixer = JLFMShortConv(cfg.d_model, cfg.conv_kernel_size, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.use_attention:
            x = x + self.mixer(self.norm1(x), cos, sin)
        else:
            x = x + self.mixer(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


def _ce_chunk_sum(
    h_chunk: torch.Tensor, y_chunk: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    logits = F.linear(h_chunk, weight).float()
    return F.cross_entropy(logits, y_chunk, ignore_index=-100, reduction="sum")


class JLFM(nn.Module):
    def __init__(self, cfg: JLFMConfig):
        super().__init__()
        self.config = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        attn_set = set(cfg.attn_layers)
        self.blocks = nn.ModuleList([
            JLFMBlock(cfg, use_attention=((i + 1) in attn_set))
            for i in range(cfg.num_layers)
        ])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight  # Weight tying

        cos, sin, mscale = build_rope_cache(cfg)
        self.config.yarn_mscale = mscale
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("w3.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.num_layers))

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.token_emb(idx))
        for block in self.blocks:
            if self.config.use_grad_checkpoint and self.training:
                x = checkpoint(block, x, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                x = block(x, self.rope_cos, self.rope_sin)
        return self.final_norm(x)

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        hidden = self.forward_hidden(idx)
        if targets is None:
            return self.lm_head(hidden), None

        chunk_size = self.config.chunk_ce_size
        h_flat = hidden.reshape(-1, hidden.size(-1))
        y_flat = targets.reshape(-1)

        if chunk_size and chunk_size > 0 and h_flat.size(0) > chunk_size:
            valid_tokens = (y_flat != -100).sum().clamp_min(1)
            total_loss = hidden.new_zeros((), dtype=torch.float32)
            for start in range(0, h_flat.size(0), chunk_size):
                end = start + chunk_size
                h_c = h_flat[start:end]
                y_c = y_flat[start:end]
                if self.training and h_c.requires_grad:
                    part = checkpoint(_ce_chunk_sum, h_c, y_c, self.lm_head.weight, use_reentrant=False)
                else:
                    part = _ce_chunk_sum(h_c, y_c, self.lm_head.weight)
                total_loss = total_loss + part
            return None, total_loss / valid_tokens

        logits = self.lm_head(hidden)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            y_flat,
        )
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int = 48,
        temperature: float = 0.8, top_k: int = 40, eos_id: int = 0,
        repetition_penalty: float = 1.0,
        penalty_exclude_ids: Optional[Set[int]] = None,
    ) -> torch.Tensor:
        self.eval()
        exclude = set(penalty_exclude_ids or ())
        exclude.add(eos_id)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.max_seq_len:].contiguous()
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen_ids = [t for t in torch.unique(idx[b]).tolist() if t not in exclude]
                    if seen_ids:
                        seen_t = torch.tensor(seen_ids, dtype=torch.long, device=idx.device)
                        vals = logits[b, seen_t]
                        logits[b, seen_t] = torch.where(
                            vals > 0, vals / repetition_penalty, vals * repetition_penalty
                        )

            logits = logits / max(temperature, 1e-5)
            if not torch.isfinite(logits).all():
                break
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            if not torch.isfinite(probs).all() or probs.sum() <= 0:
                break
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if idx.size(0) == 1 and next_id.item() == eos_id:
                break
        return idx


# ==========================================
# 6. Pre-Flight Check, Shuffled Native-Shard Streaming & Val Hash Shield
# ==========================================
class _StreamStopped(Exception):
    pass


def preflight_check_sources(
    sources: List[dict], require_permissive_code: bool, token: Optional[str] = None
) -> None:
    print("[Preflight] Checking streaming data sources...", flush=True)
    for src in sources:
        kwargs = {"split": src["split"], "streaming": True}
        if src["name_arg"]:
            kwargs["name"] = src["name_arg"]
        if src["data_dir"]:
            kwargs["data_dir"] = src["data_dir"]
        if token:
            kwargs["token"] = token

        ds = load_dataset(src["repo"], **kwargs)
        n_shards = getattr(ds, "num_shards", getattr(ds, "n_shards", "?"))
        first = next(iter(ds))
        if src["col"] not in first:
            raise KeyError(
                f"{src['name']}: column '{src['col']}' missing. Available: {list(first.keys())}"
            )
        if src["is_code"] and require_permissive_code and "license" not in first:
            raise KeyError(
                f"{src['name']}: require_permissive_code=True but 'license' column missing "
                f"in {src['repo']}. Available: {list(first.keys())}"
            )
        extra = f" | sample license: {first.get('license')!r}" if src["is_code"] else ""
        print(
            f"  [OK] {src['name']:7s}: {src['repo']} "
            f"({src['data_dir'] or src['name_arg'] or 'default'}) | shards={n_shards}{extra}",
            flush=True,
        )


def clean_record(row: dict, src: dict, require_permissive: bool) -> Optional[str]:
    if src["is_code"] and require_permissive:
        lic = str(row.get("license") or "").strip().lower()
        if lic not in PERMISSIVE_CODE_LICENSES:
            return None

    raw = row.get(src["col"])
    if not isinstance(raw, str):
        return None
    if "\x00" in raw or "\ufffd" in raw:
        return None

    text = raw.rstrip() if src["is_code"] else raw.strip()
    if len(text) < 40:
        return None
    return unicodedata.normalize("NFC", text)


def collect_val_exclude_hashes_r0(
    cfg: JLFMConfig, sources: List[dict], val_doc_skips: Dict[str, int],
    token: Optional[str] = None,
) -> Dict[str, Set[str]]:
    """Collects SHA-1 hashes of unshuffled val_cache docs so shuffled training skips them."""
    source_sig = get_source_signature(sources)
    if os.path.exists(cfg.val_hashes_path):
        try:
            with open(cfg.val_hashes_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("source_sig") == source_sig and saved.get("val_doc_skips") == val_doc_skips:
                out = {k: set(v) for k, v in saved.get("hashes", {}).items()}
                print(f"[Val Shield] Loaded {sum(len(v) for v in out.values())} doc hashes from {cfg.val_hashes_path}", flush=True)
                return out
        except Exception:
            pass

    print("[Val Shield] Computing unshuffled val-doc hashes to prevent shuffled leakage...", flush=True)
    hashes_by_domain: Dict[str, Set[str]] = {}
    for src in sources:
        name = src["name"]
        limit = int(val_doc_skips.get(name, 0))
        dom_hashes: Set[str] = set()
        if limit <= 0:
            hashes_by_domain[name] = dom_hashes
            continue
        try:
            kwargs = {"split": src["split"], "streaming": True}
            if src["name_arg"]:
                kwargs["name"] = src["name_arg"]
            if src["data_dir"]:
                kwargs["data_dir"] = src["data_dir"]
            if token:
                kwargs["token"] = token
            it = iter(load_dataset(src["repo"], **kwargs))
            for _ in range(limit):
                row = next(it)
                text = clean_record(row, src, cfg.require_permissive_code)
                if text is not None:
                    dom_hashes.add(_doc_hash(text))
            print(f"  -> {name:7s}: shielded {len(dom_hashes):,} docs", flush=True)
        except Exception as e:
            print(f"  [Val Shield WARN] {name}: {e} (continuing with {len(dom_hashes)} hashes)", flush=True)
        hashes_by_domain[name] = dom_hashes

    try:
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        tmp = cfg.val_hashes_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "source_sig": source_sig,
                "val_doc_skips": val_doc_skips,
                "hashes": {k: sorted(v) for k, v in hashes_by_domain.items()},
            }, f)
        os.replace(tmp, cfg.val_hashes_path)
    except Exception as e:
        print(f"  [Val Shield WARN] Could not cache {cfg.val_hashes_path}: {e}", flush=True)

    return hashes_by_domain


class DomainStream:
    """HF streaming iterator supporting native DDP shard splitting, shuffled shard+buffer
    rotation, val-doc hash shielding, optional long-document filtering, and fingerprint logs.
    """
    def __init__(
        self, src: dict, tokenizer, cfg: JLFMConfig,
        initial_skip: int = 0, initial_epoch: int = 0,
        stream_seed: int = 42, rank: int = 0, world_size: int = 1,
        token: Optional[str] = None, stop_event: Optional[threading.Event] = None,
        allow_shuffle: bool = True, exclude_hashes: Optional[Set[str]] = None,
        min_doc_tokens: int = 0, short_replay_prob: float = 0.0,
    ):
        self.src = src
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.token = token
        self._stop_event = stop_event
        self.stream_seed = int(stream_seed)
        self.epoch = int(initial_epoch)
        self.initial_skip = int(initial_skip)
        self.docs_read = int(initial_skip)
        self.allow_shuffle = allow_shuffle and (cfg.shuffle_buffer_size > 0)
        self.exclude_hashes: Set[str] = exclude_hashes or set()
        self.min_doc_tokens = int(min_doc_tokens)
        self.short_replay_prob = float(short_replay_prob)
        self._filter_rng = random.Random(self.stream_seed + self.rank * 313 + self.epoch * 17)
        self._long_skips = 0
        self._native_sharded = False
        self._logged_first_doc = False
        self.token_buf: List[int] = []
        self._iter = None
        self._open_stream(skip_docs=initial_skip)

    def _open_stream(self, skip_docs: int = 0):
        kwargs = {"split": self.src["split"], "streaming": True}
        if self.src["name_arg"]:
            kwargs["name"] = self.src["name_arg"]
        if self.src["data_dir"]:
            kwargs["data_dir"] = self.src["data_dir"]
        if self.token:
            kwargs["token"] = self.token

        ds = load_dataset(self.src["repo"], **kwargs)
        n_shards = getattr(ds, "num_shards", getattr(ds, "n_shards", 1))
        try:
            n_shards = int(n_shards)
        except Exception:
            n_shards = 1

        # Native sharding cuts network & CPU work ~2x on 2x T4.
        # Kept off in sequential unshuffled mode so legacy row_idx offsets remain exact.
        self._native_sharded = False
        if (
            self.allow_shuffle
            and self.world_size > 1
            and self.cfg.use_native_shard
            and n_shards >= self.world_size
        ):
            ds = ds.shard(num_shards=self.world_size, index=self.rank)
            self._native_sharded = True

        if self.allow_shuffle:
            # Never stall for 20+ minutes doing buffered skip() over HTTP
            if skip_docs > self.cfg.max_buffered_skip:
                self.epoch += 1
                self.docs_read = 0
                skip_docs = 0
                print(
                    f"[Stream r{self.rank}] {self.src['name']}: buffered skip > "
                    f"{self.cfg.max_buffered_skip:,}; rotating to epoch {self.epoch} (fresh shuffle).",
                    flush=True,
                )

            eff_seed = (
                self.stream_seed + self.rank * 1009 + self.epoch * 7919
                if self._native_sharded
                else self.stream_seed + self.epoch * 7919
            )
            ds = ds.shuffle(seed=eff_seed, buffer_size=self.cfg.shuffle_buffer_size)

        if skip_docs > 0:
            ds = ds.skip(skip_docs)
        self._iter = iter(ds)

    def next_tokens(self, needed: int) -> List[int]:
        attempt = 0
        while len(self.token_buf) < needed:
            if self._stop_event is not None and self._stop_event.is_set():
                raise _StreamStopped()
            try:
                row = next(self._iter)
                row_idx = self.docs_read
                self.docs_read += 1

                if not self._native_sharded and self.world_size > 1 and (row_idx % self.world_size) != self.rank:
                    continue

                text = clean_record(row, self.src, self.cfg.require_permissive_code)
                if text is None:
                    continue

                h = _doc_hash(text)
                if self.exclude_hashes and h in self.exclude_hashes:
                    continue

                tagged = f"{self.src['tag']}\n{text}\n<|endoftext|>\n"
                ids = self.tokenizer.encode(tagged, add_special_tokens=False)
                if not ids:
                    continue

                if self.min_doc_tokens > 0:
                    if (
                        len(ids) >= self.min_doc_tokens
                        or self._filter_rng.random() < self.short_replay_prob
                        or self._long_skips >= self.cfg.max_long_doc_skips
                    ):
                        self._long_skips = 0
                    else:
                        self._long_skips += 1
                        continue

                if not self._logged_first_doc:
                    self._logged_first_doc = True
                    print(
                        f"[Stream r{self.rank}] {self.src['name']:7s} | "
                        f"mode={'native' if self._native_sharded else 'mod'} | "
                        f"seed={self.stream_seed} ep={self.epoch} skip={self.initial_skip:,} | "
                        f"first_doc={h[:10]} len={len(text)} chars",
                        flush=True,
                    )

                self.token_buf.extend(ids)
                attempt = 0
            except StopIteration:
                self.epoch += 1
                print(
                    f"[Stream r{self.rank}] {self.src['name']} reached EOF at "
                    f"{self.docs_read:,} docs; advancing to epoch {self.epoch}.",
                    flush=True,
                )
                self.docs_read = 0
                self._open_stream(skip_docs=0)
            except _StreamStopped:
                raise
            except Exception as e:
                attempt += 1
                wait = min(60, 2 ** min(attempt, 6))
                print(
                    f"[Stream r{self.rank} WARN] {self.src['name']} error ({e}); "
                    f"retry #{attempt} in {wait}s...",
                    flush=True,
                )
                if self._stop_event is not None:
                    if self._stop_event.wait(wait):
                        raise _StreamStopped()
                else:
                    time.sleep(wait)
                try:
                    self._open_stream(skip_docs=self.docs_read)
                except Exception:
                    pass

        out = self.token_buf[:needed]
        self.token_buf = self.token_buf[needed:]
        return out


def build_or_validate_val_cache_r0(
    cfg: JLFMConfig, sources: List[dict], tokenizer, token: Optional[str] = None
) -> bool:
    source_sig = get_source_signature(sources)

    if os.path.exists(cfg.val_cache_path):
        cache = torch.load(cfg.val_cache_path, map_location="cpu", weights_only=True)
        if (
            cache.get("seq_len") == cfg.max_seq_len
            and cache.get("n_seqs") == cfg.val_seqs_per_domain
            and cache.get("source_sig") == source_sig
        ):
            print(f"[Val Cache] Validated {cfg.val_cache_path}", flush=True)
            return False

        print("[Val Cache] Config or source mismatch detected — rebuilding val cache.", flush=True)
        os.remove(cfg.val_cache_path)

    print(f"[Val Cache] Building fixed held-out val set ({cfg.val_seqs_per_domain} seqs/domain @ {cfg.max_seq_len})...", flush=True)
    val_tensors: Dict[str, torch.Tensor] = {}
    val_skips: Dict[str, int] = {}
    needed = cfg.val_seqs_per_domain * (cfg.max_seq_len + 1)

    for src in sources:
        stream = DomainStream(
            src, tokenizer, cfg,
            initial_skip=0, initial_epoch=0, stream_seed=cfg.seed,
            rank=0, world_size=1, token=token,
            allow_shuffle=False,
            min_doc_tokens=cfg.min_doc_tokens_long_ctx,
            short_replay_prob=0.0,
        )
        toks = stream.next_tokens(needed)
        val_tensors[src["name"]] = torch.tensor(toks, dtype=torch.int32).view(
            cfg.val_seqs_per_domain, cfg.max_seq_len + 1
        )
        val_skips[src["name"]] = stream.docs_read
        print(f"  -> {src['name']}: {cfg.val_seqs_per_domain} seqs (reserved first {stream.docs_read:,} docs)", flush=True)

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    tmp = cfg.val_cache_path + ".tmp"
    torch.save({
        "seq_len": cfg.max_seq_len,
        "n_seqs": cfg.val_seqs_per_domain,
        "source_sig": source_sig,
        "tensors": val_tensors,
        "val_doc_skips": val_skips,
    }, tmp)
    os.replace(tmp, cfg.val_cache_path)
    return True


def load_val_cache(cfg: JLFMConfig) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    cache = torch.load(cfg.val_cache_path, map_location="cpu", weights_only=True)
    return cache["tensors"], cache["val_doc_skips"]


def log_val_compression_stats(val_tensors: Dict[str, torch.Tensor], tokenizer) -> None:
    print("[Tokenizer Stats on Pretrain Val Set]", flush=True)
    for name, data in val_tensors.items():
        tot_toks = tot_chars = tot_bytes = 0
        for row in data:
            ids = row.tolist()
            text = tokenizer.decode(ids, skip_special_tokens=False)
            tot_toks += len(ids)
            tot_chars += len(text)
            tot_bytes += len(text.encode("utf-8"))
        print(
            f"  {name:7s}: {tot_chars / max(1, tot_toks):.2f} chars/tok | "
            f"{tot_bytes / max(1, tot_toks):.2f} bytes/tok",
            flush=True,
        )


class JLFMBatchSampler:
    """Rank-sharded sampler with daemon CPU prefetch queue and exact per-batch snapshots."""
    def __init__(
        self, sources: List[dict], tokenizer, cfg: JLFMConfig,
        skips: Dict[str, int], epochs: Dict[str, int],
        exclude_hashes_by_domain: Dict[str, Set[str]],
        rank: int = 0, world_size: int = 1, token: Optional[str] = None,
    ):
        self.cfg = cfg
        self.names = [s["name"] for s in sources]
        self.weights = [s["weight"] for s in sources]
        self.rng = random.Random(cfg.stream_seed + rank * 1009)
        self._stop_event = threading.Event()
        self.streams = {
            s["name"]: DomainStream(
                s, tokenizer, cfg,
                initial_skip=skips.get(s["name"], 0),
                initial_epoch=epochs.get(s["name"], 0),
                stream_seed=cfg.stream_seed,
                rank=rank, world_size=world_size, token=token,
                stop_event=self._stop_event,
                allow_shuffle=(cfg.shuffle_buffer_size > 0),
                exclude_hashes=exclude_hashes_by_domain.get(s["name"], set()),
                min_doc_tokens=cfg.min_doc_tokens_long_ctx,
                short_replay_prob=cfg.short_replay_prob,
            )
            for s in sources
        }
        self._last_offsets: Dict[str, int] = {
            name: st.docs_read for name, st in self.streams.items()
        }
        self._last_epochs: Dict[str, int] = {
            name: st.epoch for name, st in self.streams.items()
        }
        self._prefetch_size = max(0, int(cfg.prefetch_batches))
        self._queue: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None

        if self._prefetch_size > 0:
            self._queue = queue.Queue(maxsize=self._prefetch_size)
            self._thread = threading.Thread(
                target=self._prefetch_loop,
                name=f"jlfm-prefetch-r{rank}",
                daemon=True,
            )
            self._thread.start()

    def _build_batch(self) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int], Dict[str, int]]:
        seq_len = self.cfg.max_seq_len
        xs, ys = [], []
        for _ in range(self.cfg.batch_size):
            name = self.rng.choices(self.names, weights=self.weights, k=1)[0]
            chunk = self.streams[name].next_tokens(seq_len + 1)
            t = torch.tensor(chunk, dtype=torch.long)
            xs.append(t[:-1])
            ys.append(t[1:])
        offsets = {name: st.docs_read for name, st in self.streams.items()}
        epochs = {name: st.epoch for name, st in self.streams.items()}
        return torch.stack(xs), torch.stack(ys), offsets, epochs

    def _prefetch_loop(self) -> None:
        assert self._queue is not None
        while not self._stop_event.is_set():
            try:
                item = self._build_batch()
            except _StreamStopped:
                break
            except Exception as e:
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(("__ERR__", e, {}, {}), timeout=0.5)
                        break
                    except queue.Full:
                        continue
                break

            while not self._stop_event.is_set():
                try:
                    self._queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._queue is None:
            x, y, offsets, epochs = self._build_batch()
            self._last_offsets = offsets
            self._last_epochs = epochs
            return x, y

        while True:
            try:
                item = self._queue.get(timeout=1.0)
                break
            except queue.Empty:
                if self._stop_event.is_set():
                    raise _StreamStopped("Prefetch worker stopped.")
                continue

        x, y, offsets, epochs = item
        if isinstance(x, str) and x == "__ERR__":
            raise RuntimeError(f"Prefetch worker failed: {y}") from y
        self._last_offsets = offsets
        self._last_epochs = epochs
        return x, y

    def get_offsets(self) -> Dict[str, int]:
        return dict(self._last_offsets)

    def get_epochs(self) -> Dict[str, int]:
        return dict(self._last_epochs)

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)


# ==========================================
# 7. Optimizer, Schedule, Eval, Sampling & Checkpointing
# ==========================================
def build_optimizer(model: JLFM, cfg: JLFMConfig) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() < 2 or "token_emb" in name or "lm_head" in name or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    use_fused = cfg.device.startswith("cuda")
    try:
        return torch.optim.AdamW(
            groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=1e-8, fused=use_fused
        )
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(
            groups, lr=cfg.learning_rate, betas=(cfg.beta1, cfg.beta2), eps=1e-8
        )


def get_lr(step: int, cfg: JLFMConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step / max(1, cfg.warmup_steps))
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.learning_rate * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


def startup_eval_sanity_check(
    model: JLFM, val_tensors: Dict[str, torch.Tensor], cfg: JLFMConfig,
    device_type: str, amp_dtype: torch.dtype, use_amp: bool, eos_id: int,
) -> None:
    dom_name = next(iter(val_tensors))
    data = val_tensors[dom_name]
    bs = min(cfg.batch_size, data.size(0))
    chunk = data[:bs].long().to(cfg.device, non_blocking=True)
    x, y = chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
            _ = model.generate(x[:1, :4].contiguous(), max_new_tokens=2, eos_id=eos_id)
    model.train()
    if not torch.isfinite(loss):
        raise RuntimeError(f"Startup eval sanity check returned non-finite loss: {loss.item()}")
    del chunk, x, y, loss


@torch.no_grad()
def evaluate_per_domain_ddp(
    raw_model: JLFM, val_tensors: Dict[str, torch.Tensor], cfg: JLFMConfig,
    device_type: str, amp_dtype: torch.dtype, use_amp: bool,
    rank: int, world_size: int, is_distributed: bool,
) -> Tuple[float, Dict[str, float], Optional[float], Optional[float]]:
    """Shards validation across ranks. Reports 0-1K vs 1K-end loss automatically when seq_len > 1024."""
    raw_model.eval()
    domain_losses: Dict[str, float] = {}
    bs = cfg.batch_size
    track_buckets = cfg.max_seq_len > 1024
    chunk_size = cfg.chunk_ce_size if cfg.chunk_ce_size > 0 else 1024

    early_sum = early_tok = 0.0
    late_sum = late_tok = 0.0

    for name, data in val_tensors.items():
        loss_sum = 0.0
        unit_count = 0.0
        for i in range(rank * bs, data.size(0), world_size * bs):
            chunk = data[i : i + bs].long().to(cfg.device, non_blocking=True)
            x, y = chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                if track_buckets:
                    hidden = raw_model.forward_hidden(x)
                    B, T, H = hidden.shape
                    for s in range(0, T, chunk_size):
                        e = min(T, s + chunk_size)
                        lg = F.linear(hidden[:, s:e, :].reshape(-1, H), raw_model.lm_head.weight).float()
                        yt = y[:, s:e].reshape(-1)
                        lv = F.cross_entropy(lg, yt, reduction="none")
                        csum = lv.sum().item()
                        cnt = float(lv.numel())
                        loss_sum += csum
                        unit_count += cnt
                        if e <= 1024:
                            early_sum += csum
                            early_tok += cnt
                        elif s >= 1024:
                            late_sum += csum
                            late_tok += cnt
                else:
                    _, loss = raw_model(x, y)
                    n = float(chunk.size(0))
                    loss_sum += loss.item() * n
                    unit_count += n

        if is_distributed:
            stats = torch.tensor([loss_sum, unit_count], dtype=torch.float64, device=cfg.device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            loss_sum, unit_count = stats[0].item(), stats[1].item()

        domain_losses[name] = loss_sum / max(1.0, unit_count)

    avg_loss = sum(domain_losses.values()) / max(1, len(domain_losses))
    early_avg = late_avg = None
    if track_buckets:
        if is_distributed:
            bstats = torch.tensor([early_sum, early_tok, late_sum, late_tok], dtype=torch.float64, device=cfg.device)
            dist.all_reduce(bstats, op=dist.ReduceOp.SUM)
            early_sum, early_tok, late_sum, late_tok = bstats.tolist()
        early_avg = early_sum / max(1.0, early_tok)
        late_avg = late_sum / max(1.0, late_tok)
    return avg_loss, domain_losses, early_avg, late_avg


def generate_and_log_samples_r0(
    raw_model: JLFM, tokenizer, cfg: JLFMConfig, step: int, tokens_seen: int,
    device_type: str, amp_dtype: torch.dtype, use_amp: bool, eos_id: int,
    exclusions: Dict[str, Set[int]],
) -> None:
    raw_model.eval()
    items = []
    print(f"--- Generated Samples (Step {step:,}) ---", flush=True)
    with torch.no_grad():
        for domain, prompt in EVAL_PROMPTS:
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            ids = torch.tensor([prompt_ids], dtype=torch.long, device=cfg.device)
            ex_ids = exclusions["code"] if domain.lower().startswith("code") else exclusions["prose"]
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                out = raw_model.generate(
                    ids,
                    max_new_tokens=cfg.eval_gen_max_new_tokens,
                    temperature=cfg.eval_gen_temperature,
                    top_k=cfg.eval_gen_top_k,
                    eos_id=eos_id,
                    repetition_penalty=cfg.eval_gen_repetition_penalty,
                    penalty_exclude_ids=ex_ids,
                )
            gen_ids = out[0, len(prompt_ids):].tolist()
            completion = tokenizer.decode(gen_ids, skip_special_tokens=False)
            items.append({
                "domain": domain,
                "prompt": prompt,
                "completion": completion,
            })
            preview = (prompt + completion).replace("\n", "\\n")
            print(f"  [{domain:8s}] {preview}", flush=True)

    entry = {
        "step": step,
        "tokens_seen": tokens_seen,
        "temperature": cfg.eval_gen_temperature,
        "top_k": cfg.eval_gen_top_k,
        "repetition_penalty": cfg.eval_gen_repetition_penalty,
        "max_new_tokens": cfg.eval_gen_max_new_tokens,
        "samples": items,
    }
    with open(cfg.samples_log, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def gather_rank_states(
    sampler: JLFMBatchSampler, is_distributed: bool, is_main: bool, world_size: int
) -> Tuple[
    Optional[Dict[str, Dict[str, int]]],
    Optional[Dict[str, Dict[str, int]]],
    Optional[Dict[str, dict]],
]:
    local_offsets = sampler.get_offsets()
    local_epochs = sampler.get_epochs()
    local_rng = {
        "rng_python": random.getstate(),
        "rng_torch": torch.get_rng_state().cpu(),
    }
    if torch.cuda.is_available():
        local_rng["rng_cuda"] = torch.cuda.get_rng_state().cpu()

    if not is_distributed:
        return {"0": local_offsets}, {"0": local_epochs}, {"0": local_rng}

    gathered_offsets = [None] * world_size if is_main else None
    gathered_epochs = [None] * world_size if is_main else None
    gathered_rng = [None] * world_size if is_main else None
    dist.gather_object(local_offsets, object_gather_list=gathered_offsets, dst=0)
    dist.gather_object(local_epochs, object_gather_list=gathered_epochs, dst=0)
    dist.gather_object(local_rng, object_gather_list=gathered_rng, dst=0)

    if is_main:
        return (
            {str(r): gathered_offsets[r] for r in range(world_size)},
            {str(r): gathered_epochs[r] for r in range(world_size)},
            {str(r): gathered_rng[r] for r in range(world_size)},
        )
    return None, None, None


def save_checkpoint_r0(
    path: str, model: nn.Module, optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler, cfg: JLFMConfig, step: int,
    tokens_seen: int, best_val: float,
    offsets_by_rank: Dict[str, Dict[str, int]],
    epochs_by_rank: Optional[Dict[str, Dict[str, int]]] = None,
    rng_by_rank: Optional[Dict[str, dict]] = None,
    world_size: int = 1,
    full_state: bool = True,
):
    raw_model = unwrap_model(model)
    rank0_offsets = offsets_by_rank.get("0", {})
    payload = {
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val,
        "world_size": world_size,
        "stream_seed": cfg.stream_seed,
        "config": asdict(cfg),
        "model_state_dict": raw_model.state_dict(),
        "stream_offsets": rank0_offsets,
        "stream_offsets_by_rank": offsets_by_rank,
        "stream_epochs_by_rank": epochs_by_rank or {},
    }
    if full_state:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["scaler_state_dict"] = scaler.state_dict() if scaler.is_enabled() else {}
        if rng_by_rank:
            payload["rng_by_rank"] = rng_by_rank
            if "0" in rng_by_rank:
                payload["rng_python"] = rng_by_rank["0"]["rng_python"]
                payload["rng_torch"] = rng_by_rank["0"]["rng_torch"]

    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


# ==========================================
# 8. Main Training Loop
# ==========================================
def main():
    maybe_relaunch_with_torchrun()

    session_start = time.time()
    is_distributed, rank, local_rank, world_size = init_distributed()
    is_main = rank == 0
    sampler: Optional[JLFMBatchSampler] = None

    try:
        if not is_distributed and torch.cuda.is_available() and torch.cuda.device_count() > 1:
            print(
                f"[WARN] Detected {torch.cuda.device_count()} GPUs, but running on 1 GPU. "
                "Run `!torchrun --standalone --nproc_per_node=2 /kaggle/working/train_jlfm_100m.py`.",
                flush=True,
            )

        cfg = build_stage_config(TRAINING_STAGE)
        if cfg.max_seq_len > 1024 and cfg.hf_repo_id == HF_REPO_ID:
            raise ValueError(
                "Safety guard: Stage-2 long-context run must target a NEW hf_repo_id "
                "(not jlfm-100m-base) so Stage-1 val_cache & best.pt are never overwritten."
            )
        if cfg.global_grad_accum_steps % world_size != 0:
            raise ValueError(
                f"global_grad_accum_steps ({cfg.global_grad_accum_steps}) must be divisible "
                f"by world_size ({world_size})."
            )
        local_grad_accum = cfg.global_grad_accum_steps // world_size

        if torch.cuda.is_available():
            cfg.device = f"cuda:{local_rank}"
            device_type = "cuda"
        else:
            cfg.device = "cpu"
            device_type = "cpu"

        if is_main:
            os.makedirs(cfg.ckpt_dir, exist_ok=True)
        barrier(is_distributed, local_rank)

        random.seed(cfg.seed + rank)
        torch.manual_seed(cfg.seed + rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(cfg.seed + rank)
            torch.set_float32_matmul_precision("high")

        use_amp = device_type == "cuda"
        use_bf16 = False
        if use_amp:
            major, _ = torch.cuda.get_device_capability(local_rank)
            use_bf16 = major >= 8
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_scaler = use_amp and not use_bf16

        hf_token = get_hf_token(is_main=is_main)
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token
        if is_main and cfg.push_to_hf and not hf_token:
            print("[HF Auth WARN] push_to_hf=True but no valid HF_TOKEN found.", flush=True)

        log_r0(
            f"[Setup] Stage: {cfg.stage_name} | Repo: {cfg.hf_repo_id} | DDP: {is_distributed} | World: {world_size} | "
            f"AMP: {amp_dtype if use_amp else 'fp32'} | SeqLen: {cfg.max_seq_len} (RoPE={cfg.rope_mode}) | "
            f"ChunkCE: {cfg.chunk_ce_size} | GradCkpt: {cfg.use_grad_checkpoint} | "
            f"StreamSeed: {cfg.stream_seed} (buf={cfg.shuffle_buffer_size}, nativeShard={cfg.use_native_shard}) | "
            f"Eval/Save/HF-Pt/Squash: {cfg.eval_every}/{cfg.save_every}/{cfg.hf_upload_every}/{cfg.hf_squash_every}",
            is_main,
        )

        # 1. Verify HF write access, pull checkpoints & warm tokenizer cache
        val_cache_uploaded = False
        tokenizer = None
        pull_tok_ok = 1
        if is_main:
            try:
                remote_files = None
                if cfg.push_to_hf and hf_token:
                    remote_files = verify_hf_write_access(cfg, hf_token)
                val_cache_uploaded = pull_checkpoints_from_hf(cfg, hf_token, remote_files=remote_files)
                tokenizer = load_and_verify_tokenizer(
                    cfg.tokenizer_repo, token=hf_token, local_files_only=False, is_main=True
                )
            except Exception as e:
                print(f"[Setup ERROR r0] {type(e).__name__}: {e}", flush=True)
                pull_tok_ok = 0

        if broadcast_int(pull_tok_ok, cfg.device, is_distributed, src=0) < 1:
            raise RuntimeError("Rank 0 HF verify, checkpoint pull, or tokenizer download failed.")

        barrier(is_distributed, local_rank)

        rank_tok_ok = 1
        if not is_main:
            try:
                tokenizer = load_and_verify_tokenizer(
                    cfg.tokenizer_repo, token=None, local_files_only=True, is_main=False
                )
            except Exception as e:
                print(f"[Setup ERROR r{rank}] {type(e).__name__}: {e}", flush=True)
                rank_tok_ok = 0

        if reduce_scalar(float(rank_tok_ok), cfg.device, is_distributed, op=dist.ReduceOp.MIN) < 0.5:
            raise RuntimeError("A worker rank failed to load cached tokenizer.")

        cfg.vocab_size = len(tokenizer)
        eos_id = tokenizer.eos_token_id
        exclusions = build_penalty_exclusions(tokenizer)
        barrier(is_distributed, local_rank)

        # 2. Preflight sources, validate/build val_cache.pt & compute val-doc hash shield
        sources = get_sources(cfg)
        val_rebuilt_flag = 0
        data_setup_ok = 1
        if is_main:
            try:
                preflight_check_sources(sources, cfg.require_permissive_code, token=hf_token)
                val_rebuilt_flag = (
                    1 if build_or_validate_val_cache_r0(cfg, sources, tokenizer, token=hf_token) else 0
                )
            except Exception as e:
                print(f"[Data Setup ERROR r0] {type(e).__name__}: {e}", flush=True)
                data_setup_ok = 0

        if broadcast_int(data_setup_ok, cfg.device, is_distributed, src=0) < 1:
            raise RuntimeError("Rank 0 preflight or val-cache build failed.")

        val_rebuilt = bool(broadcast_int(val_rebuilt_flag, cfg.device, is_distributed, src=0))
        barrier(is_distributed, local_rank)

        val_tensors, val_doc_skips = load_val_cache(cfg)
        exclude_hashes_by_domain: Dict[str, Set[str]] = {}
        if cfg.exclude_val_hashes and cfg.shuffle_buffer_size > 0:
            if is_main:
                exclude_hashes_by_domain = collect_val_exclude_hashes_r0(
                    cfg, sources, val_doc_skips, token=hf_token
                )
            exclude_hashes_by_domain = broadcast_obj(exclude_hashes_by_domain, is_distributed, src=0) or {}

        if is_main:
            if val_rebuilt:
                val_cache_uploaded = False
            log_val_compression_stats(val_tensors, tokenizer)

        # 3. Build model & optimizer
        model = JLFM(cfg).to(cfg.device)
        startup_eval_sanity_check(model, val_tensors, cfg, device_type, amp_dtype, use_amp, eos_id)
        log_r0(
            f"[Sanity Check] Eval forward + 2-tok generate OK | yarn_mscale={model.config.yarn_mscale:.4f}",
            is_main,
        )

        total_params = sum(p.numel() for p in model.parameters())
        emb_params = model.token_emb.weight.numel()
        eff_batch_tokens = cfg.batch_size * local_grad_accum * world_size * cfg.max_seq_len
        log_r0(
            f"[Model] JLFM-100M | Total: {total_params/1e6:.2f}M | Non-Emb: {(total_params - emb_params)/1e6:.2f}M | "
            f"Attn Layers: {list(cfg.attn_layers)} | Per-GPU BS: {cfg.batch_size} | "
            f"Local Accum: {local_grad_accum} | Global Eff Batch: {eff_batch_tokens:,} tok/step",
            is_main,
        )

        optimizer = build_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        start_step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        rank_skips = {s["name"]: 0 for s in sources} if cfg.shuffle_buffer_size > 0 else dict(val_doc_skips)
        rank_epochs = {s["name"]: 0 for s in sources}
        last_known_offsets_by_rank: Dict[str, Dict[str, int]] = {
            str(r): dict(rank_skips) for r in range(world_size)
        }
        last_known_epochs_by_rank: Dict[str, Dict[str, int]] = {
            str(r): dict(rank_epochs) for r in range(world_size)
        }

        has_ckpt_flag = 1 if (is_main and os.path.exists(cfg.latest_ckpt)) else 0
        has_ckpt = bool(broadcast_int(has_ckpt_flag, cfg.device, is_distributed, src=0))

        # Brand-new Stage-2 run: initialize weights from finished Stage-1 repo
        if not has_ckpt and cfg.source_repo_id:
            init_path = os.path.join(cfg.ckpt_dir, "_stage_init_source.pt")
            dl_ok = 1
            if is_main:
                try:
                    print(f"[Stage-2 Init] Downloading {cfg.source_ckpt_file} from {cfg.source_repo_id}...", flush=True)
                    src_cached = hf_hub_download(
                        repo_id=cfg.source_repo_id,
                        filename=cfg.source_ckpt_file,
                        repo_type="model",
                        token=hf_token,
                    )
                    shutil.copy2(src_cached, init_path)
                except Exception as e:
                    print(f"[Stage-2 Init ERROR] {e}", flush=True)
                    dl_ok = 0
            if broadcast_int(dl_ok, cfg.device, is_distributed, src=0) < 1:
                raise RuntimeError("Stage-2 base weight download failed.")
            barrier(is_distributed, local_rank)

            src_ckpt = torch.load(init_path, map_location="cpu", weights_only=True)
            model.load_state_dict(strip_prefixes(src_ckpt["model_state_dict"]), strict=True)
            del src_ckpt
            gc.collect()
            barrier(is_distributed, local_rank)
            if is_main and os.path.exists(init_path):
                os.remove(init_path)
            log_r0(
                f"[Stage-2 Init] Loaded Stage-1 weights cleanly (strict=True). "
                f"Starting fresh AdamW at step 0 -> {cfg.max_seq_len} tokens ({cfg.rope_mode}).",
                is_main,
            )

        elif has_ckpt:
            log_r0(f"[Resume] Loading checkpoint {cfg.latest_ckpt} on {world_size} rank(s)...", is_main)
            ckpt = torch.load(cfg.latest_ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(strip_prefixes(ckpt["model_state_dict"]), strict=True)
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if use_scaler and ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_step = int(ckpt["step"])
            tokens_seen = int(ckpt.get("tokens_seen", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            saved_stream_seed = ckpt.get("stream_seed", None)
            saved_offsets_by_rank = ckpt.get("stream_offsets_by_rank")
            saved_epochs_by_rank = ckpt.get("stream_epochs_by_rank", {})

            if val_rebuilt:
                log_r0("[Resume WARN] Val cache was rebuilt — resetting stream offsets & best_val_loss.", is_main)
                best_val_loss = float("inf")
                rank_skips = {s["name"]: 0 for s in sources} if cfg.shuffle_buffer_size > 0 else dict(val_doc_skips)
                rank_epochs = {s["name"]: 0 for s in sources}
            elif cfg.reset_stream_on_seed_change and saved_stream_seed != cfg.stream_seed:
                log_r0(
                    f"[Resume] stream_seed changed ({saved_stream_seed} -> {cfg.stream_seed}): "
                    "escaping old shard order -> fresh shuffled shards (val_cache preserved).",
                    is_main,
                )
                rank_skips = {s["name"]: 0 for s in sources} if cfg.shuffle_buffer_size > 0 else dict(val_doc_skips)
                rank_epochs = {s["name"]: 0 for s in sources}
            elif cfg.shuffle_buffer_size > 0 and cfg.reshuffle_on_resume:
                prev_ep = saved_epochs_by_rank.get(str(rank), {}) if isinstance(saved_epochs_by_rank, dict) else {}
                rank_epochs = {s["name"]: int(prev_ep.get(s["name"], 0)) + 1 for s in sources}
                rank_skips = {s["name"]: 0 for s in sources}
                log_r0(
                    f"[Resume] Shuffled resume: rotating epochs -> {rank_epochs} "
                    "(avoids slow buffered skip).",
                    is_main,
                )
            else:
                if isinstance(saved_offsets_by_rank, dict) and str(rank) in saved_offsets_by_rank:
                    rank_skips = dict(saved_offsets_by_rank[str(rank)])
                else:
                    rank_skips = dict(ckpt.get("stream_offsets", val_doc_skips))
                if isinstance(saved_epochs_by_rank, dict) and str(rank) in saved_epochs_by_rank:
                    rank_epochs = dict(saved_epochs_by_rank[str(rank)])
                log_r0(f"[Resume] Sequential offsets (rank 0): {rank_skips}", is_main)

            last_known_offsets_by_rank = {str(r): dict(rank_skips) for r in range(world_size)}
            last_known_epochs_by_rank = {str(r): dict(rank_epochs) for r in range(world_size)}

            rng_by_rank = ckpt.get("rng_by_rank", {})
            if isinstance(rng_by_rank, dict) and str(rank) in rng_by_rank:
                r_state = rng_by_rank[str(rank)]
                if "rng_python" in r_state:
                    random.setstate(r_state["rng_python"])
                if "rng_torch" in r_state:
                    torch.set_rng_state(r_state["rng_torch"].cpu())
                if torch.cuda.is_available() and "rng_cuda" in r_state:
                    torch.cuda.set_rng_state(r_state["rng_cuda"].cpu())
            elif is_main:
                if "rng_python" in ckpt:
                    random.setstate(ckpt["rng_python"])
                if "rng_torch" in ckpt:
                    torch.set_rng_state(ckpt["rng_torch"].cpu())

            del ckpt
            gc.collect()
            barrier(is_distributed, local_rank)
            log_r0(
                f"[Resume] Resumed at step {start_step:,} | Tokens seen: {tokens_seen/1e6:.1f}M | "
                f"Best Val: {best_val_loss:.4f} | SavedSeed: {saved_stream_seed}",
                is_main,
            )

        if start_step >= cfg.max_steps:
            log_r0(f"[Done] Training already reached max_steps ({cfg.max_steps:,}). Nothing to run.", is_main)
            return

        if cfg.use_compile and hasattr(torch, "compile"):
            log_r0("[Compile] Running torch.compile...", is_main)
            model = torch.compile(model)

        if is_distributed:
            model = DDP(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=False,
            )

        sampler = JLFMBatchSampler(
            sources, tokenizer, cfg,
            skips=rank_skips, epochs=rank_epochs,
            exclude_hashes_by_domain=exclude_hashes_by_domain,
            rank=rank, world_size=world_size, token=hf_token,
        )

        stop_requested = False
        sigint_count = 0

        def _handle_stop(signum, frame):
            nonlocal stop_requested, sigint_count
            if signum == signal.SIGINT:
                sigint_count += 1
                if sigint_count >= 2:
                    raise KeyboardInterrupt
            stop_requested = True
            log_r0(f"\n[Signal] Caught signal {signum}. Saving & uploading after current step...", is_main)

        signal.signal(signal.SIGTERM, _handle_stop)
        signal.signal(signal.SIGINT, _handle_stop)

        t_log = time.time()
        tokens_since_log = 0
        completed_step = start_step
        next_hf_upload_step = ((start_step // cfg.hf_upload_every) + 1) * cfg.hf_upload_every
        next_squash_step = (
            ((start_step // cfg.hf_squash_every) + 1) * cfg.hf_squash_every
            if cfg.hf_squash_every > 0 else 0
        )
        best_dirty = False
        max_session_sec = cfg.max_session_hours * 3600.0

        try:
            for step in range(start_step + 1, cfg.max_steps + 1):
                lr = get_lr(step, cfg)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                model.train()
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                local_step_tokens = 0

                for micro in range(local_grad_accum):
                    is_last_micro = micro == (local_grad_accum - 1)
                    sync_ctx = (
                        contextlib.nullcontext()
                        if (not is_distributed or is_last_micro)
                        else model.no_sync()
                    )
                    x, y = sampler.next_batch()
                    x = x.to(cfg.device, non_blocking=True)
                    y = y.to(cfg.device, non_blocking=True)

                    with sync_ctx:
                        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                            _, loss = model(x, y)
                            loss_scaled = loss / local_grad_accum
                        scaler.scale(loss_scaled).backward()

                    accum_loss += loss.item() / local_grad_accum
                    local_step_tokens += x.numel()

                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
                scaler.step(optimizer)
                scaler.update()

                global_loss = reduce_scalar(accum_loss, cfg.device, is_distributed, op=dist.ReduceOp.AVG)
                global_step_tokens = int(
                    reduce_scalar(float(local_step_tokens), cfg.device, is_distributed, op=dist.ReduceOp.SUM)
                )

                completed_step = step
                tokens_seen += global_step_tokens
                tokens_since_log += global_step_tokens
                did_heavy_io = False

                if is_main and (step % cfg.log_every == 0 or step == start_step + 1):
                    dt = max(1e-6, time.time() - t_log)
                    tok_per_sec = tokens_since_log / dt
                    elapsed_h = (time.time() - session_start) / 3600.0
                    vram_str = ""
                    if torch.cuda.is_available():
                        peak_gb = torch.cuda.max_memory_allocated(local_rank) / (1024 ** 3)
                        vram_str = f" | VRAM: {peak_gb:.1f}GB"
                    skip_tag = " | SKIP" if not math.isfinite(grad_norm) else ""
                    print(
                        f"Step {step:6d}/{cfg.max_steps} | Loss: {global_loss:.4f} | "
                        f"GNorm: {grad_norm:.2f} | LR: {lr:.2e} | "
                        f"Tok/s: {tok_per_sec:,.0f} | Seen: {tokens_seen/1e6:.1f}M | "
                        f"Time: {elapsed_h:.2f}h{vram_str}{skip_tag}",
                        flush=True,
                    )
                    t_log = time.time()
                    tokens_since_log = 0

                is_final = step == cfg.max_steps
                is_first_eval = cfg.first_eval_step > 0 and step == cfg.first_eval_step and start_step < cfg.first_eval_step
                did_eval = False
                if (step % cfg.eval_every == 0) or is_first_eval or is_final:
                    did_eval = True
                    did_heavy_io = True
                    raw_model = unwrap_model(model)
                    val_avg, val_doms, early_0_1k, late_1k_end = evaluate_per_domain_ddp(
                        raw_model, val_tensors, cfg, device_type, amp_dtype, use_amp,
                        rank, world_size, is_distributed,
                    )
                    if is_main:
                        dom_str = " | ".join(f"{k[:2]}:{v:.3f}" for k, v in val_doms.items())
                        pos_str = (
                            f" | 0-1K:{early_0_1k:.3f} 1K+:{late_1k_end:.3f}"
                            if early_0_1k is not None and late_1k_end is not None else ""
                        )
                        print(f"\n=== Eval Step {step} | Avg Val: {val_avg:.4f} ({dom_str}){pos_str} ===", flush=True)

                        record = {
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "train_loss": round(global_loss, 4),
                            "val_avg": round(val_avg, 4),
                            "val_domains": {k: round(v, 4) for k, v in val_doms.items()},
                            "lr": lr,
                            "world_size": world_size,
                            "stream_seed": cfg.stream_seed,
                        }
                        if early_0_1k is not None and late_1k_end is not None:
                            record["val_early_0_1k"] = round(early_0_1k, 4)
                            record["val_late_1k_end"] = round(late_1k_end, 4)
                        with open(cfg.metrics_log, "a", encoding="utf-8") as f:
                            f.write(json.dumps(record) + "\n")

                    is_new_best = bool(
                        broadcast_int(1 if (is_main and val_avg < best_val_loss) else 0, cfg.device, is_distributed, src=0)
                    )
                    if is_new_best:
                        best_val_loss = val_avg
                        offsets_by_rank, epochs_by_rank, _ = gather_rank_states(
                            sampler, is_distributed, is_main, world_size
                        )
                        if is_main:
                            last_known_offsets_by_rank = offsets_by_rank
                            last_known_epochs_by_rank = epochs_by_rank
                            save_checkpoint_r0(
                                cfg.best_ckpt, model, optimizer, scaler, cfg,
                                completed_step, tokens_seen, best_val_loss,
                                offsets_by_rank, epochs_by_rank=epochs_by_rank,
                                rng_by_rank=None, world_size=world_size, full_state=False,
                            )
                            best_dirty = True
                            print(f"  [BEST] Saved new best model -> {cfg.best_ckpt} (Val {best_val_loss:.4f})", flush=True)

                    if is_main and (cfg.enable_eval_generation or is_final):
                        generate_and_log_samples_r0(
                            raw_model, tokenizer, cfg, completed_step, tokens_seen,
                            device_type, amp_dtype, use_amp, eos_id, exclusions,
                        )
                    if is_main:
                        print(flush=True)
                    barrier(is_distributed, local_rank)

                local_session_limit = (time.time() - session_start) >= max_session_sec
                session_limit_hit = reduce_scalar(
                    1.0 if local_session_limit else 0.0, cfg.device, is_distributed, op=dist.ReduceOp.MAX
                ) > 0.5
                agreed_stop_sig = reduce_scalar(
                    1.0 if stop_requested else 0.0, cfg.device, is_distributed, op=dist.ReduceOp.MAX
                ) > 0.5

                need_local_save = (step % cfg.save_every == 0) or agreed_stop_sig or session_limit_hit or is_final
                need_hf_ckpt_upload = cfg.push_to_hf and (
                    step >= next_hf_upload_step or agreed_stop_sig or session_limit_hit or is_final
                )
                need_hf_logs_upload = cfg.push_to_hf and cfg.hf_upload_logs_every_eval and did_eval

                if need_local_save or need_hf_ckpt_upload:
                    did_heavy_io = True
                    offsets_by_rank, epochs_by_rank, rng_by_rank = gather_rank_states(
                        sampler, is_distributed, is_main, world_size
                    )
                    if is_main:
                        last_known_offsets_by_rank = offsets_by_rank
                        last_known_epochs_by_rank = epochs_by_rank
                        save_checkpoint_r0(
                            cfg.latest_ckpt, model, optimizer, scaler, cfg,
                            completed_step, tokens_seen, best_val_loss,
                            offsets_by_rank, epochs_by_rank=epochs_by_rank,
                            rng_by_rank=rng_by_rank, world_size=world_size, full_state=True,
                        )
                        print(f"[Saved] {cfg.latest_ckpt} (step {completed_step:,})", flush=True)

                if need_hf_ckpt_upload or need_hf_logs_upload:
                    did_heavy_io = True
                    if is_main:
                        reason = (
                            "final" if is_final
                            else "session-limit" if session_limit_hit
                            else "signal" if agreed_stop_sig
                            else "scheduled" if need_hf_ckpt_upload
                            else "logs"
                        )
                        ok = upload_bundle_to_hf(
                            cfg, hf_token, completed_step, tokens_seen, best_val_loss,
                            total_params, world_size,
                            include_latest=need_hf_ckpt_upload,
                            include_best=(need_hf_ckpt_upload and best_dirty),
                            include_val_cache=not val_cache_uploaded,
                            reason=reason,
                        )
                        if ok:
                            val_cache_uploaded = True
                            if need_hf_ckpt_upload:
                                best_dirty = False
                                if (
                                    cfg.hf_squash_every > 0
                                    and (step >= next_squash_step or is_final)
                                ):
                                    squash_hf_history(cfg, hf_token, completed_step)
                                    next_squash_step = ((completed_step // cfg.hf_squash_every) + 1) * cfg.hf_squash_every
                    if need_hf_ckpt_upload:
                        next_hf_upload_step = ((completed_step // cfg.hf_upload_every) + 1) * cfg.hf_upload_every
                    barrier(is_distributed, local_rank)

                if did_heavy_io:
                    t_log = time.time()
                    tokens_since_log = 0

                if agreed_stop_sig or session_limit_hit:
                    if session_limit_hit:
                        log_r0(f"[Session Limit] Reached {cfg.max_session_hours}h safety limit. Stopping cleanly.", is_main)
                    break

        except KeyboardInterrupt:
            if is_main:
                print("\n[Interrupt] Force exit caught — saving rank-0 emergency checkpoint...", flush=True)
                save_checkpoint_r0(
                    cfg.latest_ckpt, model, optimizer, scaler, cfg,
                    completed_step, tokens_seen, best_val_loss,
                    last_known_offsets_by_rank,
                    epochs_by_rank=last_known_epochs_by_rank,
                    rng_by_rank=None, world_size=world_size, full_state=True,
                )
                upload_bundle_to_hf(
                    cfg, hf_token, completed_step, tokens_seen, best_val_loss,
                    total_params, world_size,
                    include_latest=True,
                    include_best=best_dirty,
                    include_val_cache=not val_cache_uploaded,
                    reason="interrupt",
                )
                print(f"[Saved] Emergency checkpoint -> {cfg.latest_ckpt}", flush=True)
    finally:
        if sampler is not None:
            sampler.close()
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    main()
