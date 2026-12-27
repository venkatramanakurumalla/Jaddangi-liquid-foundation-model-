<div align="center">

# JLFM-100M: Multilingual Hybrid Language Model

**A 106.6M-parameter LFM2-style Hybrid Decoder (8 ShortConv + 4 GQA) for English, Telugu, Hindi, and Python — trained from scratch on $0 free-tier compute.**

[![Hugging Face Base](https://img.shields.io/badge/🤗%20Hugging%20Face-jlfm--100m--base-blue)](https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-100m-base)
[![Hugging Face 8K](https://img.shields.io/badge/🤗%20Hugging%20Face-jlfm--100m--8k-brightgreen)](https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-100m-8k)
[![Tokenizer](https://img.shields.io/badge/🤗%20Tokenizer-jlfm--32k-orange)](https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-32k-tokenizer)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Context](https://img.shields.io/badge/Context-8%2C192%20Tokens%20(YaRN)-purple)](#stage-2-8k-long-context-extension-yarn)

</div>

---

## Highlights

* **Hybrid Edge-First Architecture:** Combines **8 double-gated causal depthwise ShortConv layers** (`kernel_size=3`) with **4 Grouped-Query Attention (GQA) layers** (`[2, 5, 8, 11]`), achieving a **12× smaller KV cache** than standard Multi-Head Attention (**3.0 MB at 1K**, **24.0 MB at 8K** in FP16) plus a fixed **24 KiB** $O(1)$ convolution state.
* **Beats 4.6× Larger Models on Indic Quality & Speed:** On FLORES-200 and SIB-200, **JLFM-100M** outperforms **Qwen2.5-0.5B (494M)** by **44% on Telugu BPB**, **27% on Hindi BPB**, **+29.5 pts on Telugu SIB-200**, and **+19.6 pts on Hindi SIB-200**, while generating Telugu **7.7× faster in words/sec** (and **17.4× faster** than SmolLM2-135M).
* **Verified 8K Long-Context Scaling (Zero Forgetting):** Extended from 1,024 to **8,192 tokens** via YaRN (`s=8`, `mscale=1.2079`), achieving **100% 4-way passkey retrieval** across the entire 1K–8K Telugu NIAH grid while sustaining **101.5–105.0 tok/s** on a Tesla T4 using just **264 MB peak VRAM**.
* **$0 Free-Tier Reproducibility:** Pre-trained from scratch on **2.1B tokens** (Chinchilla-optimal ~20 tok/param) in ~20 hours on free Kaggle dual T4 GPUs (~30.7K tok/s, 9.2 GB VRAM/GPU).

---

## Model Family & Checkpoints

| Model | Params | Context | RoPE / Scaling | Status | Hugging Face Repo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **JLFM-32K Tokenizer** | 32,768 vocab | — | BPE (Indic-balanced) | Released | [`jlfm-32k-tokenizer`](https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-32k-tokenizer) |
| **JLFM-100M-Base** | 106.61M | 1,024 | Standard RoPE ($\theta=10^4$) | Released | [`jlfm-100m-base`](https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-100m-base) |
| **JLFM-100M-8K** | 106.61M | 8,192 | YaRN ($s=8$, `mscale=1.2079`) | Released | [`jlfm-100m-8k`](https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-100m-8k) |
| **JLFM-376M-8K** | 376.00M | 8,192 | 2× Net2Net Width Expansion | Init Verified | *Research Branch* |

---

## Architecture Overview

JLFM-100M is a **Hybrid Gated Short-Convolution + Grouped-Query Attention Decoder** inspired by Liquid AI's LFM2 family. Unlike recurrent State Space Models (SSMs), ShortConv layers map cleanly to standard SIMD/GPU `Conv1d` kernels and avoid multiplicative quantization error on edge INT4/INT8 runtimes, while sparse GQA layers preserve exact global retrieval.

| Component | Specification |
| :--- | :--- |
| **Total Parameters** | **106.61M** (81.44M non-embedding + 25.17M weight-tied embeddings) |
| **Layers** | **12** (8 `JLFMShortConv` + 4 `JLFMGQAAttention` at indices `2, 5, 8, 11`) |
| **Hidden Dimension (`d_model`)** | `768` |
| **Attention Heads** | `12` Query heads / `3` KV heads (`head_dim = 64`, 4:1 GQA) |
| **ShortConv Kernel** | Causal depthwise `Conv1d`, `kernel_size = 3`, double multiplicative gating (`b_gate`, `c_gate`) |
| **FFN** | `SwiGLU` (`hidden_dim = 2048`) |
| **Normalization** | `RMSNorm` + `QK-Norm` |
| **Positional Embeddings** | `RoPE` (1K base) $\rightarrow$ `YaRN` (8K Stage-2) |
| **Domain Tags** | `<\|en\|>\n`, `<\|te\|>\n`, `<\|hi\|>\n`, `<\|code\|>\n`, `<\|endoftext\|>` |

### Memory & Deployment Footprint

| Precision | Weight Size | 1K KV Cache | 8K KV Cache | Target Hardware |
| :--- | :---: | :---: | :---: | :--- |
| **FP32** | ~426 MB | 6.0 MB | 48.0 MB | Laptop/Desktop CPU, Colab, Kaggle |
| **FP16 / BF16** | ~213 MB | **3.0 MB** | **24.0 MB** | Mobile GPU/NPU, T4 GPU (264 MB peak @ 8K) |
| **INT8** | ~107 MB | 3.0 MB | 24.0 MB | Android/iOS CPU, WASM/WebGPU, CPU servers |
| **INT4 / Q4** | ~55–65 MB | 3.0 MB | 24.0 MB | Bundled mobile APKs, offline edge devices |

---

## Benchmarks

Evaluated on **Colab Tesla T4 (FP16)** and **1-thread x86_64 CPU** across 488 unique parallel **FLORES-200** passages/language, 164 **HumanEval** Python solutions, and **SIB-200** (7-class topic classification: 701 train / 99 val / 204 test).

### 1. Multilingual Compression, Quality & Throughput

| Model | Params | Te / Hi Fertility (tok/w) ↓ | En / Te / Hi / Py BPB ↓ | SIB-200 En / Te / Hi (%) ↑ | T4 Decode (tok/s) | Te / Hi words/s ↑ | KV @ 1K / 8K ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **JLFM-100M (tagged)** | **106.6M** | **2.51 / 1.61** | 1.1986 / **0.6051** / **0.5818** / 0.9707 | 79.9 / **77.5** / **78.4** | 65.5 | **26.1 / 40.7** | **3.0 / 24.0 MB** |
| **JLFM-100M (raw)** | 106.6M | 2.51 / 1.61 | 1.3035 / 0.6435 / 0.6253 / 1.0620 | 77.9 / 77.5 / 77.5 | 65.5 | 26.1 / 40.7 | 3.0 / 24.0 MB |
| **GPT-2-124M** | 124.4M | 20.63 / 7.81 | 1.0154 / 1.7201 / 1.4493 / 1.4431 | 73.0 / 25.0 / 25.0 | 99.4 | 4.8 / 12.7 | 36.0 / 288.0 MB |
| **SmolLM2-135M** | 134.5M | 20.68 / 5.58 | 0.9265 / 1.2766 / 1.0205 / 0.6396 | 86.3 / 28.9 / 39.2 | 32.0 | 1.5 / 5.7 | 22.5 / 180.0 MB |
| **Qwen2.5-0.5B** | 494.0M | 11.38 / 4.77 | 0.9026 / 1.0813 / 0.7923 / 0.4784 | 87.8 / 48.0 / 58.8 | 38.6 | 3.4 / 8.1 | 12.0 / 96.0 MB |

* **Edge CPU (1-thread x86_64):** JLFM-100M FP32 achieves **502.0 tok/s prefill** and **23.0 tok/s decode** (9.2 Telugu words/s, 14.3 Hindi words/s). Under `torchao-int8`, JLFM-100M (**8.3 tok/s**) is nearly **2× faster** than SmolLM2-135M (4.6 tok/s, 0.2 Telugu words/s).

### 2. Stage-1 Pre-Training Convergence (2.1B Tokens)

Trained on `fineweb-edu` (35% En), `ai4bharat/sangraha` (30% Te, 20% Hi), and `codeparrot-clean` (15% Python):

| Step | Tokens Seen | Val Avg | English | Telugu | Hindi | Python Code |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 200 | 13.1M | 5.8002 | 6.4722 | 5.8596 | 5.8336 | 5.0352 |
| 5,400 | 353.9M | 2.9628 | 3.6191 | 3.2060 | 3.1454 | 1.8808 |
| 22,000 | 1.44B | 2.5890 | 3.2137 | 2.8335 | 2.7733 | 1.5355 |
| **32,000 (Final)** | **2.10B** | **2.5119** | **3.1221** *(PPL 22.7)* | **2.7480** *(PPL 15.6)* | **2.7001** *(PPL 14.9)* | **1.4773** *(PPL 4.4)* |

### 3. Stage-2 8K Long-Context Extension (YaRN)

* **Training:** 2,500 steps (~163.8M tokens) at `max_seq_len = 8192` using YaRN (`mscale = 1.2079`) and chunked cross-entropy (`chunk = 1024`).
* **Loss:** Avg Val improved `2.6352 → 2.5933` with `1K–8K` loss (`2.5895`) beating `0–1K` loss (`2.6197`).
* **Zero Short-Context Drift:** FLORES-200 Indic BPB improved post-extension (Telugu `0.6051 → 0.6029`, Hindi `0.5818 → 0.5800`).
* **Needle-in-a-Haystack (NIAH):** **100%** 4-way passkey retrieval across the entire **1K–8K Telugu grid** (100% greedy exact recall at 50% and 90% depth at 8,000 tokens) and **100%** 4-way English retrieval through 6,144 tokens.
* **Sustained 8K Decode:** **101.5–105.0 tok/s** across full 8,192-token generations on a T4 GPU in **264 MB peak VRAM**.

---

## Quickstart

### Installation

```bash
git clone https://github.com/your-username/jlfm-100m.git
cd jlfm-100m
pip install torch transformers huggingface_hub
```

### Fast Hybrid-Cache Inference (GPU or CPU)

Run `infer_jlfm_100m_8k.py` with the built-in $O(1)$ ShortConv + pre-allocated GQA KV cache engine:

```bash
# Interactive multilingual chat (English / Telugu / Hindi / Python)
python infer_jlfm_100m_8k.py --repo VenkataRamanaKurumallajaddangi/jlfm-100m-8k

# Verify cached logits match uncached forward pass
python infer_jlfm_100m_8k.py --verify-cache

# Run with CPU INT8 linear quantization (~107 MB footprint)
python infer_jlfm_100m_8k.py --device cpu --int8
```

### Prompt Formatting

Always prepend the matching domain tag for optimal perplexity and generation quality:

```text
<|en|>
Artificial intelligence is transforming edge computing because...

<|te|>
తెలుగు భాష మరియు సాహిత్యం...

<|hi|>
कृत्रिम बुद्धिमत्ता और आधुनिक विज्ञान...

<|code|>
def binary_search(arr, target):
```

---

## Repository Structure

```text
├── train_jlfm_100m.py           # Stage-1 DDP pre-training (2× T4, FusedRMSNorm, HF auto-sync)
├── train_jlfm_long_ctx.py       # Stage-2 8K YaRN long-context extension + chunked CE
├── infer_jlfm_100m_8k.py        # Hybrid-cache inference engine (UTF-8 Indic streaming + CPU INT8)
├── train_jlfm_lora_adapters.py  # Adapter-only LoRA SFT targeting ShortConv, GQA, and SwiGLU
├── merge_jlfm_lora.py           # Standalone CPU LoRA weight merger with adjustable scale
└── expand_jlfm_376m_8k.py       # Exact function-preserving 2× Net2Net / HyperCloning (106M → 376M)
```

---

## Use Cases & Honest Limitations

### Where JLFM-100M Shines (Post-SFT / LoRA)
* **Offline Indic Edge Tools:** Telugu/Hindi/English autocomplete, text normalization, classification, sentiment/spam routing, and structured JSON extraction.
* **Fast Offline RAG Retriever:** Patching ShortConv to symmetric padding and GQA to bidirectional (`is_causal=False`) turns JLFM-100M into a fast CPU Indic bi-encoder or ColBERT retriever.
* **Local SLM-First Router / Speculative Draft Model:** Acts as a low-latency local front-door router or lossless draft model for larger JLFM checkpoints sharing `jlfm-32k-tokenizer`.
* **Long-Input / Short-Output 8K Workflows:** Reading 4K–7K Telugu/English documents and extracting concise grounded answers on-device.

### Known Limitations
* **Base Model Behavior:** Released checkpoints (`jlfm-100m-base` and `jlfm-100m-8k`) are raw pre-trained base models—they perform text completion rather than instruction following until fine-tuned with SFT/LoRA.
* **Capacity Ceiling:** At 106.6M parameters, zero-shot factual Q&A from memory, multi-step math reasoning, and open-ended multi-step autonomous planning are outside the model's reliable capacity (zero-shot Belebele sits near the 25% random floor).

---

## Roadmap

- [x] Stage-1 Pre-Training (2.1B tokens, 1K context, $0 Kaggle 2× T4)
- [x] Full Publishable Benchmarks (FLORES-200 BPB, SIB-200, Belebele, CPU/GPU throughput)
- [x] Stage-2 8K Long-Context Extension (YaRN + 100% Telugu 1K–8K NIAH)
- [x] Hybrid-Cache Inference Engine + LoRA SFT & CPU Merger
- [x] Verified 2× Net2Net Expansion (`JLFM-100M-8K` $\rightarrow$ `JLFM-376M-8K`)
- [ ] Release `JLFM-100M-8K-Instruct` (Curated 40K–50K Multilingual + 8K Retention SFT)
- [ ] Release Offline Multilingual RAG Retriever (Bidirectional + InfoNCE on MIRACL / Mr. TyDi)
- [ ] Technical Report Preprint (Zenodo / arXiv)

---

## Citation

If you use JLFM-100M, its tokenizer, or its training/scaling scripts in your work, please cite:

```bibtex
@misc{kurumallajaddangi2026jlfm100m,
  title  = {JLFM-100M: Pre-Training a Multilingual Hybrid Short-Convolution and GQA Language Model for Telugu, Hindi, English, and Code Under Free-Tier Compute Constraints},
  author = {Venkata Ramana Kurumallajaddangi},
  year   = {2026},
  url    = {https://huggingface.co/VenkataRamanaKurumallajaddangi/jlfm-100m-8k}
}
```

## License

This project and all released model weights are licensed under the **MIT License**.
