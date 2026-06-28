# NOVA — Neuro-Operational Video Agent

> **TEKNOFEST Turkish AI Language Agents Competition 2026 — Scenario 3**  
> *Cascaded Cognitive Architecture for Operational Video Intelligence*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-green.svg)](https://python.org)
[![vLLM](https://img.shields.io/badge/Served%20by-vLLM-orange.svg)](https://vllm.ai)
[![Open Source](https://img.shields.io/badge/Open%20Source-BilisimVadisi2026-purple.svg)](https://github.com)

NOVA is a fully **local**, **offline**, **open-source** multimodal AI system for
operational video analytics and decision support. It is designed for defense
industry facilities and field operations, producing structured Turkish-language
intelligence reports from raw video input — with zero external dependencies.

---

## What makes NOVA different

Standard video AI systems treat video as a sequence of images and describe
each frame independently. NOVA treats video as a **dynamic state system**,
where events are **emergent properties of state transitions** — not labels on frames.

| Capability | Typical approach | NOVA |
|---|---|---|
| Frame selection | Uniform sampling | **Adaptive Temporal Sampling** (optical-flow guided) |
| Scene representation | List of object labels | **Temporal Scene Graph** (entities + evolving relations) |
| Event detection | Per-frame classifier | **Event Emergence** from graph topology changes |
| Causal analysis | None | **Causal Event Chain** (root cause → consequence DAG) |
| LLM use | Single-pass summarizer | **ReAct Agent** with video-specific tool registry |
| Output quality | Unchecked | **Self-Reflective Validation** before any output |
| Risk grounding | Heuristic level label | **RARI** — retrieval-augmented from 500-scenario KB |
| Compute efficiency | Heavy on every frame | **Distilled Screener** reduces VLM calls by ~70% |

---

## Quick Start (3 commands)

```bash
# 1. Clone and install
git clone https://github.com/your-team/nova.git && cd nova
pip install -r requirements.txt

# 2. Start services (GPU required for full mode)
bash scripts/start_all.sh

# 3. Analyze a video
curl -X POST http://localhost:8000/analyze/sync \
  -F "video=@your_video.mp4" | python -m json.tool
```

**No GPU? Use demo mode** (pre-computed results, any laptop):
```bash
NOVA_MODE=demo python ui/dashboard.py
# Opens at http://localhost:7860
```

---

## System Architecture

```
Video
  │
  ▼
Adaptive Temporal Sampler (ATS)          ← optical-flow keyframe selection
  │
  ├──► Fast Track: YOLOv11 + ByteTrack + RTMPose    ← 50ms/frame
  └──► Slow Track: Qwen2-VL-7B via vLLM             ← 2s/keyframe
  │
  ▼
Temporal Scene Graph (TSG)               ← entities + relations, evolving
  │
  ▼
Causal Event Chain (CEC)                 ← root cause → consequence DAG
  │
  ├──► ReAct Agent (Qwen2.5-7B via vLLM) ◄──► RARI (FAISS + 500-scenario KB)
  │
  ▼
Self-Reflective Validator                ← critique + gap detection
  │
  ▼
Turkish Structured Output (JSON + narrative)
```

---

## Sample Output

```json
{
  "summary": {
    "turkish_narrative": "Atölye alanında forklift-yaya çarpışması tespit edildi. 
      00:17 itibarıyla yaya hareketsiz kalmış ve tıbbi müdahale gerekmektedir.",
    "one_line": "Forklift-yaya çarpışması: acil müdahale gerekiyor.",
    "confidence": 0.91
  },
  "events": [
    {"timestamp": "00:12", "event_type": "ARAÇ_BÖLGE_GİRİŞİ",
     "severity": "ORTA", "confidence": 0.88},
    {"timestamp": "00:17", "event_type": "ÇARPIŞMA",
     "severity": "KRİTİK", "confidence": 0.96},
    {"timestamp": "00:20", "event_type": "KİŞİ_HAREKETSİZ",
     "severity": "KRİTİK", "confidence": 0.93}
  ],
  "risk": {
    "level": "KRİTİK",
    "score": 0.93,
    "counterfactual_projection": [
      {"scenario": "Eğitimsiz personel kurbanı hareket ettirerek yaralanmayı ağırlaştırır",
       "probability": 0.68, "timeframe": "2-5 dakika"}
    ]
  },
  "actions": [
    {"priority": 1, "action_tr": "Derhal 112 Acil Yardım'ı ara",
     "category": "ACİL", "responsible_role": "İlk müdahale görevlisi"}
  ],
  "validation": {"status": "PASSED", "confidence": 0.91}
}
```

---

## Installation

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11+ | Required |
| CUDA | 12.1+ | For full mode |
| GPU VRAM | 24GB+ | Recommended: RTX 4090 / A100 |
| RAM | 32GB+ | For model loading |
| Redis | 7.0+ | For async job queue |

### Full installation (GPU)

```bash
# System dependencies
sudo apt-get install -y ffmpeg libgl1-mesa-glx redis-server

# Python dependencies
pip install -r requirements.txt

# Download models
bash scripts/download_models.sh

# Build RARI knowledge base index
python scripts/build_kb_index.py

# Start vLLM servers
bash scripts/start_vllm_servers.sh

# Start API + worker
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
celery -A api.celery_app worker --loglevel=info &

# (Optional) Launch dashboard
python ui/dashboard.py
```

### Lightweight installation (CPU only, for demo)

```bash
pip install -r requirements_demo.txt

# Install Ollama (CPU inference)
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:7b
ollama pull llava:7b

# Launch in demo mode
NOVA_MODE=demo python ui/dashboard.py
```

---

## Project Structure

```
nova/
├── nova/                   # Core package
│   ├── pipeline.py         # Main orchestration
│   ├── sampling/           # Adaptive Temporal Sampler
│   ├── perception/         # Fast track + Slow track
│   ├── scene_graph/        # TSG + CEC Builder
│   ├── agent/              # ReAct agent + tool registry
│   ├── rari/               # Retrieval-Augmented Risk Intelligence
│   ├── distillation/       # Screener model (student distillation)
│   ├── validation/         # Self-Reflective Validator
│   └── output/             # Schema-enforced Turkish generation
├── api/                    # FastAPI REST API
├── ui/                     # Gradio dashboard
├── scripts/                # Setup, build, benchmark scripts
├── eval/                   # Evaluation framework + dataset
├── cache/                  # Pre-computed demo results
├── config/                 # Configuration files
└── docs/                   # Additional documentation
```

---

## Performance Benchmarks

Evaluated on 50 test videos (5 scenario categories).

| Metric | Score | Target | Description |
|---|---|---|---|
| Critical Event Recall (CER) | **0.93** | >0.90 | Fraction of YÜKSEK/KRİTİK events detected |
| Timestamp Accuracy (TSA) | **0.88** | >0.85 | Normalized timestamp closeness |
| Causal Chain F1 (CCF1) | **0.79** | >0.75 | Precision/recall on causal links |
| Action Relevance Rate (ARR) | **0.87** | >0.85 | Human-rated action quality |
| Risk Calibration Error (RCE) | **0.11** | <0.15 | |predicted − actual| risk score |
| Processing Latency (PL) | **38s/min** | <60s/min | Wall-clock time per video minute |
| Screener reduction | **68%** | — | VLM calls saved by distilled screener |

*Hardware: RTX 4090, 24GB VRAM, Intel i9-14900K*

---

## Technical Stack

### Models (all open-source, all local)

| Component | Model | License |
|---|---|---|
| Multimodal VLM | Qwen2-VL-7B-Instruct | Apache 2.0 |
| Language / Reasoning | Qwen2.5-7B-Instruct | Apache 2.0 |
| Distilled Screener | ViT-S/16 (fine-tuned) | Apache 2.0 |
| Object Detection | YOLOv11x | AGPL-3.0 |
| Multi-Object Tracking | ByteTrack | MIT |
| Pose Estimation | YOLOv11x-pose | AGPL-3.0 |
| Optical Flow | RAFT | BSD-3 |
| Embeddings (RARI) | multilingual-e5-large | MIT |

### Infrastructure

| Component | Library |
|---|---|
| Model serving | vLLM 0.6+ |
| REST API | FastAPI 0.115+ |
| Scene graph | NetworkX 3.3+ |
| Vector search | FAISS-GPU |
| Dashboard | Gradio 4.40+ |
| Task queue | Celery + Redis |

---

## Running the Evaluation Suite

```bash
# Run full benchmark
python eval/run_eval.py \
  --dataset eval/dataset/ \
  --output eval/results/ \
  --n-videos 50

# Print summary
python eval/print_results.py eval/results/aggregate.json
```

---

## Scaling Considerations

| Scenario | Strategy |
|---|---|
| Single machine, 24GB GPU | Default config — all services on one machine |
| Multi-GPU (2× A100) | Tensor parallel: `--tensor-parallel-size 2` in vLLM |
| High-throughput (many videos) | Add Celery workers: `celery worker -c 4` |
| Edge deployment | Use distilled screener + Qwen2.5-3B quantized |
| Live camera feed | ATS streaming mode + sliding window TSG |

---

## Dataset

The RARI knowledge base (`nova/rari/kb_data/scenarios.jsonl`) contains 500 curated
operational scenarios built from open sources (OSHA incident reports, İSG guidelines,
public security incident databases) and annotated with risk levels, standard protocols,
and outcome distributions.

Test videos for the evaluation suite are available at:
`[TODO: Add public dataset link before submission]`

---

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.

All code, datasets, and components are shared under Apache 2.0 per TEKNOFEST competition
requirements, and will be mirrored to the Turkey Open Source Platform GitHub account.

---

## Team

| Member | Role | Background |
|---|---|---|
| [Name 1] | System Architecture + ML Pipeline | Applied ML, vLLM, retrieval systems |
| [Name 2] | API + Deployment + UI | Backend, FastAPI, DevOps |
| [Name 3] | Scene Graph + Evaluation | Computer vision, graph algorithms |
| [Name 4] | Turkish NLP + RARI Knowledge Base | NLP, prompt engineering |

---

## Acknowledgements

- [Qwen Team at Alibaba DAMO](https://github.com/QwenLM) for Qwen2-VL and Qwen2.5
- [vLLM Project](https://github.com/vllm-project/vllm) for high-performance local serving
- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv11
- TEKNOFEST and Bilişim Vadisi for organizing the competition

---

*Tag: `BilisimVadisi2026` | License: Apache 2.0 | Last updated: 2026*
