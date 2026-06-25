# Paper Reading Plan

One focused paper per relevant day. Take notes in `notes/papers/` using
[paper_note_template.md](../notes/papers/paper_note_template.md). For each paper, aim to be
able to (a) state the core idea in 2 sentences, (b) sketch the architecture/algorithm, and
(c) name one limitation.

> Find canonical PDFs via arXiv / the official venue. Don't store paywalled copies in the
> repo; keep links + your own notes.

| Day | Paper(s) | Why it matters |
|----:|----------|----------------|
| 1 | Attention Is All You Need (Vaswani et al., 2017) | The transformer; attention as the core primitive |
| 4 | SASRec — Self-Attentive Sequential Recommendation (Kang & McAuley, 2018) | Causal self-attention for next-item recsys |
| 5 | BERT4Rec (Sun et al., 2019) | Bidirectional/masked sequence recommendation |
| 6 | Behavior Sequence Transformer (Chen et al., Alibaba, 2019) | Transformers over rich behavior sequences in production ranking |
| 12 | FlashAttention (Dao et al., 2022) | IO-aware exact attention; memory-linear in seq length |
| 13 | FlashAttention-3 (Shah et al., 2024) | Hardware-aware kernels; newer GPU features |
| 15 | Megatron-LM (Shoeybi et al., 2019) | Tensor/pipeline parallelism for large transformers |
| 16 | ZeRO (Rajbhandari et al., 2019/2020) | Optimizer/gradient/param sharding; FSDP's basis |
| 17 | Qwen3 Technical Report; DeepSeek-V3 | Modern open LLM architectures & training recipes |
| 18 | DeepSeek-R1; DPO (Rafailov et al., 2023) + RLHF/RLVR overview | Reasoning models & preference post-training |
| 19 | LongRoPE; MInference; KV-cache optimization surveys | Extending context length efficiently |
| 20 | Gemini 2.5; Gemma 3; Qwen3-Coder / Qwen3-Omni reports | Survey of current frontier/open systems |

## Supplementary (optional, as time allows)
- DIN / DIEN (Alibaba) — attention over behavior for CTR.
- Two-Tower / DSSM lineage — retrieval embeddings.
- GQA / MQA papers — KV-cache reduction.
- RoPE (RoFormer, Su et al., 2021) — for Day 3.
