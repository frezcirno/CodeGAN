# CodeGAN

Improving Java Code Comment Generation (Code Summarization) via Generative Adversarial Networks and Self-Critical Sequence Training (SCST).

## Overview

This repository implements sequence-level training for automatic Java code summarization on **CodeSearchNet (Java)**, built on top of a **CodeBERT + TransformerDecoder** generator (`model/codebert.py`):

- **AST + Byte-level BPE Preprocessing (`preprocess/`, `tokenizer/`, `tree_sitters/`)**: Parses Java methods with `tree-sitter-java`, splits `camelCase`/`snake_case` identifiers, normalizes literals (`<NUM>`), truncates JavaDoc to the first functional sentence, and tokenizes with Byte-level BPE (`vocab_size=50265`).
- **Upgraded CodeGAN (`train/gan_train.py`)**:
  - **On-policy Stochastic Sampling**: Uses `CodeBert.sample_predict()` with configurable temperature / top-k / top-p instead of deterministic greedy decoding.
  - **Variance-Reduced Policy Gradient**: Supports signed Advantages via `--baseline_type {greedy, batch_mean, ema, none}` and `--normalize_advantage`, using memory-efficient `torch.gather` token-normalized PG loss (`CodeBert.gan_get_loss()`).
  - **Accurate EOS Rollout Rewarding**: Assigns full-sequence discriminator scores to each sample's actual last active token rather than padding positions.
  - **Cross-Modal Discriminators (`model/cnn_cross.py`, `model/codebert_dis.py`)**:
    - `cnn_cross`: Multi-scale TextCNN with heuristic cross-modal matching `[u, v, |u - v|, u * v]` + LayerNorm/GELU MLP head and optional CodeBERT embedding initialization (`--init_dis_from_gen`).
    - `codebert`: Cross-Encoder RoBERTa/CodeBERT discriminator packing `[<s>, code, </s>, comment, </s>]` for full cross-modal self-attention.
- **Self-Critical Sequence Training (`train/scst_train.py`, `utils/rewards.py`)**:
  - Directly optimizes sentence-level smoothed **BLEU-4**, **ROUGE-L**, or **Hybrid** reward using the model's own greedy decoding score as baseline, combined with an MLE fluency anchor ($\mathcal{L} = \gamma \mathcal{L}_{\text{RL}} + (1 - \gamma) \mathcal{L}_{\text{MLE}}$).
- **Baselines (`train/seq2seq_train.py`, `train/transformer_train.py`, `train/gen_train.py`)**: Bi-GRU Seq2Seq (plain & attention), vanilla Transformer, and CodeBERT MLE.

## Usage

### 1. Pretrain CodeBERT Generator (MLE)

```bash
python -m train.gen_train \
  --data <processed_dataset.bin> \
  --batch_size 32 --learning_rate 5e-5 --train_epochs 6
```

### 2. SCST Fine-Tuning (Recommended)

```bash
python -m train.scst_train \
  --data <processed_dataset.bin> \
  --load_path <pretrained_codebert_gen.bin> \
  --reward_metric hybrid --bleu_weight 0.5 --rl_weight 0.95 \
  --batch_size 32 --learning_rate 1e-5 --train_epochs 6
```

### 3. Pretrain Discriminator & Run CodeGAN

```bash
# Pretrain cross-modal discriminator (cnn_cross or codebert)
python -m train.dis_train \
  --data <processed_dataset.bin> \
  --gen_load_path <pretrained_codebert_gen.bin> \
  --dis_type codebert --batch_size 32 --learning_rate 2e-5 --train_epochs 5

# Adversarial training with greedy baseline & stochastic sampling
python -m train.gan_train \
  --data <processed_dataset.bin> \
  --load_path <pretrained_codebert_gen.bin> \
  --dis_load_path <pretrained_dis.bin> \
  --dis_type codebert \
  --baseline_type greedy --normalize_advantage --teach \
  --g_steps 50 --d_steps 2 -k 2 --rollnum 8 --batch_size 16
```

## Verification

Run the offline PyTorch unit tests (no external model download required):

```bash
python -m unittest discover -s tests -v
```
