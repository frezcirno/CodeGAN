#!/usr/bin/env bash
set -euo pipefail

# Run full 1 + 2 comparison pipeline on GPUs 6 and 7 with BF16:
#   Stage 1: CodeBERT MLE Baseline
#   Stage 2 (Plan 2): SCST Reinforcement Learning (Hybrid BLEU-4 + ROUGE-L + MLE anchor)
#   Stage 3a (Plan 1): CodeBERT Cross-Encoder Discriminator Pretraining
#   Stage 3b (Plan 1): Upgraded CodeGAN (Stochastic Sampling + Greedy Baseline + CodeBERT Discriminator)

PYTHON="${PYTHON:-$HOME/miniconda3/envs/llmsys-py39/bin/python}"
TORCHRUN="${TORCHRUN:-$HOME/miniconda3/envs/llmsys-py39/bin/torchrun}"
DATA="${DATA:-data/csn_java.bin}"
GPUS="${GPUS:-6,7}"
MASTER_PORT="${MASTER_PORT:-29567}"

export CUDA_VISIBLE_DEVICES="$GPUS"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "[$(date)] Starting CodeGAN 1+2 BF16 Pipeline on GPUs=$GPUS"
echo "============================================================"

if [ ! -f "$DATA" ]; then
    echo "[$(date)] Stage 0: Preparing CodeSearchNet Java dataset -> $DATA"
    "$PYTHON" preprocess/prepare_hf_csn.py -o "$DATA"
fi

if [ -n "${MLE_CKPT:-}" ] && [ -f "$MLE_CKPT" ]; then
    echo "[$(date)] Stage 1 skipped (reusing MLE_CKPT=$MLE_CKPT)"
else
    echo "[$(date)] Stage 1: CodeBERT MLE Baseline (6 epochs, BF16, 2xA800 DDP)"
    "$TORCHRUN" --nproc_per_node=2 --master_port="$MASTER_PORT" \
        -m train.gen_train \
        --data "$DATA" \
        --do_train --bf16 \
        --train_epochs 6 --batch_size 64 --eval_batch_size 128 \
        --learning_rate 5e-5 --num_workers 4

    MLE_DIR=$(ls -dt ckpts/*_gen | head -n 1)
    MLE_CKPT=$(ls -t "$MLE_DIR"/gen_bestbleu_*.bin 2>/dev/null | head -n 1 || echo "$MLE_DIR/gen.bin")
    echo "[$(date)] Stage 1 complete. Best MLE checkpoint: $MLE_CKPT"
fi

echo "[$(date)] Stage 2 (Plan 2): SCST RL Fine-tuning (3 epochs, BF16, 2xA800 DDP)"
"$TORCHRUN" --nproc_per_node=2 --master_port="$((MASTER_PORT + 1))" \
    -m train.scst_train \
    --data "$DATA" \
    --load_path "$MLE_CKPT" \
    --do_train --bf16 \
    --reward_metric hybrid --bleu_weight 0.5 --rl_weight 0.95 \
    --train_epochs 3 --batch_size 32 --eval_batch_size 128 \
    --learning_rate 1e-5 --num_workers 4

SCST_DIR=$(ls -dt ckpts/*_scst | head -n 1)
SCST_CKPT=$(ls -t "$SCST_DIR"/scst_gen_bestbleu_*.bin 2>/dev/null | head -n 1 || echo "$SCST_DIR/scst_gen.bin")
echo "[$(date)] Stage 2 complete. Best SCST checkpoint: $SCST_CKPT"

echo "[$(date)] Stage 3a (Plan 1): CodeBERT Cross-Encoder Discriminator Pretraining (3 epochs, BF16)"
rm -f cache/dataset_for_dis.bin
"$TORCHRUN" --nproc_per_node=2 --master_port="$((MASTER_PORT + 2))" \
    -m train.dis_train \
    --data "$DATA" \
    --gen_load_path "$MLE_CKPT" \
    --dis_type codebert \
    --do_train --bf16 \
    --train_epochs 3 --batch_size 32 --eval_batch_size 128 \
    --gen_batch_size 256 --gen_num_train_batchs 400 --gen_num_valid_batchs 40 --gen_num_test_batchs 40 \
    --learning_rate 2e-5 --num_workers 4

DIS_DIR=$(ls -dt ckpts/*_dis | head -n 1)
DIS_CKPT=$(ls -t "$DIS_DIR"/dis_bestacc_*.bin 2>/dev/null | head -n 1 || echo "$DIS_DIR/dis.bin")
echo "[$(date)] Stage 3a complete. Best Discriminator checkpoint: $DIS_CKPT"

echo "[$(date)] Stage 3b (Plan 1): Upgraded CodeGAN Adversarial Training (6 epochs, BF16)"
"$TORCHRUN" --nproc_per_node=2 --master_port="$((MASTER_PORT + 3))" \
    -m train.gan_train \
    --data "$DATA" \
    --load_path "$MLE_CKPT" \
    --dis_load_path "$DIS_CKPT" \
    --dis_type codebert \
    --baseline_type greedy --normalize_advantage --teach \
    --do_train --bf16 \
    --train_epochs 6 --batch_size 16 --eval_batch_size 128 \
    --g_steps 50 --d_steps 1 -k 1 --rollnum 8 \
    --gen_batch_size 256 --gen_num_train_batchs 200 --gen_num_test_batchs 40 \
    --learning_rate 1e-5 --dis_learning_rate 2e-5 --num_workers 4

GAN_DIR=$(ls -dt ckpts/*_gan | head -n 1)
GAN_CKPT=$(ls -t "$GAN_DIR"/gan_gen_bestbleu_*.bin 2>/dev/null | head -n 1 || echo "$GAN_DIR/gan_gen.bin")
echo "============================================================"
echo "[$(date)] ALL STAGES COMPLETE!"
echo "  MLE  : $MLE_CKPT"
echo "  SCST : $SCST_CKPT"
echo "  DIS  : $DIS_CKPT"
echo "  GAN  : $GAN_CKPT"
echo "============================================================"
