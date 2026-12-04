import argparse
import logging
import sys
from typing import Literal

from tqdm import tqdm, trange
from transformers import get_linear_schedule_with_warmup
import torch
import torch.optim as optim
from torch import Tensor

import tokenizer
from model.codebert import CodeBert as Generator
from train.gen_train import GenTrainer
from utils import set_seed
from utils.dist import is_distributed, local_rank
from utils.meter import BatchAvgMeter, MaxMeter
from utils.rewards import compute_metric_rewards
from utils.train_utils import (
    Trainer,
    add_general_arguments,
    evaluate_metrics,
    init_run_dir,
    save_model,
    setup_gpu,
    setup_logging,
)

logger = logging.getLogger(__name__)


class SCSTTrainer(Trainer):
    """
    Self-Critical Sequence Training (SCST) for Code Summarization.

    Replaces the unstable CNN discriminator + expensive 20x Monte Carlo rollout
    in SeqGAN with direct sequence-level metric optimization (BLEU-4 / ROUGE-L /
    Hybrid), using the model's own greedy decoding score as a variance-reducing
    baseline, combined with an MLE fluency anchor (Paulus et al., ICLR 2018):

        L = gamma * L_RL + (1 - gamma) * L_MLE
        L_RL = - (1 / |y^s|) * sum_t (r(y^s, y*) - r(y_greedy, y*)) * log P(y^s_t | y^s_{<t}, x)
    """

    def __init__(self, args, run_dir, load_path, device, parallel=True):
        super().__init__(args, run_dir, device)

        self.args = args
        self.model = Generator(args.hidden_size, args.vocab_size, args.beam_size, args.tgt_max_len)

        if load_path:
            self.model = self.load_model(self.model, load_path, device)

        self.model.to(device)

        if parallel:
            self.model = self.build_parallel(
                self.model,
                find_unused_parameters=False,
                device=device,
            )

        self.prepare_checkpoint()
        self.best_bleu = MaxMeter()

    @classmethod
    def modify_weights(cls, weights: Tensor) -> Tensor:
        return GenTrainer.modify_weights(weights)

    def prepare_checkpoint(self):
        self.register_path("latest", "scst_gen.bin")
        self.register_path("best_bleu", "scst_gen_bestbleu_%f.bin")
        self.register_path("output_file", f"scst_{local_rank()}.output" if is_distributed() else "scst.output")
        self.register_path("gold_file", f"scst_{local_rank()}.gold" if is_distributed() else "scst.gold")

    def save_checkpoint(self, type: Literal["latest|best_bleu"], *args):
        path = self.get_path(type, *args)
        save_model(self.model, path)

    def _prepare_optimizer(self, steps_per_epoch: int):
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        self.opt = optim.AdamW(
            optimizer_grouped_parameters,
            lr=self.learning_rate,
            eps=self.adam_epsilon,
        )
        t_total = max(1, steps_per_epoch * self.train_epochs)
        self.sch = get_linear_schedule_with_warmup(
            self.opt,
            num_warmup_steps=int(t_total * 0.1),
            num_training_steps=t_total,
        )

    def train_step_scst(self, batch):
        source_ids = self.to_model_device(batch[0])
        source_mask = self.to_model_device(batch[1])
        target_ids = self.to_model_device(batch[2])
        target_mask = self.to_model_device(batch[3])

        raw_model = getattr(self.model, "module", self.model)

        # 1. Generate sampled trajectory y^s and greedy baseline y_greedy (no grad)
        with torch.no_grad(), self.autocast():
            memory, memory_key_padding_mask = raw_model.encode(source_ids, source_mask)
            sample_ids, sample_mask = raw_model.sample_predict(
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
                temperature=getattr(self.args, "sample_temperature", 1.0),
                top_k=getattr(self.args, "sample_top_k", 0),
                top_p=getattr(self.args, "sample_top_p", 1.0),
            )
            greedy_ids, _ = raw_model.predict(
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
            )

        # 2. Compute sentence-level metric rewards and Self-Critical Advantage
        sample_texts = tokenizer.tensors_to_text(sample_ids)
        greedy_texts = tokenizer.tensors_to_text(greedy_ids)
        gold_texts = tokenizer.tensors_to_text(target_ids)

        metric = getattr(self.args, "reward_metric", "hybrid")
        bleu_weight = getattr(self.args, "bleu_weight", 0.5)

        r_sample = compute_metric_rewards(sample_texts, gold_texts, metric=metric, bleu_weight=bleu_weight)
        r_greedy = compute_metric_rewards(greedy_texts, gold_texts, metric=metric, bleu_weight=bleu_weight)

        r_sample_t = torch.tensor(r_sample, dtype=torch.float, device=source_ids.device)
        r_greedy_t = torch.tensor(r_greedy, dtype=torch.float, device=source_ids.device)
        seq_advantage = r_sample_t - r_greedy_t  # [B]

        # Broadcast sequence advantage to active tokens of y^s (zero out <bos> and <pad>)
        active_mask = sample_mask.float()
        active_mask[:, 0] = 0.0
        token_advantages = seq_advantage.unsqueeze(1) * active_mask  # [B, T]

        # 3. Compute RL loss + optional MLE anchor loss (DDP-safe gradient accumulation)
        self.opt.zero_grad()
        rl_weight = getattr(self.args, "rl_weight", 0.95)
        use_mle = rl_weight < 1.0

        sync_ctx = self.model.no_sync() if (use_mle and hasattr(self.model, "no_sync")) else torch.enable_grad()
        with sync_ctx:
            with self.autocast():
                rl_loss: Tensor = self.model(
                    source_ids=source_ids,
                    source_mask=source_mask,
                    target_ids=sample_ids,
                    target_mask=sample_mask,
                    rewards=token_advantages,
                    normalize_by_tokens=True,
                )
                if rl_loss.size():
                    rl_loss = rl_loss.mean()
                scaled_rl = rl_weight * rl_loss
            scaled_rl.backward()

        total_loss_val = float(scaled_rl.item())
        if use_mle:
            with self.autocast():
                mle_loss_sum, active_cnt = self.model(
                    source_ids=source_ids,
                    source_mask=source_mask,
                    target_ids=target_ids,
                    target_mask=target_mask,
                )
                mle_loss = mle_loss_sum / active_cnt.float().clamp(min=1.0)
                if mle_loss.size():
                    mle_loss = mle_loss.mean()
                scaled_mle = (1.0 - rl_weight) * mle_loss
            scaled_mle.backward()
            total_loss_val += float(scaled_mle.item())

        max_grad_norm = getattr(self.args, "max_grad_norm", 1.0)
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
        self.opt.step()
        self.sch.step()

        return {
            "loss": total_loss_val,
            "rl_loss": float(rl_loss.item()),
            "reward_sample": float(r_sample_t.mean().item()),
            "reward_greedy": float(r_greedy_t.mean().item()),
            "advantage": float(seq_advantage.mean().item()),
            "batch_size": source_ids.size(0),
        }

    def train(self, train_dataset, valid_dataset, test_dataset):
        dataloader, sampler = self.train_dataloader(train_dataset)
        self._prepare_optimizer(len(dataloader))

        for self.epoch in trange(self.train_epochs, desc="SCST Epoch"):
            if is_distributed():
                sampler.set_epoch(self.epoch)

            self.model.train()
            loss_meter = BatchAvgMeter()
            reward_meter = BatchAvgMeter()

            with tqdm(dataloader, "SCST loss 0.0000", dynamic_ncols=True) as bar:
                for batch in bar:
                    stats = self.train_step_scst(batch)
                    avg_loss = loss_meter.update(stats["loss"], stats["batch_size"])
                    avg_rew = reward_meter.update(stats["reward_sample"], stats["batch_size"])
                    bar.set_description(
                        f"SCST loss {avg_loss:.4f} rew {avg_rew:.4f} adv {stats['advantage']:+.4f}"
                    )

            logger.info("Epoch %d SCST avg loss=%.5f avg sample_reward=%.5f", self.epoch, avg_loss, avg_rew)
            self.save_checkpoint("latest")
            self.eval_epoch(valid_dataset, test_dataset)

    def eval_epoch(self, valid_dataset, test_dataset):
        metrics = self.eval_metrics(test_dataset)
        logger.info("+ metrics = %s", metrics)
        dev_bleu = metrics["bleu4"]
        best_bleu = self.best_bleu.update(dev_bleu)
        if self.best_bleu.is_best():
            self.save_checkpoint("best_bleu", best_bleu)

    def eval(self, valid_dataset, test_dataset):
        metrics = self.eval_metrics(test_dataset)
        logger.info("+ metrics = %s", metrics)

    def eval_metrics(self, test_dataset):
        self.model.eval()
        return evaluate_metrics(
            self.model,
            self.device,
            test_dataset,
            self.get_path("output_file"),
            self.get_path("gold_file"),
            self.eval_batch_size,
            self.num_workers,
            bf16=self.bf16,
        )

    @classmethod
    def add_arguments(cls, parser):
        GenTrainer.add_arguments(parser)
        parser.add_argument(
            "--reward_metric",
            type=str,
            default="hybrid",
            choices=["bleu4", "rouge_l", "hybrid"],
            help="Sequence-level reward metric for SCST.",
        )
        parser.add_argument("--bleu_weight", type=float, default=0.5,
                            help="Weight of BLEU-4 when reward_metric == 'hybrid'.")
        parser.add_argument("--rl_weight", type=float, default=0.95,
                            help="Mixing weight gamma in gamma * L_RL + (1 - gamma) * L_MLE.")
        parser.add_argument("--sample_temperature", type=float, default=1.0)
        parser.add_argument("--sample_top_k", type=int, default=0)
        parser.add_argument("--sample_top_p", type=float, default=1.0)
        parser.add_argument("--max_grad_norm", type=float, default=1.0)


if __name__ == "__main__":
    run_dir = init_run_dir("scst")
    setup_logging(run_dir)

    parser = argparse.ArgumentParser()
    add_general_arguments(parser)
    Trainer.add_arguments(parser)
    SCSTTrainer.add_arguments(parser)

    args = parser.parse_args(sys.argv[1:])
    logger.info(" ".join(sys.argv))
    logger.info(str(args))

    set_seed(args.seed)

    if not torch.cuda.is_available():
        logger.error("cuda is not available")
        sys.exit(-1)

    _device, _ = setup_gpu(args.device_ids, args.occupy)
    logger.info(f"Using device {_device}")

    train_dataset, valid_dataset, test_dataset = torch.load(args.data)
    logger.info("train dataset: %d samples", len(train_dataset))
    logger.info("valid dataset: %d samples", len(valid_dataset))
    logger.info("test dataset: %d samples", len(test_dataset))

    trainer = SCSTTrainer(args, run_dir, args.load_path, _device)
    trainer.run(train_dataset, valid_dataset, test_dataset)
