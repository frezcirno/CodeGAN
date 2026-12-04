import os
import sys
import types
import unittest
import torch

# Ensure repo root is importable
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tokenizer
from model import build_discriminator
from model.codebert import CodeBert
from model.cnn_cross import CrossModalCNNClassifier
from model.codebert_dis import CodeBertDiscriminator
from model.roberta import RobertaConfig
from utils.rewards import sentence_bleu4, sentence_rouge_l, compute_metric_rewards


def _tiny_roberta_config(vocab_size=None, hidden_size=48, max_pos=64):
    if vocab_size is None:
        vocab_size = tokenizer.tokenizer.get_vocab_size()
    return RobertaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=max_pos,
        type_vocab_size=1,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )


def _make_dummy_batch(batch_size=3, src_len=20, tgt_len=12, vocab_size=500):
    bos, eos, pad = tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
    src = torch.randint(10, vocab_size, (batch_size, src_len))
    src[:, 0] = bos
    src[:, -2] = eos
    src[:, -1] = pad
    src_mask = (src != pad).long()

    tgt = torch.randint(10, vocab_size, (batch_size, tgt_len))
    tgt[:, 0] = bos
    eos_positions = [5, 8, tgt_len - 1]
    for i in range(batch_size):
        pos = min(eos_positions[i % len(eos_positions)], tgt_len - 1)
        tgt[i, pos] = eos
        if pos + 1 < tgt_len:
            tgt[i, pos + 1:] = pad
    tgt_mask = (tgt != pad).long()
    return src, src_mask, tgt, tgt_mask


class TestCodeGANImprovements(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.vocab_size = tokenizer.tokenizer.get_vocab_size()
        self.hidden_size = 48
        self.src_len = 20
        self.tgt_len = 12
        self.cfg = _tiny_roberta_config(vocab_size=self.vocab_size, hidden_size=self.hidden_size, max_pos=64)
        self.gen = CodeBert(
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            beam_size=2,
            max_length=self.tgt_len,
            encoder_config=self.cfg,
            decoder_nhead=4,
            decoder_layers=2,
        )

    def test_stochastic_sampling_and_masking(self):
        src, src_mask, _, _ = _make_dummy_batch(batch_size=2, src_len=self.src_len, tgt_len=self.tgt_len)
        self.gen.eval()
        with torch.no_grad():
            s1, m1 = self.gen(src, src_mask, sample=True, temperature=1.0)
            s2, m2 = self.gen(src, src_mask, sample=True, temperature=1.0)
            g1, _ = self.gen(src, src_mask, sample=False)

        self.assertEqual(s1.shape, (2, self.tgt_len))
        self.assertEqual(m1.shape, (2, self.tgt_len))
        self.assertFalse(torch.equal(s1, s2), "Stochastic sampling should explore diverse trajectories")
        self.assertTrue(torch.all(s1[:, 0] == tokenizer.bos_token_id))
        self.assertTrue(torch.all(g1[:, 0] == tokenizer.bos_token_id))
        # Verify mask == 0 positions are pad_token_id
        self.assertTrue(torch.all(s1[m1 == 0] == tokenizer.pad_token_id))

    def test_pg_loss_signed_advantages_and_no_mutation(self):
        src, src_mask, tgt, tgt_mask = _make_dummy_batch(batch_size=3, src_len=self.src_len, tgt_len=self.tgt_len)
        tgt_before = tgt.clone()

        # Signed advantages: positive for sample 0, negative for sample 1, zero for sample 2
        advantages = torch.zeros_like(tgt, dtype=torch.float)
        advantages[0] = 0.4 * tgt_mask[0].float()
        advantages[1] = -0.6 * tgt_mask[1].float()
        advantages[:, 0] = 0.0

        loss = self.gen(
            source_ids=src,
            source_mask=src_mask,
            target_ids=tgt,
            target_mask=tgt_mask,
            rewards=advantages,
            normalize_by_tokens=True,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(tgt, tgt_before), "gan_get_loss must not mutate target_ids in-place")

        loss.backward()
        grad_norm = sum(p.grad.abs().sum().item() for p in self.gen.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_cross_modal_cnn_discriminator_has_interaction(self):
        dis = CrossModalCNNClassifier(
            src_max_len=self.src_len,
            tgt_max_len=self.tgt_len,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            src_max_kernel_size=8,
            tgt_max_kernel_size=8,
            mlp_hidden_size=32,
        )
        dis.init_embeddings_from_codebert(self.gen.encoder.get_input_embeddings().weight.data, freeze=False)
        dis.eval()

        src_a, _, tgt_1, _ = _make_dummy_batch(batch_size=1, src_len=self.src_len, tgt_len=self.tgt_len)
        src_b, _, tgt_2, _ = _make_dummy_batch(batch_size=1, src_len=self.src_len, tgt_len=self.tgt_len)

        # In a purely additive linear head w1^T f(x) + w2^T g(y),
        # logit(src_a, tgt_1) - logit(src_a, tgt_2) == logit(src_b, tgt_1) - logit(src_b, tgt_2).
        # With cross-modal interaction, this difference must depend on source code!
        with torch.no_grad():
            diff_a = dis.forward_logits(src_a, tgt_1) - dis.forward_logits(src_a, tgt_2)
            diff_b = dis.forward_logits(src_b, tgt_1) - dis.forward_logits(src_b, tgt_2)
        self.assertGreater(abs((diff_a - diff_b).item()), 1e-6, "Discriminator lacks cross-modal interaction")

        # Forward + backward check
        dis.train()
        src, _, tgt, _ = _make_dummy_batch(batch_size=2, src_len=self.src_len, tgt_len=self.tgt_len)
        probs = dis(src, tgt)
        self.assertEqual(probs.shape, (2,))
        self.assertTrue(torch.all((probs > 0) & (probs < 1)))
        probs.mean().backward()

    def test_codebert_cross_encoder_discriminator(self):
        dis = build_discriminator(
            dis_type="codebert",
            src_max_len=self.src_len,
            tgt_max_len=self.tgt_len,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            encoder_config=self.cfg,
        )
        self.assertIsInstance(dis, CodeBertDiscriminator)
        src, _, tgt, _ = _make_dummy_batch(batch_size=2, src_len=self.src_len, tgt_len=self.tgt_len)
        logits = dis.forward_logits(src, tgt)
        probs = dis(src, tgt)
        self.assertEqual(logits.shape, (2,))
        self.assertTrue(torch.all((probs > 0) & (probs < 1)))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([1.0, 0.0]))
        loss.backward()
        grad_norm = sum(p.grad.abs().sum().item() for p in dis.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_sentence_rewards(self):
        ref = "Returns the list of listeners for the specified event ."
        exact_bleu = sentence_bleu4(ref, ref)
        exact_rouge = sentence_rouge_l(ref, ref)
        self.assertAlmostEqual(exact_bleu, 1.0, places=5)
        self.assertAlmostEqual(exact_rouge, 1.0, places=5)

        partial = "Returns the list of listeners ."
        disjoint = "Deletes temporary files on disk ."
        self.assertGreater(sentence_bleu4(partial, ref), sentence_bleu4(disjoint, ref))
        self.assertGreater(sentence_rouge_l(partial, ref), sentence_rouge_l(disjoint, ref))

        hybrid = compute_metric_rewards([ref, partial, disjoint], [ref, ref, ref], metric="hybrid")
        self.assertGreater(hybrid[0], hybrid[1])
        self.assertGreater(hybrid[1], hybrid[2])

    def test_gan_trainer_get_reward_and_step(self):
        from train.gan_train import GanTrainer

        args = types.SimpleNamespace(
            src_max_len=self.src_len,
            tgt_max_len=self.tgt_len,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            dis_hidden_size=self.hidden_size,
            beam_size=2,
            rollnum=2,
            baseline_type="greedy",
            normalize_advantage=True,
            sample_temperature=1.0,
            sample_top_k=0,
            sample_top_p=1.0,
            max_grad_norm=1.0,
            g_steps=1,
            teach=True,
            train_epochs=1,
            batch_size=2,
            eval_batch_size=2,
            learning_rate=1e-4,
            adam_epsilon=1e-8,
            weight_decay=0.0,
            num_workers=0,
        )
        trainer = object.__new__(GanTrainer)
        trainer.args = args
        trainer.bf16 = False
        trainer.device = torch.device("cpu")
        trainer.dis_device = torch.device("cpu")
        trainer.model = self.gen
        trainer.dis = CrossModalCNNClassifier(
            src_max_len=self.src_len,
            tgt_max_len=self.tgt_len,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            src_max_kernel_size=8,
            tgt_max_kernel_size=8,
            mlp_hidden_size=32,
        )
        trainer.ema_baseline = None
        trainer.opt = torch.optim.AdamW(trainer.model.parameters(), lr=1e-4)
        trainer.sch = torch.optim.lr_scheduler.LambdaLR(trainer.opt, lambda _: 1.0)

        batch = _make_dummy_batch(batch_size=2, src_len=self.src_len, tgt_len=self.tgt_len)
        adv = trainer.get_reward(batch[0], batch[1], batch[2], batch[3], rollnum=2)
        self.assertEqual(adv.shape, (2, self.tgt_len))
        self.assertTrue(torch.all(adv[:, 0] == 0.0), "<bos> advantage must be 0")
        self.assertTrue(torch.all(adv[batch[3] == 0] == 0.0), "<pad> advantage must be 0")

        loss_val, n_samples = trainer.train_step_gen(batch)
        self.assertEqual(n_samples, 2)
        self.assertTrue(torch.isfinite(torch.tensor(loss_val)))

    def test_scst_trainer_step(self):
        from train.scst_train import SCSTTrainer

        args = types.SimpleNamespace(
            src_max_len=self.src_len,
            tgt_max_len=self.tgt_len,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            beam_size=2,
            reward_metric="hybrid",
            bleu_weight=0.5,
            rl_weight=0.95,
            sample_temperature=1.0,
            sample_top_k=0,
            sample_top_p=1.0,
            max_grad_norm=1.0,
        )
        trainer = object.__new__(SCSTTrainer)
        trainer.args = args
        trainer.bf16 = False
        trainer.device = torch.device("cpu")
        trainer.model = self.gen
        trainer.opt = torch.optim.AdamW(trainer.model.parameters(), lr=1e-4)
        trainer.sch = torch.optim.lr_scheduler.LambdaLR(trainer.opt, lambda _: 1.0)

        batch = _make_dummy_batch(batch_size=2, src_len=self.src_len, tgt_len=self.tgt_len)
        w_before = next(trainer.model.parameters()).detach().clone()
        stats = trainer.train_step_scst(batch)
        w_after = next(trainer.model.parameters()).detach().clone()

        self.assertTrue(torch.isfinite(torch.tensor(stats["loss"])))
        self.assertEqual(stats["batch_size"], 2)
        self.assertFalse(torch.equal(w_before, w_after), "SCST step should update model parameters")


if __name__ == "__main__":
    unittest.main()
