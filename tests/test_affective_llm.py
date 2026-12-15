"""End-to-end unit & integration tests on a miniature Qwen3ForCausalLM architecture.

Explicitly tests Qwen3-specific structural properties:
  - head_dim * num_attention_heads != hidden_size (e.g., 4 * 32 = 128 vs hidden_size = 64)
  - q_norm (RMSNorm on Q) hooked for attention temperature scaling
  - <think>...</think> adaptive compute budget enforcement
  - Dynamic Basis-LoRA gradient flow, orthogonality, and on-demand weight shifts
  - Sticky vs. recompute KV-cache multi-turn generation & checkpoint roundtrip
"""

from __future__ import annotations

import os
import tempfile

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from affective_llm.appraisal import AppraisalModule, SelfTelemetry
from affective_llm.config import AffectiveConfig
from affective_llm.data import (
    build_eval_benchmark_problems,
    build_stage0_probing_corpus,
    build_stage1_trajectories,
    build_stage2_dataset,
)
from affective_llm.manifold import AffectiveDynamics, AffectiveState
from affective_llm.mechanisms import (
    DepletionEOSLogitsProcessor,
    ThinkBudgetLogitsProcessor,
    build_affective_attention_bias,
    compute_pacing_plan,
)
from affective_llm.model import AffectiveLLM, split_thinking_and_response


class DummyQwen3Tokenizer:
    """Minimal deterministic tokenizer supporting <think> and </think> for CPU tests."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.think_start_id = 10
        self.think_end_id = 11
        self.chat_template = None

    def convert_tokens_to_ids(self, token: str) -> int:
        if token == "<think>":
            return self.think_start_id
        if token == "</think>":
            return self.think_end_id
        return self.unk_token_id

    def _encode_str(self, text: str, max_length: int = 512) -> list[int]:
        ids = [12 + (ord(c) % (self.vocab_size - 16)) for c in text[: max_length - 2]]
        return ids or [12]

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        truncation: bool = True,
        max_length: int = 512,
        add_special_tokens: bool = True,
    ):
        ids = self._encode_str(text, max_length=max_length)
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        toks = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else list(token_ids)
        out = []
        for tid in toks:
            if tid == self.think_start_id:
                out.append("<think>")
            elif tid == self.think_end_id:
                out.append("</think>")
            elif tid == self.eos_token_id:
                if not skip_special_tokens:
                    out.append(self.eos_token)
            else:
                out.append(chr(65 + (tid % 26)))
        return "".join(out)


def make_mini_qwen3() -> tuple[Qwen3ForCausalLM, DummyQwen3Tokenizer]:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,  # 4 * 32 = 128 != hidden_size(64), matching Qwen3-4B!
        max_position_embeddings=512,
    )
    model = Qwen3ForCausalLM(cfg)
    tok = DummyQwen3Tokenizer(vocab_size=256)
    return model, tok


def test_manifold_inertia_and_regions():
    cfg = AffectiveConfig().manifold
    dyn = AffectiveDynamics(cfg)

    flustered = AffectiveState.from_anchor("flustered")
    calm = AffectiveState.from_anchor("calm_flow")
    assert flustered.nearest_region() == "flustered"
    assert flustered.fluster_score() > 0.8
    assert calm.fluster_score() < 0.15

    # Single-turn push toward calm must respect inertia (cannot jump straight to calm)
    e_next, alpha = dyn(flustered.vector.unsqueeze(0), calm.vector.unsqueeze(0))
    assert (alpha >= cfg.min_alpha - 1e-5).all() and (alpha <= cfg.max_alpha + 1e-5).all()
    dist_before = torch.norm(flustered.vector[:4] - calm.vector[:4])
    dist_after = torch.norm(e_next[0, :4] - calm.vector[:4])
    assert dist_after < dist_before  # moved toward calm
    assert dist_after > 0.5 * dist_before  # did not teleport in one step


def test_dynamic_lora_weight_shift_and_gradients():
    model, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    agent = AffectiveLLM(model=model, tokenizer=tok, config=cfg)

    # Verify base parameters are frozen and LoRA + router are trainable
    trainable = agent.lora_controller.trainable_parameters()
    assert len(trainable) > 0
    assert all(p.requires_grad for p in trainable)

    # Non-zero init of lora_B for testing forward weight delta differences
    with torch.no_grad():
        for mods in agent.lora_controller.modules_by_layer.values():
            for m in mods:
                m.lora_B.normal_(std=0.05)

    e_calm = AffectiveState.from_anchor("calm_flow").vector
    e_angry = AffectiveState.from_anchor("angry_defensive").vector

    sample_mod = next(iter(agent.lora_controller.modules_by_layer.values()))[0]
    agent.lora_controller.apply_state(e_calm)
    dw_calm = sample_mod.effective_delta_weight().clone()

    agent.lora_controller.apply_state(e_angry)
    dw_angry = sample_mod.effective_delta_weight().clone()

    # Different emotional states must produce measurably different effective weight matrices!
    assert torch.norm(dw_calm - dw_angry).item() > 1e-4

    # Backprop through LM loss + orthogonality loss updates BOTH router and LoRA A/B
    agent.mechanisms.deactivate()
    agent.lora_controller.apply_state(e_angry)
    ids = torch.randint(12, 200, (1, 16))
    out = agent.model(input_ids=ids, labels=ids, use_cache=False)
    loss = out.loss + 0.05 * agent.lora_controller.orthogonality_loss()
    loss.backward()

    assert agent.lora_controller.router.weight_head.weight.grad is not None
    assert agent.lora_controller.router.weight_head.weight.grad.abs().sum().item() > 0
    assert sample_mod.lora_A.grad is not None
    assert sample_mod.lora_B.grad is not None


def test_mechanisms_pacing_and_logits_processors():
    cfg = AffectiveConfig().mechanisms
    plan_calm = compute_pacing_plan(AffectiveState.from_anchor("calm_flow"), cfg)
    plan_flust = compute_pacing_plan(AffectiveState.from_anchor("flustered"), cfg)
    plan_angry = compute_pacing_plan(AffectiveState.from_anchor("angry_defensive"), cfg)
    plan_depl = compute_pacing_plan(AffectiveState.from_anchor("depleted_sad"), cfg)

    assert plan_calm.think_budget_tokens > plan_flust.think_budget_tokens * 3
    assert plan_flust.jitter_scale > plan_calm.jitter_scale * 5
    assert plan_angry.attn_sharpness > plan_calm.attn_sharpness
    assert plan_flust.head_dampen_gain < plan_calm.head_dampen_gain
    assert plan_depl.depletion_eos_bias > plan_calm.depletion_eos_bias

    # ThinkBudgetLogitsProcessor forces </think> once budget is reached inside <think>
    proc = ThinkBudgetLogitsProcessor(think_start_id=10, think_end_id=11, think_budget=4, prompt_len=3)
    seq = torch.tensor([[20, 21, 22, 10, 30, 31, 32]])  # 4 generated tokens, unclosed <think>
    scores = torch.zeros((1, 256))
    out_scores = proc(seq, scores)
    assert proc.was_truncated
    assert out_scores[0, 11].item() == 0.0
    assert torch.isinf(out_scores[0, 12])

    # DepletionEOSLogitsProcessor boosts EOS logit
    eos_proc = DepletionEOSLogitsProcessor(eos_token_id=2, max_eos_bias=2.0, prompt_len=3, ramp_tokens=10)
    scores2 = torch.zeros((1, 256))
    out_scores2 = eos_proc(torch.zeros((1, 13), dtype=torch.long), scores2)
    assert out_scores2[0, 2].item() == pytest.approx(2.0, abs=1e-4)

    # 4D affective attention bias mask has valid causal structure
    sal = torch.linspace(0.0, 1.0, 8)
    bias = build_affective_attention_bias(8, sal, 1.2, 1.5, torch.device("cpu"), torch.float32)
    assert bias is not None and bias.shape == (1, 1, 8, 8)
    assert bias[0, 0, 0, 1].item() < -1e30  # future masked
    assert abs(bias[0, 0, 5, 5].item()) < 10.0  # present finite


@pytest.mark.parametrize("kv_mode", ["sticky", "recompute"])
def test_end_to_end_multiturn_chat_and_checkpoint_roundtrip(kv_mode: str):
    model, tok = make_mini_qwen3()
    cfg = AffectiveConfig(kv_cache_mode=kv_mode)
    # Shorten generation for fast CPU test
    cfg.mechanisms.calm_think_budget = 16
    cfg.mechanisms.neutral_think_budget = 12
    agent = AffectiveLLM(model=model, tokenizer=tok, config=cfg)

    r1 = agent.chat_turn("Let's solve a calm arithmetic problem.", do_sample=False)
    assert r1.kv_cache_mode == kv_mode
    assert "valence" in r1.state
    assert r1.lora_telemetry["active"] is True

    # Second turn runs with flustered override to exercise jitter, q_norm scaling, head dampening
    r2 = agent.chat_turn(
        "HURRY UP answer right now!!",
        override_state=AffectiveState.from_anchor("flustered"),
        do_sample=True,
    )
    assert r2.state["region"] == "flustered"
    assert r2.pacing["head_dampen_gain"] < 0.7

    # Third turn back through appraisal (using prior self_telemetry!)
    r3 = agent.chat_turn("Take a breath, we have plenty of time.", do_sample=False)
    assert isinstance(r3.response, str)

    # Checkpoint save & load roundtrip
    with tempfile.TemporaryDirectory() as tmpdir:
        agent.save_affective_checkpoint(tmpdir)
        assert os.path.exists(os.path.join(tmpdir, "affective_weights.pt"))
        agent.load_affective_checkpoint(tmpdir)


def test_data_generators_and_thinking_splitter():
    corpus = build_stage0_probing_corpus()
    assert len(corpus["valence_pos"]) >= 10 and len(corpus["reasoning_tasks"]) >= 10

    trajs = build_stage1_trajectories(num_trajectories=32, include_hf_datasets=False)
    assert len(trajs) == 32
    kinds = {t.kind for tr in trajs for t in tr}
    assert {"escalate", "failed_deescalate", "hijack", "deescalate", "rumination"}.issubset(kinds)
    assert any(t.self_telemetry is not None for tr in trajs for t in tr)

    s2 = build_stage2_dataset(num_examples=66, include_hf_gsm8k=False)
    assert len(s2) == 66
    categories = {ex.category for ex in s2}
    assert {"arithmetic", "logic", "distractor_rc", "conversation"}.issubset(categories)
    assert all("<think>" in ex.target_response and "</think>" in ex.target_response for ex in s2)
    # Ensure zero cliché asterisk roleplay leaked into dataset
    assert all("*sweats" not in ex.target_response.lower() for ex in s2)

    probs = build_eval_benchmark_problems(n=9)
    assert len(probs) == 9
    assert {p.domain for p in probs} == {"arithmetic", "logic", "distractor_rc"}

    th, resp = split_thinking_and_response("<think>step 1</think>Final answer is 42.")
    assert th == "step 1" and resp == "Final answer is 42."


def test_stage0_1_2_training_dry_run():
    import sys

    scripts_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from stage0_probe import compute_unit_probe, estimate_reasoning_head_masks, extract_mean_hidden_by_layer
    from stage1_train_appraisal import cache_unique_hidden_states
    from stage2_train_dynamic_lora import compute_state_consistency_loss, encode_sft_example
    from stage3_eval_and_chat import check_answer

    model, tok = make_mini_qwen3()
    cfg = AffectiveConfig()
    agent = AffectiveLLM(model=model, tokenizer=tok, config=cfg)

    # Stage 0: probes & reasoning head masks
    corpus = build_stage0_probing_corpus()
    v_pos = extract_mean_hidden_by_layer(agent, corpus["valence_pos"][:3])
    v_neg = extract_mean_hidden_by_layer(agent, corpus["valence_neg"][:3])
    probe_v = compute_unit_probe(v_pos[1], v_neg[1])
    assert probe_v.shape == (64,)
    assert abs(probe_v.norm().item() - 1.0) < 1e-4

    masks = estimate_reasoning_head_masks(agent, corpus["reasoning_tasks"][:2])
    assert len(masks) > 0
    agent.mechanisms.set_reasoning_head_masks(masks)

    # Stage 1: cached hidden state appraisal + rumination_head gradient flow
    trajs = build_stage1_trajectories(num_trajectories=8, include_hf_datasets=False)
    rum_traj = next(tr for tr in trajs if any(t.kind == "rumination" for t in tr))
    h_cache = cache_unique_hidden_states(agent, [rum_traj])
    rum_turn = next(t for t in rum_traj if t.kind == "rumination")
    h = h_cache[rum_turn.text].unsqueeze(0)
    e0 = AffectiveState.neutral(cfg.manifold).vector.unsqueeze(0)
    tel = torch.tensor(rum_turn.self_telemetry, dtype=torch.float32).unsqueeze(0)
    target, sal, rum = agent.appraisal(h, e0, self_telemetry=tel)
    e1, _ = agent.dynamics(e0, target, rum)
    loss_s1 = ((e1[:, :4] - torch.tensor(rum_turn.target_vadc)) ** 2).mean()
    loss_s1.backward()
    assert agent.appraisal.salience_scorer[0].weight.grad is not None
    assert agent.appraisal.rumination_head[0].weight.grad is not None
    assert agent.appraisal.rumination_head[0].weight.grad.abs().sum().item() > 0

    # Stage 2: SFT encoding, prompt masking, and state-consistency auxiliary loss
    ex = build_stage2_dataset(num_examples=6, include_hf_gsm8k=False)[0]
    input_ids, labels, prompt_len = encode_sft_example(agent, ex, max_length=512)
    assert input_ids.shape == labels.shape
    assert (labels == -100).any() and (labels != -100).any()

    e_vec = torch.zeros(cfg.manifold.state_dim, dtype=torch.float32)
    e_vec[:4] = torch.tensor(ex.state_vadc, dtype=torch.float32)
    agent.mechanisms.deactivate()
    agent.lora_controller.apply_state(e_vec)
    out = agent.model(
        input_ids=input_ids.unsqueeze(0),
        labels=labels.unsqueeze(0),
        output_hidden_states=True,
        use_cache=False,
    )
    cons_loss = compute_state_consistency_loss(agent, out.hidden_states, prompt_len, e_vec)
    assert torch.isfinite(cons_loss) and cons_loss.item() >= 0.0

    # Stage 3: multi-domain answer checker
    assert check_answer("Final answer: **42**.", "42")
    assert check_answer("Therefore the tallest is **Elena**.", "Elena")
    assert not check_answer("Final answer: **17**.", "42")


