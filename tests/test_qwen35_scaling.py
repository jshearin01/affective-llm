"""Unit tests verifying full Qwen3.5 hybrid Gated-DeltaNet + Full-Attention & 9B/27B scaling support."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import torch
from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from affective_llm.config import AffectiveConfig, build_scaled_optimizer, estimate_model_bf16_gb
from affective_llm.decision import ChoiceQuestion, NoulQuestion, ScoreQuestion, tree_listwise_loss
from affective_llm.model import AffectiveLLM
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from test_affective_llm import DummyQwen3Tokenizer


def make_mini_qwen35():
    """Build a tiny 4-layer hybrid Qwen3.5 model (3 Gated-DeltaNet + 1 Full-Attention)."""
    tok = DummyQwen3Tokenizer()
    cfg = Qwen3_5TextConfig(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    model = Qwen3_5ForCausalLM(cfg)
    model.eval()
    return model, tok


def test_estimate_model_bf16_gb_and_optimizer():
    assert estimate_model_bf16_gb("Qwen/Qwen3-4B") == 8.0
    assert estimate_model_bf16_gb("Qwen/Qwen3.5-9B") == 18.0
    assert estimate_model_bf16_gb("Qwen/Qwen3.5-27B") == 54.0
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = build_scaled_optimizer([p], lr=1e-4, weight_decay=0.01)
    assert opt is not None


def test_qwen35_hybrid_hook_and_native_upcycling_chat_and_decisions():
    base_hook, tok = make_mini_qwen35()
    cfg = AffectiveConfig(model_name="Qwen/Qwen3.5-9B")
    cfg.lora.num_bases = 4
    cfg.lora.rank = 4
    cfg.decision.decision_adapter_num_bases = 4
    cfg.decision.decision_adapter_rank = 4

    # 1. Verify hook-based AffectiveLLM wraps linear_attn + self_attn + mlp cleanly
    agent = AffectiveLLM(base_hook, tok, cfg)
    # Upper 2 layers: layer 2 (linear_attn: in_proj_qkv, out_proj + mlp: gate, down = 4)
    #                 layer 3 (self_attn: q, k, v, o + mlp: gate, down = 6) => 10 modules total!
    hooked_count = sum(len(v) for v in agent.lora_controller.modules_by_layer.values())
    assert hooked_count == 10, f"Expected 10 wrapped Qwen3.5 projections, got {hooked_count}"

    # 2. Verify native 0-hook AffectiveQwen3ForCausalLM on Qwen3.5 hybrid backbone
    base_native, tok2 = make_mini_qwen35()
    native = AffectiveQwen3ForCausalLM(base_native, tok2, cfg)
    native_count = sum(len(v) for v in native.bilinear_modules.values())
    assert native_count == 10, f"Expected 10 native bilinear Qwen3.5 projections, got {native_count}"

    # 3. Verify chat_turn & B=2 batched native generation on hybrid DynamicCache
    native.reset_session()
    turn = native.chat_turn("Hey, let's calmly plan tonight!", max_new_tokens_cap=6, do_sample=False)
    assert isinstance(turn.response, str)
    assert "region" in turn.state

    st_b2 = AffectiveLimbicState.init_neutral(2, cfg, native.hidden_size, native.mem_dim, native.device)
    st_b2.e_t[1, 1] = 0.8  # Distinct mood for user 1
    texts, _, _, _, _ = native.generate_batch_native(
        prompts=["Hello", "Urgent!"],
        affective_state=st_b2,
        do_sample=False,
        max_new_tokens_cap=5,
    )
    assert len(texts) == 2

    # 4. Verify multi-question System-1 decide() reusing hybrid LinearAttention + DynamicLayer cache!
    res = native.decide(
        trigger_message="WAIT STOP EVERYTHING answer right now!!",
        state="Friend asks to meet for coffee.",
        questions=[
            ChoiceQuestion(id="c1", prompt="Which?", options=["Yes enthusiastically", "Maybe later", "No"]),
            NoulQuestion(id="n1", prompt="Go?"),
            ScoreQuestion(id="s1", prompt="Warmth?", levels=["Low", "Med", "High"]),
        ],
        include_trigger_in_context=False,
        do_sample=False,
    )
    assert len(res.decisions) == 3
    assert res.trigger_appraised is True
    for qd in res.decisions:
        assert abs(sum(qd.probabilities.values()) - 1.0) < 1e-4

    # 5. Verify gradient-checkpointed no-cache decision adapter training + 0% chat drift!
    native.enable_decision_adapter()
    for p in native.parameters():
        p.requires_grad_(False)
    trainable = native.decision_adapter_parameters()
    for p in trainable:
        p.requires_grad_(True)

    # Record chat logits before training
    ids, mask = native._tokenize_batch(["Hello world"], max_length=32)
    st_chk = AffectiveLimbicState.init_neutral(1, cfg, native.hidden_size, native.mem_dim, native.device)
    st_chk.e_t[0, 0] = 0.5
    with torch.no_grad():
        chat_before = native.forward(ids, mask, affective_state=st_chk, decision_mode=False).logits.clone()

    native.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    native.base_model.enable_input_require_grads()
    opt = build_scaled_optimizer(trainable, lr=5e-3)
    opt.zero_grad()
    cand_lp, _, _, _ = native.score_decision_candidates(
        prompts=["Situation: coffee.\nBest answer: ["],
        affective_state=st_chk,
        num_options=3,
        question_type="choice",
        enable_readout_jump=False,
        decision_mode=True,
        use_cache=False,
    )
    loss = tree_listwise_loss(cand_lp, torch.tensor([1]))
    loss.backward()
    opt.step()
    native.base_model.gradient_checkpointing_disable()
    for mod_list in native.bilinear_modules.values():
        for mod in mod_list:
            mod.invalidate_cache()

    # Chat logits MUST remain bitwise identical!
    with torch.no_grad():
        chat_after = native.forward(ids, mask, affective_state=st_chk, decision_mode=False).logits
    assert torch.allclose(chat_before, chat_after, atol=1e-6)
