"""Unified AffectiveLLM wrapper combining Qwen3-4B, Appraisal, Dynamic LoRA, and Mechanisms."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from affective_llm.appraisal import AppraisalModule, SelfTelemetry
from affective_llm.config import AffectiveConfig, resolve_hardware_settings
from affective_llm.dynamic_lora import DynamicLoRAController, inject_dynamic_lora
from affective_llm.manifold import AffectiveDynamics, AffectiveState
from affective_llm.mechanisms import (
    AffectiveNoveltyRepetitionProcessor,
    ConfidenceLogitsProcessor,
    DepletionEOSLogitsProcessor,
    MechanismsController,
    PacingPlan,
    ThinkBudgetLogitsProcessor,
    build_affective_attention_bias,
)


@dataclass
class TurnResult:
    """Rich structured output returned for each conversational turn."""

    response: str
    thinking: str
    raw_output: str
    state: Dict[str, Any]
    pacing: Dict[str, Any]
    lora_telemetry: Dict[str, Any]
    self_telemetry: Dict[str, float]
    latent_jumps: int
    think_truncated: bool
    kv_cache_mode: str


def split_thinking_and_response(text: str) -> Tuple[str, str]:
    """Separate Qwen3 `<think>...</think>` blocks from final visible reply."""
    match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if match:
        thinking = match.group(1).strip()
        response = (text[: match.start()] + text[match.end() :]).replace("</think>", "").strip()
        return thinking, response
    if "</think>" in text:
        # Qwen3 chat template can emit `<think>` in the prompt prefix
        idx = text.find("</think>")
        thinking = text[:idx].replace("<think>", "").strip()
        response = text[idx + len("</think>") :].replace("</think>", "").strip()
        return thinking, response
    if "<think>" in text:
        idx = text.find("<think>")
        return text[idx + len("<think>") :].strip(), ""
    return "", text.strip()


class AffectiveLLM:
    """End-to-end stateful Affective Fast-Weight LLM."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: AffectiveConfig,
        system_prompt: str = (
            "You are a thoughtful, grounded conversational agent. Respond naturally without "
            "using theatrical stage directions or asterisk actions."
        ),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.system_prompt = system_prompt

        from affective_llm.dynamic_lora import get_text_config

        text_cfg = get_text_config(model)
        hidden_size = int(getattr(text_cfg, "hidden_size"))
        num_layers = int(getattr(text_cfg, "num_hidden_layers"))
        self.appraisal_layer_idx = max(
            1, min(num_layers, int(round(num_layers * config.appraisal_layer_fraction)))
        )

        # Inject Dynamic Basis-LoRA + Hypernetwork router
        self.lora_controller: DynamicLoRAController = inject_dynamic_lora(
            model=model,
            config=config.lora,
            state_dim=config.manifold.state_dim,
        )

        device = next(self.lora_controller.router.parameters()).device

        # Appraisal & inertial state dynamics (kept in fp32 for stable ODE math)
        self.appraisal = AppraisalModule(
            hidden_size=hidden_size,
            state_dim=config.manifold.state_dim,
        ).to(device=device, dtype=torch.float32)

        self.dynamics = AffectiveDynamics(config.manifold).to(
            device=device, dtype=torch.float32
        )

        # Forward-pass mechanistic hooks
        self.mechanisms = MechanismsController(model=model, config=config.mechanisms)

        # Resolve Qwen3 thinking token IDs & sentence-boundary IDs if available
        self.think_start_id = self._resolve_special_token("<think>")
        self.think_end_id = self._resolve_special_token("</think>")
        self.sentence_end_ids: set[int] = self._resolve_sentence_end_ids()

        # Session state
        self.device = device
        self.reset_session()

    def _resolve_special_token(self, token_str: str) -> Optional[int]:
        if hasattr(self.tokenizer, "convert_tokens_to_ids"):
            tid = self.tokenizer.convert_tokens_to_ids(token_str)
            unk = getattr(self.tokenizer, "unk_token_id", None)
            if isinstance(tid, int) and tid >= 0 and tid != unk:
                return tid
        return None

    def _resolve_sentence_end_ids(self) -> set[int]:
        ids: set[int] = set()
        if hasattr(self.tokenizer, "encode"):
            for s in (".", "!", "?", "\n", ".\n", "!\n", "?\n", '."', '!"', '?"', "—", "..."):
                try:
                    toks = self.tokenizer.encode(s, add_special_tokens=False)
                    if toks:
                        ids.add(int(toks[-1]))
                except Exception:
                    pass
        return ids

    @classmethod
    def from_pretrained(
        cls,
        config: Optional[AffectiveConfig] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> "AffectiveLLM":
        cfg = config or AffectiveConfig()
        hw = resolve_hardware_settings(cfg)

        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        if hw["device"] == "cuda":
            dev_map = {"": 0} if torch.cuda.device_count() == 1 else "auto"
        else:
            dev_map = None
        load_kwargs: Dict[str, Any] = {
            "device_map": dev_map,
        }
        if hw["use_4bit"]:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=hw["dtype"],
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["torch_dtype"] = hw["dtype"]

        model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **load_kwargs)
        if hw["device"] == "cpu":
            model.to("cpu")

        instance = cls(model=model, tokenizer=tokenizer, config=cfg)
        if checkpoint_dir is not None:
            instance.load_affective_checkpoint(checkpoint_dir)
        return instance

    def reset_session(self, initial_state: Optional[AffectiveState] = None) -> None:
        self.state = initial_state or AffectiveState.neutral(
            self.config.manifold, device=self.device, dtype=torch.float32
        )
        self.history: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt}
        ]
        self.last_self_telemetry = SelfTelemetry()
        self.past_key_values = None
        self.cached_prefix_ids: Optional[torch.Tensor] = None
        self.salience_history: List[torch.Tensor] = []

    def _format_conversation(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        # Fallback for plain/dummy tokenizers without a chat template
        lines = [f"{m['role'].upper()}: {m['content']}" for m in messages]
        lines.append("ASSISTANT:")
        return "\n".join(lines)

    @torch.no_grad()
    def extract_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run clean frozen base pass to extract middle-layer hidden states for appraisal."""
        self.lora_controller.clear_state()
        self.mechanisms.deactivate()
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        return out.hidden_states[self.appraisal_layer_idx]

    @torch.no_grad()
    def appraise_and_update(
        self,
        user_text: str,
    ) -> Tuple[AffectiveState, torch.Tensor, torch.Tensor]:
        """Appraise incoming user language and advance e_(t-1) -> e_t with inertia."""
        enc = self.tokenizer(user_text, return_tensors="pt", truncation=True, max_length=512)
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc.get("attention_mask")
        if attn_mask is not None:
            attn_mask = attn_mask.to(self.device)

        h_msg = self.extract_hidden_states(input_ids, attn_mask)  # [1, T_msg, D]
        tel_tensor = self.last_self_telemetry.to_tensor(self.device, torch.float32).unsqueeze(0)

        target, token_salience, rumination = self.appraisal(
            hidden_states=h_msg,
            e_prev=self.state.vector.unsqueeze(0),
            attention_mask=attn_mask,
            self_telemetry=tel_tensor,
        )
        e_next, _alpha = self.dynamics(
            e_prev=self.state.vector.unsqueeze(0),
            appraisal_target=target,
            rumination_delta=rumination,
        )
        self.state = AffectiveState(vector=e_next[0].detach())

        # Extract highest-salience token hidden vector as potential latent-jump attractor
        peak_idx = int(token_salience[0].argmax().item())
        trigger_vec = h_msg[0, peak_idx].detach()
        return self.state, token_salience[0].detach(), trigger_vec

    @torch.no_grad()
    def chat_turn(
        self,
        user_text: str,
        override_state: Optional[AffectiveState] = None,
        do_sample: bool = True,
    ) -> TurnResult:
        """Process one natural-language turn with dynamic weights & mechanistic modulation."""
        if override_state is not None:
            self.state = AffectiveState(
                vector=override_state.vector.to(self.device, dtype=torch.float32)
            )
            token_salience = None
            trigger_vec = None
        else:
            _, token_salience, trigger_vec = self.appraise_and_update(user_text)

        self.history.append({"role": "user", "content": user_text})
        prompt_text = self._format_conversation(self.history)
        prompt_enc = self.tokenizer(prompt_text, return_tensors="pt")
        full_ids = prompt_enc["input_ids"].to(self.device)
        prompt_len = full_ids.shape[1]

        # 1. Dynamically update LoRA weights W_eff(e_t)
        self.lora_controller.apply_state(self.state.vector)

        # 2. Activate mechanistic hooks (jitter, attention sharpness, head dampening, refinement)
        plan: PacingPlan = self.mechanisms.activate(
            self.state, trigger_hidden_vec=trigger_vec
        )

        # Build aligned salience vector across the prompt
        aligned_salience = None
        if token_salience is not None:
            aligned_salience = torch.zeros(prompt_len, device=self.device, dtype=torch.float32)
            n_sal = min(token_salience.shape[0], prompt_len)
            aligned_salience[-n_sal:] = token_salience[-n_sal:]

        # 3. Configure all 4 affective logits processors (think_proc LAST so forced </think> is never disturbed)
        think_proc = ThinkBudgetLogitsProcessor(
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
            think_budget=plan.think_budget_tokens,
            prompt_len=prompt_len,
            grace_tokens=self.config.mechanisms.think_grace_tokens,
            sentence_end_ids=self.sentence_end_ids,
        )
        eos_proc = DepletionEOSLogitsProcessor(
            eos_token_id=int(self.tokenizer.eos_token_id or 0),
            max_eos_bias=plan.eos_bias,
            prompt_len=prompt_len,
            think_start_id=self.think_start_id,
            think_end_id=self.think_end_id,
            min_visible_tokens=self.config.mechanisms.min_visible_tokens,
        )
        conf_proc = ConfidenceLogitsProcessor(confidence_scale=plan.confidence_scale)
        nov_proc = AffectiveNoveltyRepetitionProcessor(
            repetition_penalty=plan.repetition_penalty,
            novelty_boost=plan.novelty_boost,
            prompt_len=prompt_len,
        )
        logits_processors = LogitsProcessorList([conf_proc, nov_proc, eos_proc, think_proc])

        # 4. Run generation (handling sticky vs recomputed KV-cache)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": plan.max_new_tokens,
            "do_sample": do_sample,
            "logits_processor": logits_processors,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = plan.temperature
            gen_kwargs["top_p"] = plan.top_p

        reused_sticky = False
        if (
            self.config.kv_cache_mode == "sticky"
            and self.past_key_values is not None
            and self.cached_prefix_ids is not None
        ):
            prev_ids = self.cached_prefix_ids
            curr_ids = full_ids[0]
            max_common = min(prev_ids.shape[0], curr_ids.shape[0] - 1)
            common_len = 0
            while common_len < max_common and int(prev_ids[common_len]) == int(curr_ids[common_len]):
                common_len += 1
            if common_len > 0 and hasattr(self.past_key_values, "get_seq_length"):
                cache_len = int(self.past_key_values.get_seq_length())
                if common_len < cache_len and hasattr(self.past_key_values, "crop"):
                    to_remove = cache_len - common_len
                    try:
                        # transformers >= 5.x expects negative count of tokens to remove
                        self.past_key_values.crop(-to_remove)
                    except ValueError:
                        # transformers 4.x legacy API expects positive target size
                        self.past_key_values.crop(common_len)
                if int(self.past_key_values.get_seq_length()) == common_len:
                    gen_kwargs["past_key_values"] = self.past_key_values
                    gen_kwargs["attention_mask"] = torch.ones_like(full_ids)
                    reused_sticky = True

        if not reused_sticky:
            # Fresh full forward pass with 4D recency/primacy/salience/contempt attention bias
            attn_impl = getattr(self.model.config, "_attn_implementation", "")
            if attn_impl in ("eager", "sdpa"):
                bias_4d = build_affective_attention_bias(
                    seq_len=prompt_len,
                    token_salience=aligned_salience,
                    recency_bias=plan.recency_bias,
                    salience_bias=plan.salience_bias,
                    primacy_bias=plan.primacy_bias,
                    device=self.device,
                    dtype=next(self.model.parameters()).dtype,
                )
                # generate() expects 2D attention_mask, so prefill with 4D bias to seed KV cache
                if bias_4d is not None and prompt_len > 1:
                    prefill = self.model(
                        input_ids=full_ids[:, :-1],
                        attention_mask=bias_4d[:, :, :-1, :-1],
                        use_cache=True,
                    )
                    gen_kwargs["past_key_values"] = prefill.past_key_values
            gen_kwargs["attention_mask"] = torch.ones_like(full_ids)

        out = self.model.generate(input_ids=full_ids, **gen_kwargs)

        # Save sticky KV cache and exact token prefix if requested
        if self.config.kv_cache_mode == "sticky" and hasattr(out, "past_key_values"):
            self.past_key_values = out.past_key_values
            self.cached_prefix_ids = out.sequences[0].detach().clone()
        else:
            self.past_key_values = None
            self.cached_prefix_ids = None

        new_tokens = out.sequences[0, prompt_len:]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
        clean_raw = raw_text.replace(self.tokenizer.eos_token or "", "").strip()
        thinking, response = split_thinking_and_response(clean_raw)
        if not response and thinking:
            response = thinking

        # Compute token entropies for self-rumination on the next turn
        token_entropies: List[float] = []
        if out.scores:
            for step_logits in out.scores:
                probs = torch.softmax(step_logits[0].float(), dim=-1)
                ent = -(probs * probs.clamp(min=1e-9).log()).sum().item()
                if not torch.isnan(torch.tensor(ent)) and not torch.isinf(torch.tensor(ent)):
                    token_entropies.append(ent)

        self.last_self_telemetry = SelfTelemetry.from_generation(
            text=clean_raw,
            token_entropies=token_entropies,
            budget_truncated=think_proc.was_truncated,
        )
        self.history.append({"role": "assistant", "content": response})

        return TurnResult(
            response=response,
            thinking=thinking,
            raw_output=clean_raw,
            state=self.state.to_dict(),
            pacing=plan.to_dict(),
            lora_telemetry=self.lora_controller.telemetry(),
            self_telemetry={
                "mean_entropy": round(self.last_self_telemetry.mean_entropy, 3),
                "max_entropy": round(self.last_self_telemetry.max_entropy, 3),
                "repetition_ratio": round(self.last_self_telemetry.repetition_ratio, 3),
                "budget_truncated": self.last_self_telemetry.budget_truncated,
                "hedging_rate": round(self.last_self_telemetry.hedging_rate, 3),
            },
            latent_jumps=self.mechanisms.jump_count_last_turn,
            think_truncated=think_proc.was_truncated,
            kv_cache_mode=self.config.kv_cache_mode,
        )

    def save_affective_checkpoint(self, save_dir: str) -> None:
        """Save only the lightweight affective modules (~20-60 MB), not the base LLM."""
        os.makedirs(save_dir, exist_ok=True)
        payload = {
            "appraisal": self.appraisal.state_dict(),
            "dynamics": self.dynamics.state_dict(),
            "dynamic_lora": self.lora_controller.adapter_state_dict(),
            "semantic_subspaces": {
                k: v.cpu() for k, v in self.mechanisms.semantic_subspaces.items()
            },
            "reasoning_head_masks": {
                k: v.cpu() for k, v in self.mechanisms.reasoning_head_masks.items()
            },
        }
        torch.save(payload, os.path.join(save_dir, "affective_weights.pt"))

    def load_affective_checkpoint(self, save_dir: str) -> None:
        ckpt_path = save_dir if os.path.isfile(save_dir) else os.path.join(save_dir, "affective_weights.pt")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if "appraisal" in payload:
            self.appraisal.load_state_dict(payload["appraisal"])
        if "dynamics" in payload:
            self.dynamics.load_state_dict(payload["dynamics"])
        if "dynamic_lora" in payload:
            self.lora_controller.load_adapter_state_dict(payload["dynamic_lora"])
        if "semantic_subspaces" in payload:
            self.mechanisms.set_subspace_bases(payload["semantic_subspaces"])
        if "reasoning_head_masks" in payload:
            self.mechanisms.set_reasoning_head_masks(payload["reasoning_head_masks"])
