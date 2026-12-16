"""Custom Affective Model Runner (OpenAI & Ollama-compatible HTTP server + multi-session engine).

Cleanly implements BOTH server architectures behind one unified API:
  - engine="hooks"  (Implementation #2 — Custom Runner around hook-based v0.3 AffectiveLLM):
      Runner orchestrates session state, hooks, logits processors, persistence, and streaming.
  - engine="native" (Implementation #3 — Combo: Standalone LG-FWT + Thin Runner):
      Standalone AffectiveQwen3ForCausalLM performs ALL neural/affective/budgeting work
      natively (zero hooks, zero external logits processors, true multi-user batching B > 1),
      while the thin runner handles ONLY what a serving layer adds:
        * OpenAI (/v1/chat/completions) & Ollama (/api/chat) HTTP APIs
        * SSE token streaming + optional affective pacing delays + live sideband telemetry
        * Multi-session SQLite disk persistence (anti-hijack: no manual state-override endpoint!)
        * True heterogeneous multi-user batching (/v1/batch/chat)
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from affective_llm.appraisal import SelfTelemetry
from affective_llm.manifold import AffectiveState
from affective_llm.model import AffectiveLLM, split_thinking_and_response
from affective_llm.native_arch import AffectiveLimbicState, AffectiveQwen3ForCausalLM
from affective_llm.session_store import AffectiveSessionStore, SessionRecord


# ---------------------------------------------------------------------------
# Engine Adapters: Hooks Engine (Impl #2) vs. Thin Native Combo Engine (Impl #3)
# ---------------------------------------------------------------------------


from dataclasses import asdict


class HooksRunnerEngine:
    """Implementation #2: Custom Runner wrapping the hook-based AffectiveLLM."""

    engine_name = "hooks"
    hook_free_model = False
    batch_capable = False

    def __init__(self, agent: AffectiveLLM, store: AffectiveSessionStore):
        self.agent = agent
        self.store = store
        self.model_name = agent.config.model_name
        # Keep hot per-session sticky KV-cache in RAM while persisting e_t/history to SQLite
        self._hot_kv: Dict[str, Tuple[Any, Optional[torch.Tensor]]] = {}

    def _restore_session(self, session_id: str, system_prompt: Optional[str] = None) -> SessionRecord:
        rec = self.store.get(session_id)
        if rec is None:
            self.agent.system_prompt = system_prompt or self.agent.system_prompt
            self.agent.reset_session()
            return SessionRecord(
                session_id=session_id,
                engine=self.engine_name,
                state_payload={
                    "e_t": self.agent.state.vector.detach().cpu().tolist(),
                    "self_telemetry": asdict(self.agent.last_self_telemetry),
                },
                history=list(self.agent.history),
                last_telemetry={},
                turn_count=0,
                updated_at=time.time(),
            )

        self.agent.state = AffectiveState(
            vector=torch.tensor(rec.state_payload["e_t"], device=self.agent.device, dtype=torch.float32)
        )
        tel = rec.state_payload.get("self_telemetry", {})
        self.agent.last_self_telemetry = SelfTelemetry(
            mean_entropy=float(tel.get("mean_entropy", 0.0)),
            max_entropy=float(tel.get("max_entropy", 0.0)),
            repetition_ratio=float(tel.get("repetition_ratio", 0.0)),
            budget_truncated=float(tel.get("budget_truncated", 0.0)),
            hedging_rate=float(tel.get("hedging_rate", 0.0)),
        )
        self.agent.history = list(rec.history)
        if session_id in self._hot_kv:
            self.agent.past_key_values, self.agent.cached_prefix_ids = self._hot_kv[session_id]
        else:
            self.agent.past_key_values = None
            self.agent.cached_prefix_ids = None
        return rec

    def run_turn(
        self,
        session_id: str,
        user_text: str,
        system_prompt: Optional[str] = None,
        do_sample: bool = True,
        max_new_tokens_cap: Optional[int] = None,
    ) -> Dict[str, Any]:
        rec = self._restore_session(session_id, system_prompt=system_prompt)
        res = self.agent.chat_turn(user_text, do_sample=do_sample)
        self._hot_kv[session_id] = (self.agent.past_key_values, self.agent.cached_prefix_ids)

        telemetry = {
            "engine": self.engine_name,
            "hook_free_model": self.hook_free_model,
            "state": res.state,
            "pacing": res.pacing,
            "lora_telemetry": res.lora_telemetry,
            "latent_jumps": res.latent_jumps,
            "think_truncated": res.think_truncated,
        }
        updated = SessionRecord(
            session_id=session_id,
            engine=self.engine_name,
            state_payload={
                "e_t": self.agent.state.vector.detach().cpu().tolist(),
                "self_telemetry": asdict(self.agent.last_self_telemetry),
            },
            history=list(self.agent.history),
            last_telemetry=telemetry,
            turn_count=rec.turn_count + 1,
            updated_at=time.time(),
        )
        self.store.save(updated)
        return {
            "session_id": session_id,
            "response": res.response,
            "thinking": res.thinking,
            "turn_count": updated.turn_count,
            "telemetry": telemetry,
        }

    def run_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Hook engine executes sequentially per session
        return [
            self.run_turn(
                session_id=it["session_id"],
                user_text=it["user_text"],
                system_prompt=it.get("system_prompt"),
                do_sample=it.get("do_sample", True),
                max_new_tokens_cap=it.get("max_new_tokens_cap"),
            )
            for it in items
        ]

    def reset_session(self, session_id: str) -> bool:
        self._hot_kv.pop(session_id, None)
        return self.store.delete(session_id)


class NativeComboRunnerEngine:
    """Implementation #3 (Combo): Standalone LG-FWT architecture does ALL neural/affective/
    budgeting work natively; this thin runner handles ONLY session persistence, API shaping,
    streaming, and heterogeneous multi-user batching!
    """

    engine_name = "native"
    hook_free_model = True
    batch_capable = True

    def __init__(self, model: AffectiveQwen3ForCausalLM, store: AffectiveSessionStore):
        self.model = model
        self.store = store
        self.model_name = model.config.model_name

    def _load_or_init(
        self, session_id: str, system_prompt: Optional[str] = None
    ) -> Tuple[AffectiveLimbicState, List[Dict[str, str]], int]:
        rec = self.store.get(session_id)
        if rec is None:
            st = AffectiveLimbicState.init_neutral(
                1, self.model.config, self.model.hidden_size, self.model.mem_dim, self.model.device
            )
            hist = [{"role": "system", "content": system_prompt or self.model.system_prompt}]
            return st, hist, 0
        st = AffectiveLimbicState.from_serializable(rec.state_payload, device=self.model.device)
        return st, list(rec.history), rec.turn_count

    def run_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute B concurrent user sessions (potentially in COMPLETELY different emotional
        states!) inside ONE fused batched forward pass of AffectiveQwen3ForCausalLM!
        """
        if not items:
            return []
        states: List[AffectiveLimbicState] = []
        histories: List[List[Dict[str, str]]] = []
        turn_counts: List[int] = []
        prompts: List[str] = []
        user_msgs: List[str] = []

        for it in items:
            st, hist, t_cnt = self._load_or_init(it["session_id"], it.get("system_prompt"))
            hist.append({"role": "user", "content": it["user_text"]})
            prompts.append(self.model._format_messages(hist))
            user_msgs.append(it["user_text"])
            states.append(st)
            histories.append(hist)
            turn_counts.append(t_cnt)

        batched_state = AffectiveLimbicState.concat(states)
        do_sample = bool(items[0].get("do_sample", True))
        cap = items[0].get("max_new_tokens_cap")

        texts, updated_batch_state, plans, lora_tel, _ = self.model.generate_batch_native(
            prompts=prompts,
            affective_state=batched_state,
            user_messages_for_appraisal=user_msgs,
            do_sample=do_sample,
            max_new_tokens_cap=cap,
        )

        outputs: List[Dict[str, Any]] = []
        for idx, it in enumerate(items):
            sid = it["session_id"]
            st_i = updated_batch_state.slice_item(idx)
            thinking, response = split_thinking_and_response(texts[idx])
            if not response and thinking:
                response = thinking
            hist = histories[idx]
            hist.append({"role": "assistant", "content": response})

            aff_dict = AffectiveState(vector=st_i.e_t[0]).to_dict()
            telemetry = {
                "engine": self.engine_name,
                "hook_free_model": self.hook_free_model,
                "batched_with_size": len(items),
                "state": aff_dict,
                "pacing": plans[idx].to_dict(),
                "lora_telemetry": lora_tel[idx],
                "latent_jumps": int(st_i.jump_counts[0].item()),
                "think_truncated": bool(st_i.think_truncated[0].item()),
                "fast_mem_norm": round(float(st_i.fast_mem[0].norm().item()), 4),
            }
            new_turns = turn_counts[idx] + 1
            self.store.save(
                SessionRecord(
                    session_id=sid,
                    engine=self.engine_name,
                    state_payload=st_i.to_serializable(),
                    history=hist,
                    last_telemetry=telemetry,
                    turn_count=new_turns,
                    updated_at=time.time(),
                )
            )
            outputs.append({
                "session_id": sid,
                "response": response,
                "thinking": thinking,
                "turn_count": new_turns,
                "telemetry": telemetry,
            })
        return outputs

    def run_turn(
        self,
        session_id: str,
        user_text: str,
        system_prompt: Optional[str] = None,
        do_sample: bool = True,
        max_new_tokens_cap: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self.run_batch([{
            "session_id": session_id,
            "user_text": user_text,
            "system_prompt": system_prompt,
            "do_sample": do_sample,
            "max_new_tokens_cap": max_new_tokens_cap,
        }])[0]

    def reset_session(self, session_id: str) -> bool:
        return self.store.delete(session_id)

    def run_decision_batch(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Execute B concurrent System-1 decision calls (each in its own persisted session mood)."""
        if not items:
            return []
        states: List[AffectiveLimbicState] = []
        histories: List[List[Dict[str, str]]] = []
        turn_counts: List[int] = []

        for it in items:
            st, hist, t_cnt = self._load_or_init(it["session_id"])
            states.append(st)
            histories.append(hist)
            turn_counts.append(t_cnt)

        batched_state = AffectiveLimbicState.concat(states)
        results, updated_batch_state = self.model.decide_batch(
            items=items,
            affective_state=batched_state,
        )

        outputs: List[Dict[str, Any]] = []
        for idx, (it, res) in enumerate(zip(items, results)):
            sid = it["session_id"]
            st_i = updated_batch_state.slice_item(idx)
            new_turns = turn_counts[idx] + (1 if res.trigger_appraised else 0)
            telemetry = {
                "engine": self.engine_name,
                "hook_free_model": self.hook_free_model,
                "batched_with_size": len(items),
                "state": res.state,
                "pacing": res.pacing,
                "lora_telemetry": res.lora_telemetry,
                "decision_adapter_active": res.decision_adapter_active,
                "latent_jumps": res.latent_jumps,
                "trigger_appraised": res.trigger_appraised,
                "include_trigger_in_context": res.include_trigger_in_context,
                "fast_mem_norm": round(float(st_i.fast_mem[0].norm().item()), 4),
            }
            self.store.save(
                SessionRecord(
                    session_id=sid,
                    engine=self.engine_name,
                    state_payload=st_i.to_serializable(),
                    history=histories[idx],
                    last_telemetry=telemetry,
                    turn_count=new_turns,
                    updated_at=time.time(),
                )
            )
            outputs.append({
                "session_id": sid,
                "turn_count": new_turns,
                "decisions": [d.to_dict() for d in res.decisions],
                "latency_ms": round(float(res.latency_ms), 2),
                "architecture": res.architecture,
                "affective": telemetry,
            })
        return outputs

    def run_decision(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return self.run_decision_batch([item])[0]


# ---------------------------------------------------------------------------
# FastAPI OpenAI / Ollama-Compatible Runner Application
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "affective-qwen3-4b"
    messages: List[ChatMessage]
    session_id: Optional[str] = None
    stream: bool = False
    do_sample: bool = True
    max_tokens: Optional[int] = None
    simulate_pacing: bool = False


class BatchItemRequest(BaseModel):
    session_id: str
    user_text: str
    system_prompt: Optional[str] = None
    do_sample: bool = True
    max_tokens: Optional[int] = None


class BatchChatRequest(BaseModel):
    items: List[BatchItemRequest] = Field(..., min_length=1)


class DecisionQuestionRequest(BaseModel):
    id: Optional[str] = None
    type: str = "choice"  # "choice" | "noul" | "score"
    prompt: str
    options: Optional[List[str]] = None
    levels: Optional[List[str]] = None
    values: Optional[List[float]] = None
    yes_label: str = "Yes"
    no_label: str = "No"


class DecisionRequest(BaseModel):
    session_id: Optional[str] = None
    state: str
    questions: List[DecisionQuestionRequest] = Field(..., min_length=1)
    trigger_message: Optional[str] = None
    include_trigger_in_context: Optional[bool] = None
    do_sample: bool = False
    system_instruction: Optional[str] = None


class BatchDecisionRequest(BaseModel):
    items: List[DecisionRequest] = Field(..., min_length=1)


def _extract_latest_user_and_system(messages: List[ChatMessage]) -> Tuple[str, Optional[str]]:
    sys_prompt: Optional[str] = None
    user_text: Optional[str] = None
    for m in messages:
        if m.role == "system" and sys_prompt is None:
            sys_prompt = m.content
        if m.role == "user":
            user_text = m.content
    if user_text is None:
        raise HTTPException(status_code=400, detail="At least one user message is required.")
    return user_text, sys_prompt


def create_runner_app(
    engine: HooksRunnerEngine | NativeComboRunnerEngine,
    store: AffectiveSessionStore,
) -> FastAPI:
    """Build the OpenAI + Ollama-compatible Affective Model Runner FastAPI application."""
    app = FastAPI(
        title="Affective Fast-Weight Model Runner (affective-serve)",
        version="0.3.0",
        description="OpenAI & Ollama-compatible stateful runner for Affective Fast-Weight Qwen3-4B.",
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "engine": engine.engine_name,
            "hook_free_model": engine.hook_free_model,
            "batch_capable": engine.batch_capable,
            "model": engine.model_name,
            "active_sessions": len(store.list_sessions()),
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": f"affective-qwen3-4b-{engine.engine_name}",
                    "object": "model",
                    "owned_by": "affective-llm",
                    "meta": {
                        "engine": engine.engine_name,
                        "hook_free_model": engine.hook_free_model,
                        "batch_capable": engine.batch_capable,
                    },
                }
            ],
        }

    @app.get("/v1/sessions")
    def list_sessions() -> Dict[str, Any]:
        return {"sessions": store.list_sessions()}

    @app.get("/v1/sessions/{session_id}/state")
    def get_session_state(session_id: str) -> Dict[str, Any]:
        rec = store.get(session_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {
            "session_id": rec.session_id,
            "engine": rec.engine,
            "turn_count": rec.turn_count,
            "telemetry": rec.last_telemetry,
            "updated_at": rec.updated_at,
        }

    @app.delete("/v1/sessions/{session_id}")
    def delete_session(session_id: str) -> Dict[str, Any]:
        deleted = engine.reset_session(session_id)
        return {"session_id": session_id, "deleted": deleted}

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(
        req: OpenAIChatRequest,
        x_affective_session_id: Optional[str] = Header(default=None),
    ):
        sid = req.session_id or x_affective_session_id or f"sess_{uuid.uuid4().hex[:8]}"
        user_text, sys_prompt = _extract_latest_user_and_system(req.messages)

        res = engine.run_turn(
            session_id=sid,
            user_text=user_text,
            system_prompt=sys_prompt,
            do_sample=req.do_sample,
            max_new_tokens_cap=req.max_tokens,
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            async def sse_gen() -> AsyncGenerator[str, None]:
                # 1. Emit sideband affective state telemetry chunk first
                tel_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "session_id": sid,
                    "affective": res["telemetry"],
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(tel_chunk)}\n\n"

                delay_s = (
                    res["telemetry"]["pacing"].get("simulated_token_delay_ms", 0.0) / 1000.0
                    if req.simulate_pacing
                    else 0.0
                )
                words = res["response"].split(" ")
                for i, w in enumerate(words):
                    piece = w if i == 0 else " " + w
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    if delay_s > 0:
                        await asyncio.sleep(min(delay_s, 0.08))

                done_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "session_id": sid,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": res["response"],
                        "reasoning_content": res["thinking"],
                    },
                    "finish_reason": "stop",
                }
            ],
            "affective": res["telemetry"],
        }

    @app.post("/api/chat")
    def ollama_chat(req: OpenAIChatRequest) -> Dict[str, Any]:
        """Ollama-compatible `/api/chat` endpoint with attached affective telemetry."""
        sid = req.session_id or "ollama_default"
        user_text, sys_prompt = _extract_latest_user_and_system(req.messages)
        res = engine.run_turn(
            session_id=sid,
            user_text=user_text,
            system_prompt=sys_prompt,
            do_sample=req.do_sample,
            max_new_tokens_cap=req.max_tokens,
        )
        return {
            "model": req.model,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session_id": sid,
            "message": {"role": "assistant", "content": res["response"]},
            "thinking": res["thinking"],
            "done": True,
            "affective": res["telemetry"],
        }

    @app.post("/v1/batch/chat")
    def batch_chat(req: BatchChatRequest) -> Dict[str, Any]:
        """Heterogeneous multi-user batch endpoint (runs B users in different moods in ONE
        batched GPU forward pass when engine='native'!).
        """
        payload = [
            {
                "session_id": it.session_id,
                "user_text": it.user_text,
                "system_prompt": it.system_prompt,
                "do_sample": it.do_sample,
                "max_new_tokens_cap": it.max_tokens,
            }
            for it in req.items
        ]
        results = engine.run_batch(payload)
        return {
            "engine": engine.engine_name,
            "true_batched_execution": engine.batch_capable,
            "batch_size": len(results),
            "results": results,
        }

    def _decision_item_from_req(req: DecisionRequest, header_sid: Optional[str] = None) -> Dict[str, Any]:
        sid = req.session_id or header_sid or f"sess_{uuid.uuid4().hex[:8]}"
        qs: List[Dict[str, Any]] = []
        for idx, q in enumerate(req.questions):
            qd: Dict[str, Any] = {
                "id": q.id or f"q{idx}",
                "type": q.type,
                "prompt": q.prompt,
                "yes_label": q.yes_label,
                "no_label": q.no_label,
            }
            if q.options is not None:
                qd["options"] = q.options
            if q.levels is not None:
                qd["levels"] = q.levels
            if q.values is not None:
                qd["values"] = q.values
            qs.append(qd)
        return {
            "session_id": sid,
            "state": req.state,
            "questions": qs,
            "trigger_message": req.trigger_message,
            "include_trigger_in_context": req.include_trigger_in_context,
            "do_sample": req.do_sample,
            "system_instruction": req.system_instruction,
        }

    @app.post("/v1/decisions")
    def decisions_endpoint(
        req: DecisionRequest,
        x_affective_session_id: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        """System-1 two-phase decoupled affective decision model endpoint (0 generated tokens).

        Optional `trigger_message` updates the session's 12D affective state & fast weights first;
        then `questions` (`choice` | `noul` | `score`) are evaluated against `state` without
        including `trigger_message` in the decision context (unless `include_trigger_in_context=true`).
        """
        if not isinstance(engine, NativeComboRunnerEngine):
            raise HTTPException(
                status_code=501,
                detail="/v1/decisions requires --engine native (AffectiveQwen3ForCausalLM).",
            )
        item = _decision_item_from_req(req, header_sid=x_affective_session_id)
        try:
            return engine.run_decision(item)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/batch/decisions")
    def batch_decisions_endpoint(req: BatchDecisionRequest) -> Dict[str, Any]:
        """Heterogeneous multi-user batched System-1 decisions across distinct session moods."""
        if not isinstance(engine, NativeComboRunnerEngine):
            raise HTTPException(
                status_code=501,
                detail="/v1/batch/decisions requires --engine native (AffectiveQwen3ForCausalLM).",
            )
        payload = [_decision_item_from_req(it) for it in req.items]
        try:
            results = engine.run_decision_batch(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "engine": engine.engine_name,
            "true_batched_execution": engine.batch_capable,
            "batch_size": len(results),
            "results": results,
        }

    return app


def cli_main() -> None:
    """Console script entrypoint for `affective-serve`."""
    import argparse
    import os
    import uvicorn

    from affective_llm.config import AffectiveConfig

    parser = argparse.ArgumentParser(
        description="Serve Affective Fast-Weight Qwen3-4B (OpenAI, Ollama & System-1 Decisions API)"
    )
    parser.add_argument("--engine", choices=["native", "hooks"], default="native")
    parser.add_argument("--model-name", default="Qwen/Qwen3-4B")
    parser.add_argument("--checkpoint", default="colab_outputs/affective_weights_v03.pt")
    parser.add_argument(
        "--decision-adapter",
        default=None,
        help="Optional Variant B layered decision adapter (.pt) loaded on top of the base checkpoint",
    )
    parser.add_argument("--kv-cache-mode", choices=["sticky", "recompute"], default="sticky")
    parser.add_argument("--db-path", default="affective_sessions.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()

    cfg = AffectiveConfig(model_name=args.model_name, kv_cache_mode=args.kv_cache_mode)
    store = AffectiveSessionStore(db_path=args.db_path)

    ckpt_arg = args.checkpoint if (args.checkpoint and os.path.exists(args.checkpoint)) else None
    if args.engine == "native":
        print(f"[affective-serve] Starting COMBO mode (Standalone Native LG-FWT + Thin Runner) from {ckpt_arg}")
        model = AffectiveQwen3ForCausalLM.from_pretrained_v03(cfg, checkpoint_path_or_dir=ckpt_arg)
        if args.decision_adapter and os.path.exists(args.decision_adapter):
            model.load_decision_adapter(args.decision_adapter)
        engine: Any = NativeComboRunnerEngine(model, store)
    else:
        print(f"[affective-serve] Starting CUSTOM RUNNER mode (Hook-Based v0.3 AffectiveLLM) from {ckpt_arg}")
        agent = AffectiveLLM.from_pretrained(cfg, checkpoint_dir=ckpt_arg)
        engine = HooksRunnerEngine(agent, store)

    app = create_runner_app(engine, store)
    uvicorn.run(app, host=args.host, port=args.port)
