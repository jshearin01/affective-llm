"""Dynamic Basis-LoRA and Hypernetwork weight router for on-demand emotional weight shifts."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from affective_llm.config import DynamicLoRAConfig


class AffectiveBasisLoRALinear(nn.Module):
    """Wraps a frozen linear projection with M continuous-routed LoRA basis adapters.

    Computes:
        y = W_0(x) + gain * sum_{m=1}^M w_m * (alpha / r) * B_m(A_m(dropout(x)))

    where routing weights w in R^M (and scalar layer gain) are produced on demand by
    AffectiveHyperRouter(e_t). Works transparently with nn.Linear and 4-bit Linear4bit.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        num_bases: int,
        rank: int,
        alpha: float = 16.0,
        dropout: float = 0.05,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.num_bases = num_bases
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.layer_idx = layer_idx

        # Extract dimensions robustly (works for nn.Linear & bitsandbytes Linear4bit)
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)

        # Freeze base weights
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        # Batched low-rank bases: A: [M, r, in_features], B: [M, out_features, r]
        # Keep adapters in fp32/bf16 on same device as base layer
        ref_param = next(base_layer.parameters())
        device = ref_param.device
        # Use float32 for quantized base layers (standard QLoRA practice) or match floating dtype
        adapter_dtype = (
            ref_param.dtype
            if ref_param.dtype in (torch.float32, torch.bfloat16, torch.float16)
            else torch.float32
        )

        self.lora_A = nn.Parameter(
            torch.empty(num_bases, rank, self.in_features, device=device, dtype=adapter_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(num_bases, self.out_features, rank, device=device, dtype=adapter_dtype)
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.reset_parameters()

        # Dynamic runtime routing coefficients set by DynamicLoRAController
        self._active_weights: Optional[torch.Tensor] = None  # [M] or [B, M]
        self._active_gain: Optional[torch.Tensor] = None  # scalar or [B, 1]

    def reset_parameters(self) -> None:
        # Kaiming init for A, zero init for B so model starts identically to pretrained W_0
        for m in range(self.num_bases):
            nn.init.kaiming_uniform_(self.lora_A[m], a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def set_routing(
        self,
        weights: Optional[torch.Tensor],
        gain: Optional[torch.Tensor] = None,
    ) -> None:
        self._active_weights = weights
        self._active_gain = gain

    def effective_delta_weight(self, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Materialize explicit Delta W(e_t) of shape [out_features, in_features] for analysis."""
        w = weights if weights is not None else self._active_weights
        if w is None:
            return torch.zeros(
                self.out_features,
                self.in_features,
                device=self.lora_A.device,
                dtype=self.lora_A.dtype,
            )
        if w.ndim == 2:
            w = w[0]
        w = w.to(device=self.lora_A.device, dtype=self.lora_A.dtype)
        # [M, out, r] @ [M, r, in] -> [M, out, in], then mix by w
        deltas = torch.bmm(self.lora_B, self.lora_A)
        delta_w = torch.einsum("m,moi->oi", w, deltas) * self.scaling
        if self._active_gain is not None:
            g = self._active_gain
            if g.ndim > 0:
                g = g.reshape(-1)[0]
            delta_w = delta_w * g.to(device=delta_w.device, dtype=delta_w.dtype)
        return delta_w

    def orthogonality_loss(self) -> torch.Tensor:
        """Encourage the M basis adapters to span distinct directions in weight space."""
        # Fast proxy using A_m rows & B_m columns (avoids materializing full [M, out, in])
        a_flat = F.normalize(self.lora_A.float().reshape(self.num_bases, -1), dim=-1)
        b_flat = F.normalize(self.lora_B.float().reshape(self.num_bases, -1), dim=-1)
        gram_a = a_flat @ a_flat.T
        gram_b = b_flat @ b_flat.T
        eye = torch.eye(self.num_bases, device=gram_a.device, dtype=gram_a.dtype)
        off_a = ((gram_a - eye) ** 2).mean()
        # Only penalize B once B has non-zero norm
        b_norm = self.lora_B.float().norm()
        off_b = ((gram_b - eye) ** 2).mean() if b_norm > 1e-6 else gram_a.new_zeros(())
        return off_a + off_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self._active_weights is None:
            return base_out

        # Compute in activation dtype (e.g. bf16 on L4/A100/H100, fp32 on CPU) and
        # apply basis routing weights w in the tiny [..., M, r] bottleneck BEFORE
        # projecting with lora_B. Algebraically identical to sum_m w_m (x A_m^T B_m^T)
        # while avoiding materializing [..., M, out_features] (~12-40x lower activation VRAM).
        compute_dtype = base_out.dtype
        x_in = self.dropout(x).to(dtype=compute_dtype)
        m, r, in_f = self.lora_A.shape
        out_f = self.lora_B.shape[1]

        a_flat = self.lora_A.to(dtype=compute_dtype).reshape(m * r, in_f)
        # hidden: [..., M, r]
        hidden = F.linear(x_in, a_flat).unflatten(-1, (m, r))

        w = self._active_weights.to(device=hidden.device, dtype=compute_dtype)
        if w.ndim == 1:
            # Broadcast [M] across all leading dims -> [..., M, 1]
            w_view = w.view(*([1] * (hidden.ndim - 2)), m, 1)
        elif w.ndim == 2:
            # Per-batch-item weights [B, M] -> [B, 1, ..., M, 1]
            w_view = w.view(w.shape[0], *([1] * (hidden.ndim - 3)), m, 1)
        else:
            raise ValueError(f"Unsupported routing weight shape: {tuple(w.shape)}")

        weighted_flat = (hidden * w_view).flatten(-2)  # [..., M * r]
        b_flat = self.lora_B.to(dtype=compute_dtype).permute(1, 0, 2).reshape(out_f, m * r)
        delta = F.linear(weighted_flat, b_flat)

        delta = delta * self.scaling
        if self._active_gain is not None:
            g = self._active_gain.to(device=delta.device, dtype=compute_dtype)
            while g.ndim < delta.ndim:
                g = g.unsqueeze(-1)
            delta = delta * g

        return base_out + delta


class AffectiveHyperRouter(nn.Module):
    """Maps continuous emotional state e_t -> per-layer LoRA routing weights & gains."""

    def __init__(
        self,
        state_dim: int,
        num_hooked_layers: int,
        num_bases: int,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_hooked_layers = num_hooked_layers
        self.num_bases = num_bases

        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Unconstrained signed basis coefficients (allows interpolation + inhibition)
        self.weight_head = nn.Linear(hidden_dim, num_hooked_layers * num_bases)
        # Layer-wise modulation gain in [0, 2] centered around 1.0
        self.gain_head = nn.Linear(hidden_dim, num_hooked_layers)

        nn.init.normal_(self.weight_head.weight, std=0.1)
        nn.init.zeros_(self.weight_head.bias)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.zeros_(self.gain_head.bias)

    def forward(self, e_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute routing coefficients from affective state.

        Args:
            e_t: [state_dim] or [B, state_dim]

        Returns:
            weights: [L_hook, M] or [B, L_hook, M] in (-2, 2)
            gains:   [L_hook] or [B, L_hook] in (0, 2)
        """
        single = e_t.ndim == 1
        x = e_t.unsqueeze(0) if single else e_t
        x = x.to(device=self.trunk[0].weight.device, dtype=self.trunk[0].weight.dtype)
        h = self.trunk(x)
        weights = 2.0 * torch.tanh(self.weight_head(h)).view(
            x.shape[0], self.num_hooked_layers, self.num_bases
        )
        gains = 2.0 * torch.sigmoid(self.gain_head(h))  # starts at 1.0
        if single:
            return weights[0], gains[0]
        return weights, gains


class DynamicLoRAController(nn.Module):
    """Owns the hypernetwork router and manages all injected AffectiveBasisLoRALinear layers."""

    def __init__(
        self,
        hooked_layer_indices: List[int],
        modules_by_layer: Dict[int, List[AffectiveBasisLoRALinear]],
        state_dim: int,
        config: DynamicLoRAConfig,
    ):
        super().__init__()
        self.config = config
        self.hooked_layer_indices = sorted(hooked_layer_indices)
        self.layer_to_pos = {idx: pos for pos, idx in enumerate(self.hooked_layer_indices)}
        self.modules_by_layer = modules_by_layer

        self.router = AffectiveHyperRouter(
            state_dim=state_dim,
            num_hooked_layers=len(self.hooked_layer_indices),
            num_bases=config.num_bases,
            hidden_dim=config.router_hidden_dim,
        )
        self._last_weights: Optional[torch.Tensor] = None
        self._last_gains: Optional[torch.Tensor] = None

    def apply_state(self, e_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute dynamic weights from e_t and push them to all wrapped layers."""
        weights, gains = self.router(e_t)
        self._last_weights = weights.detach()
        self._last_gains = gains.detach()

        is_batched = weights.ndim == 3
        for layer_idx in self.hooked_layer_indices:
            pos = self.layer_to_pos[layer_idx]
            w_l = weights[:, pos, :] if is_batched else weights[pos, :]
            g_l = gains[:, pos] if is_batched else gains[pos]
            for mod in self.modules_by_layer[layer_idx]:
                mod.set_routing(w_l, g_l)
        return weights, gains

    def clear_state(self) -> None:
        """Temporarily bypass LoRA adapters (e.g., during clean base-model appraisal)."""
        for mods in self.modules_by_layer.values():
            for mod in mods:
                mod.set_routing(None, None)

    def orthogonality_loss(self) -> torch.Tensor:
        losses = [
            mod.orthogonality_loss()
            for mods in self.modules_by_layer.values()
            for mod in mods
        ]
        if not losses:
            return torch.tensor(0.0)
        return torch.stack(losses).mean()

    def trainable_parameters(self) -> List[nn.Parameter]:
        params = list(self.router.parameters())
        for mods in self.modules_by_layer.values():
            for mod in mods:
                params.extend([mod.lora_A, mod.lora_B])
        return params

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        """Lightweight state dict containing ONLY router + LoRA A/B weights."""
        sd: Dict[str, torch.Tensor] = {
            f"router.{k}": v.detach().cpu() for k, v in self.router.state_dict().items()
        }
        for layer_idx, mods in self.modules_by_layer.items():
            for j, mod in enumerate(mods):
                sd[f"layer_{layer_idx}.mod_{j}.lora_A"] = mod.lora_A.detach().cpu()
                sd[f"layer_{layer_idx}.mod_{j}.lora_B"] = mod.lora_B.detach().cpu()
        return sd

    def load_adapter_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        router_sd = {
            k.removeprefix("router."): v for k, v in sd.items() if k.startswith("router.")
        }
        self.router.load_state_dict(router_sd)
        for layer_idx, mods in self.modules_by_layer.items():
            for j, mod in enumerate(mods):
                a_key = f"layer_{layer_idx}.mod_{j}.lora_A"
                b_key = f"layer_{layer_idx}.mod_{j}.lora_B"
                if a_key in sd and b_key in sd:
                    with torch.no_grad():
                        mod.lora_A.copy_(sd[a_key].to(mod.lora_A.device, mod.lora_A.dtype))
                        mod.lora_B.copy_(sd[b_key].to(mod.lora_B.device, mod.lora_B.dtype))

    def telemetry(self) -> Dict[str, object]:
        if self._last_weights is None:
            return {"active": False}
        w = self._last_weights.float().cpu()
        if w.ndim == 3:
            w = w[0]
        mean_basis_weights = [round(float(v), 3) for v in w.mean(dim=0)]
        mean_gain = round(float(self._last_gains.float().mean().item()), 3)
        return {
            "active": True,
            "mean_basis_weights": mean_basis_weights,
            "mean_layer_gain": mean_gain,
            "num_hooked_layers": len(self.hooked_layer_indices),
        }


def get_text_config(model: nn.Module) -> Any:
    """Return the text decoder config across CausalLM and multimodal ConditionalGeneration models."""
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "text_config") and getattr(cfg, "text_config") is not None:
        return cfg.text_config
    return cfg


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the decoder layer list for Qwen3 / Qwen3.5 / Qwen2 / Llama style models."""
    if hasattr(model, "model"):
        if hasattr(model.model, "layers"):
            return model.model.layers
        if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
            return model.model.language_model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError(
        "Could not find transformer layers on model (expected model.model.layers or model.model.language_model.layers)."
    )


def _replace_submodule(root: nn.Module, target_name: str, replacement: nn.Module) -> bool:
    """Replace a direct or nested submodule named `target_name` inside `root`."""
    for name, module in list(root.named_children()):
        if name == target_name:
            setattr(root, name, replacement)
            return True
        if _replace_submodule(module, target_name, replacement):
            return True
    return False


def _find_submodule(root: nn.Module, target_name: str) -> Optional[nn.Module]:
    for name, module in root.named_children():
        if name == target_name:
            return module
        found = _find_submodule(module, target_name)
        if found is not None:
            return found
    return None


def inject_dynamic_lora(
    model: nn.Module,
    config: DynamicLoRAConfig,
    state_dim: int = 12,
) -> DynamicLoRAController:
    """Freeze base model and inject AffectiveBasisLoRALinear into upper transformer layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    layers = get_transformer_layers(model)
    num_layers = len(layers)
    start_idx = max(0, min(num_layers - 1, int(num_layers * config.start_layer_fraction)))

    hooked_indices: List[int] = []
    modules_by_layer: Dict[int, List[AffectiveBasisLoRALinear]] = {}

    for layer_idx in range(start_idx, num_layers):
        layer = layers[layer_idx]
        wrapped_in_layer: List[AffectiveBasisLoRALinear] = []
        for target in config.target_modules:
            sub = _find_submodule(layer, target)
            if sub is None or not hasattr(sub, "in_features") or not hasattr(sub, "out_features"):
                continue
            wrapped = AffectiveBasisLoRALinear(
                base_layer=sub,
                num_bases=config.num_bases,
                rank=config.rank,
                alpha=config.alpha,
                dropout=config.dropout,
                layer_idx=layer_idx,
            )
            _replace_submodule(layer, target, wrapped)
            wrapped_in_layer.append(wrapped)

        if wrapped_in_layer:
            hooked_indices.append(layer_idx)
            modules_by_layer[layer_idx] = wrapped_in_layer

    controller = DynamicLoRAController(
        hooked_layer_indices=hooked_indices,
        modules_by_layer=modules_by_layer,
        state_dim=state_dim,
        config=config,
    )
    # Place router on the same device as the first hooked adapter
    first_mod = modules_by_layer[hooked_indices[0]][0]
    controller.router.to(device=first_mod.lora_A.device, dtype=torch.float32)
    return controller
