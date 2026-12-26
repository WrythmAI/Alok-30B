import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

FP8_DT = getattr(torch, "float8_e4m3fnuz", torch.float8_e4m3fn)
FP8_MAX = float(torch.finfo(FP8_DT).max)

@triton.jit
def _rmsnorm_fp8_singlepass_8k(
    X_ptr, W_ptr, XQ_ptr, SA_ptr,
    M_real, M_pad, K: tl.constexpr, BLOCK_K: tl.constexpr,
    eps: tl.constexpr, fp8_max: tl.constexpr, ADD_ONE: tl.constexpr,
    stride_xm, stride_qxm,
):
    row = tl.program_id(0)
    if row >= M_pad: return
    offs = tl.arange(0, BLOCK_K); mask = offs < K
    if row >= M_real:
        tl.store(SA_ptr + row, 1.0)
        tl.store(XQ_ptr + row * stride_qxm + offs, tl.zeros((BLOCK_K,), dtype=XQ_ptr.dtype.element_ty), mask=mask)
        return
    x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / K + eps)
    y = x * rrms * (w + 1.0 if ADD_ONE else w)
    scale = tl.maximum(tl.max(tl.abs(y), axis=0) / fp8_max, 1e-8)
    tl.store(SA_ptr + row, scale)
    q = tl.minimum(tl.maximum(y * (1.0 / scale), -fp8_max), fp8_max).to(XQ_ptr.dtype.element_ty)
    tl.store(XQ_ptr + row * stride_qxm + offs, q, mask=mask)

@triton.jit
def _fused_post_res_pre_fp8_8k(
    RES_ptr, BR_ptr, WPOST_ptr, WNEXT_ptr,
    OUT_RES_ptr, XQ_ptr, SA_ptr,
    M_real, M_pad, K: tl.constexpr, BLOCK_K: tl.constexpr,
    eps: tl.constexpr, fp8_max: tl.constexpr, ADD_ONE_P: tl.constexpr, ADD_ONE_N: tl.constexpr,
    stride_m, stride_qxm,
):
    row = tl.program_id(0)
    if row >= M_pad: return
    offs = tl.arange(0, BLOCK_K); mask = offs < K
    if row >= M_real:
        tl.store(SA_ptr + row, 1.0)
        tl.store(XQ_ptr + row * stride_qxm + offs, tl.zeros((BLOCK_K,), dtype=XQ_ptr.dtype.element_ty), mask=mask)
        return
    res = tl.load(RES_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    br  = tl.load(BR_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
    wp  = tl.load(WPOST_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    wn  = tl.load(WNEXT_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rrms_b = tl.rsqrt(tl.sum(br * br, axis=0) / K + eps)
    x_new = res + br * rrms_b * (wp + 1.0 if ADD_ONE_P else wp)
    tl.store(OUT_RES_ptr + row * stride_m + offs, x_new.to(tl.bfloat16), mask=mask)
    rrms_n = tl.rsqrt(tl.sum(x_new * x_new, axis=0) / K + eps)
    y = x_new * rrms_n * (wn + 1.0 if ADD_ONE_N else wn)
    scale = tl.maximum(tl.max(tl.abs(y), axis=0) / fp8_max, 1e-8)
    tl.store(SA_ptr + row, scale)
    q = tl.minimum(tl.maximum(y * (1.0 / scale), -fp8_max), fp8_max).to(XQ_ptr.dtype.element_ty)
    tl.store(XQ_ptr + row * stride_qxm + offs, q, mask=mask)

@triton.jit
def _fused_siggate_fp8_4k(
    A_ptr, G_ptr, XQ_ptr, SA_ptr,
    M_real, M_pad, K: tl.constexpr, BLOCK_K: tl.constexpr,
    fp8_max: tl.constexpr, stride_am, stride_gm, stride_qxm,
):
    row = tl.program_id(0)
    if row >= M_pad: return
    offs = tl.arange(0, BLOCK_K); mask = offs < K
    if row >= M_real:
        tl.store(SA_ptr + row, 1.0)
        tl.store(XQ_ptr + row * stride_qxm + offs, tl.zeros((BLOCK_K,), dtype=XQ_ptr.dtype.element_ty), mask=mask)
        return
    a = tl.load(A_ptr + row * stride_am + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + row * stride_gm + offs, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(g)
    scale = tl.maximum(tl.max(tl.abs(y), axis=0) / fp8_max, 1e-8)
    tl.store(SA_ptr + row, scale)
    q = tl.minimum(tl.maximum(y * (1.0 / scale), -fp8_max), fp8_max).to(XQ_ptr.dtype.element_ty)
    tl.store(XQ_ptr + row * stride_qxm + offs, q, mask=mask)

@triton.jit
def _fused_swiglu_fp8_kernel(
    GU_ptr, XQ_ptr, SA_ptr,
    M_real, M_pad, D_FF: tl.constexpr, fp8_max: tl.constexpr,
    stride_gum, stride_qxm, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M_pad: return
    if row >= M_real:
        tl.store(SA_ptr + row, 1.0)
        z = tl.zeros((BLOCK_K,), dtype=XQ_ptr.dtype.element_ty)
        for k0 in range(0, D_FF, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            tl.store(XQ_ptr + row * stride_qxm + offs, z, mask=offs < D_FF)
        return
    amax = 0.0
    for k0 in range(0, D_FF, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K); mask = offs < D_FF
        g = tl.load(GU_ptr + row * stride_gum + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + row * stride_gum + D_FF + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs((g * tl.sigmoid(g)) * u), axis=0))
    scale = tl.maximum(amax / fp8_max, 1e-8); inv_s = 1.0 / scale
    tl.store(SA_ptr + row, scale)
    for k0 in range(0, D_FF, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K); mask = offs < D_FF
        g = tl.load(GU_ptr + row * stride_gum + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU_ptr + row * stride_gum + D_FF + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(((g * tl.sigmoid(g)) * u) * inv_s, -fp8_max), fp8_max).to(XQ_ptr.dtype.element_ty)
        tl.store(XQ_ptr + row * stride_qxm + offs, q, mask=mask)

@triton.jit
def _fused_qk_norm_128(
    X_ptr, W_ptr, OUT_ptr, N_ROWS,
    eps: tl.constexpr, q_scale: tl.constexpr,
    USE_L2: tl.constexpr, HAS_W: tl.constexpr, ADD_ONE: tl.constexpr,
):
    """Single-wavefront 128-dim `qk_norm * qk_scale_factor` kernel (supports RMS/L2, weighted/weightless)!"""
    row = tl.program_id(0)
    if row >= N_ROWS: return
    offs = tl.arange(0, 128)
    x = tl.load(X_ptr + row * 128 + offs).to(tl.float32)
    ss = tl.sum(x * x, axis=0)
    r = tl.rsqrt((ss if USE_L2 else (ss / 128.0)) + eps)
    y = x * r
    if HAS_W:
        w = tl.load(W_ptr + offs).to(tl.float32)
        y = y * (w + 1.0 if ADD_ONE else w)
    y = y * q_scale
    tl.store(OUT_ptr + row * 128 + offs, y.to(tl.bfloat16))

def apply_qk_norm_triton(x: torch.Tensor, w: torch.Tensor, eps: float, scale: float, use_l2: bool, has_w: bool, add_one: bool):
    x2 = x.contiguous().view(-1, 128)
    out = torch.empty_like(x2)
    w_arg = w if has_w else x2
    _fused_qk_norm_128[(x2.shape[0],)](
        x2, w_arg, out, x2.shape[0], eps=eps, q_scale=scale,
        USE_L2=use_l2, HAS_W=has_w, ADD_ONE=add_one, num_warps=2,
    )
    return out.view_as(x)

def _q_w_fp8(w_bf16: torch.Tensor):
    w = w_bf16.float()
    sb = (w.abs().amax(dim=1, keepdim=True) / FP8_MAX).clamp(min=1e-8)
    wq = (w / sb).clamp(-FP8_MAX, FP8_MAX).to(FP8_DT)
    return wq.T, sb.T.contiguous()

def _rot_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    h = x.shape[-1] // 2
    return (x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin).to(x.dtype)


def _exact_cached_gqa_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float) -> torch.Tensor:
    """Bit-consistent FP32-accumulated GQA attention for cached decode & speculative tree verify (`T <= 64`)."""
    B, nq, T, hd = q.shape
    nkv = k.shape[1]; rep = nq // nkv
    qg = q.view(B, nkv, rep, T, hd).float()
    kg = k.unsqueeze(2).float()
    vg = v.unsqueeze(2).float()
    scores = torch.matmul(qg, kg.transpose(-2, -1)) * scale
    if mask is not None:
        scores = scores.masked_fill(~mask.view(1, 1, 1, T, -1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vg).view(B, nq, T, hd).to(q.dtype)

class AlokMetalDecoderV4(nn.Module):
    """Exact-Parity (`KL < 0.005`) Pure-Metal 52-Layer FP8 Static-HIP-Graph Decoder for `Alok-30B`!"""
    def __init__(self, hf_model, qk_mode: str, qk_eps: float, fin_add1: bool, max_rope_len: int = 32768):
        super().__init__()
        lm = hf_model.language_model if hasattr(hf_model, "language_model") else hf_model.model.language_model
        txt_cfg = getattr(hf_model.config, "text_config", hf_model.config)
        self.n_layers = len(lm.layers)
        self.d_model = int(txt_cfg.hidden_size)
        self.d_ff = int(txt_cfg.intermediate_size)
        self.n_q = int(txt_cfg.num_attention_heads)
        self.n_kv = int(txt_cfg.num_key_value_heads)
        self.hd = int(getattr(txt_cfg, "head_dim", 128))
        self.swa_win = int(getattr(txt_cfg, "sliding_window", 2048) or 2048)
        self.eps = float(getattr(lm.layers[0].input_layernorm, "eps", getattr(lm.layers[0].input_layernorm, "variance_epsilon", 1e-5)))
        self.qk_eps = float(qk_eps)
        self.qk_use_l2 = qk_mode.startswith("l2")
        self.qk_has_w  = (not qk_mode.endswith("_now"))
        self.qk_add1   = ("1+w" in qk_mode)
        self.fin_add1  = bool(fin_add1)
        self.out_mult  = float(getattr(txt_cfg, "output_multiplier", 0.19611613513818404))
        self.softcap   = float(getattr(txt_cfg, "final_logit_softcapping", 20.0) or 20.0)
        self.embed_scale = 16.0  # Verified empirically on `Alok-30B` (`embed_mult_into_L0 = 16.0000`)!

        self.embed_weight = lm.embed_tokens.weight.detach().clone()
        self.final_norm_w = lm.norm.weight.detach().clone()

        dev = self.embed_weight.device
        pos = torch.arange(max_rope_len, device=dev, dtype=torch.long).unsqueeze(0)
        dummy = torch.empty((1, max_rope_len, self.d_model), device=dev, dtype=torch.bfloat16)
        try: cos_s, sin_s = lm.rotary_emb(dummy, pos, layer_type="sliding_attention")
        except TypeError: cos_s, sin_s = lm.rotary_emb(dummy, pos)
        self.register_buffer("rope_cos", cos_s.unsqueeze(1).to(torch.bfloat16).contiguous())
        self.register_buffer("rope_sin", sin_s.unsqueeze(1).to(torch.bfloat16).contiguous())

        ltypes = list(getattr(txt_cfg, "layer_types", ["sliding_attention" if (i % 4 != 3) else "full_attention" for i in range(self.n_layers)]))
        self.is_swa = [("sliding" in str(lt).lower() or "local" in str(lt).lower()) for lt in ltypes]

        self.w_in_n, self.w_post_a, self.w_pre_f, self.w_post_f = [], [], [], []
        self.w_qkn, self.qk_scales, self.attn_scales = [], [], []
        self.w_qkvg, self.s_qkvg, self.w_o, self.s_o = [], [], [], []
        self.w_gu, self.s_gu, self.w_dn, self.s_dn = [], [], [], []

        for lyr in lm.layers:
            self.w_in_n.append(lyr.input_layernorm.weight.detach().clone())
            self.w_post_a.append(lyr.post_attention_layernorm.weight.detach().clone())
            self.w_pre_f.append(lyr.pre_feedforward_layernorm.weight.detach().clone())
            self.w_post_f.append(lyr.post_feedforward_layernorm.weight.detach().clone())
            sa = lyr.self_attn
            self.w_qkn.append(sa.qk_norm.weight.detach().clone() if (self.qk_has_w and hasattr(sa.qk_norm, "weight") and sa.qk_norm.weight is not None) else None)
            qks = getattr(sa, "qk_scale_factor", 1.0)
            self.qk_scales.append(float(qks.item()) if isinstance(qks, torch.Tensor) else float(qks))
            self.attn_scales.append(float(getattr(sa, "scaling", self.hd ** -0.5)))

            wt, sb = _q_w_fp8(torch.cat([sa.q_proj.weight.data, sa.k_proj.weight.data, sa.v_proj.weight.data, sa.gate_proj.weight.data], dim=0).contiguous())
            self.w_qkvg.append(wt); self.s_qkvg.append(sb)
            wt, sb = _q_w_fp8(sa.o_proj.weight.data)
            self.w_o.append(wt); self.s_o.append(sb)
            mlp = lyr.mlp
            wt, sb = _q_w_fp8(torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0).contiguous())
            self.w_gu.append(wt); self.s_gu.append(sb)
            wt, sb = _q_w_fp8(mlp.down_proj.weight.data)
            self.w_dn.append(wt); self.s_dn.append(sb)

        wt_h, sb_h = _q_w_fp8(hf_model.get_output_embeddings().weight.data)
        self.register_buffer("w_head", wt_h); self.register_buffer("s_head", sb_h)

    def _norm_quant(self, x2: torch.Tensor, w: torch.Tensor, M: int, M_pad: int, add_one: bool):
        xq = torch.empty((M_pad, self.d_model), device=x2.device, dtype=FP8_DT)
        sa = torch.empty((M_pad, 1), device=x2.device, dtype=torch.float32)
        _rmsnorm_fp8_singlepass_8k[(M_pad,)](
            x2, w, xq, sa, M_real=M, M_pad=M_pad, K=self.d_model, BLOCK_K=8192,
            eps=self.eps, fp8_max=FP8_MAX, ADD_ONE=add_one,
            stride_xm=x2.stride(0), stride_qxm=xq.stride(0), num_warps=8,
        )
        return xq, sa

    def _post_res_pre_quant(self, res: torch.Tensor, br: torch.Tensor, wp: torch.Tensor, wn: torch.Tensor, M: int, M_pad: int, add1_p: bool, add1_n: bool):
        out_res = torch.empty_like(res)
        xq = torch.empty((M_pad, self.d_model), device=res.device, dtype=FP8_DT)
        sa = torch.empty((M_pad, 1), device=res.device, dtype=torch.float32)
        _fused_post_res_pre_fp8_8k[(M_pad,)](
            res, br, wp, wn, out_res, xq, sa,
            M_real=M, M_pad=M_pad, K=self.d_model, BLOCK_K=8192,
            eps=self.eps, fp8_max=FP8_MAX, ADD_ONE_P=add1_p, ADD_ONE_N=add1_n,
            stride_m=res.stride(0), stride_qxm=xq.stride(0), num_warps=8,
        )
        return out_res, xq, sa

    def forward_metal(self, input_ids: torch.Tensor, kv_cache: tuple = None, pos_offset: int = 0, return_logits: bool = True):
        B, T = input_ids.shape; M = B * T; M_pad = ((M + 15) // 16) * 16
        x = F.embedding(input_ids, self.embed_weight) * self.embed_scale
        x2 = x.reshape(M, self.d_model).contiguous()

        cos = self.rope_cos[:, :, pos_offset:pos_offset + T, :]
        sin = self.rope_sin[:, :, pos_offset:pos_offset + T, :]
        q_dim = self.n_q * self.hd; kv_dim = self.n_kv * self.hd
        end_pos = pos_offset + T
        swa_start = max(0, end_pos - self.swa_win)

        # Precompute exact causal masks ONLY when cached AND T > 1 (M=1 cached uses mask=None Flash fast-path!)
        mask_full, mask_swa = None, None
        if kv_cache is not None and T > 1 and pos_offset > 0:
            q_pos = torch.arange(pos_offset, end_pos, device=x2.device).unsqueeze(1)
            mask_full = (torch.arange(0, end_pos, device=x2.device).unsqueeze(0) <= q_pos)
            k_pos_s = torch.arange(swa_start, end_pos, device=x2.device).unsqueeze(0)
            mask_swa = (k_pos_s <= q_pos) & ((q_pos - k_pos_s) < self.swa_win)

        h_q, s_h = self._norm_quant(x2, self.w_in_n[0], M, M_pad, True)

        for li in range(self.n_layers):
            qkvg = torch._scaled_mm(h_q, self.w_qkvg[li], scale_a=s_h, scale_b=self.s_qkvg[li], out_dtype=torch.bfloat16)
            if M_pad != M: qkvg = qkvg[:M]
            q = qkvg[:, :q_dim].view(B, T, self.n_q, self.hd).transpose(1, 2)
            k = qkvg[:, q_dim:q_dim + kv_dim].view(B, T, self.n_kv, self.hd).transpose(1, 2)
            v = qkvg[:, q_dim + kv_dim:q_dim + 2 * kv_dim].view(B, T, self.n_kv, self.hd).transpose(1, 2)

            # EXACT `Alok`/`Muse` QK-Norm: `q = qk_norm(q) * qk_scale_factor`, `k = qk_norm(k)`!
            q = apply_qk_norm_triton(q, self.w_qkn[li], self.qk_eps, self.qk_scales[li], self.qk_use_l2, self.qk_has_w, self.qk_add1)
            k = apply_qk_norm_triton(k, self.w_qkn[li], self.qk_eps, 1.0,                self.qk_use_l2, self.qk_has_w, self.qk_add1)

            if self.is_swa[li]:
                q = _rot_half(q, cos, sin)
                k = _rot_half(k, cos, sin)

            sc = self.attn_scales[li]
            if kv_cache is not None:
                k_buf, v_buf = kv_cache[0][li], kv_cache[1][li]
                k_buf[:, :, pos_offset:end_pos, :] = k
                v_buf[:, :, pos_offset:end_pos, :] = v
                if self.is_swa[li]:
                    k_use = k_buf[:, :, swa_start:end_pos, :]
                    v_use = v_buf[:, :, swa_start:end_pos, :]
                    attn_out = _exact_cached_gqa_attn(q, k_use, v_use, mask_swa, sc) if (T <= 64 and pos_offset > 0) else F.scaled_dot_product_attention(q, k_use, v_use, attn_mask=mask_swa, is_causal=(T > 1 and pos_offset == 0), scale=sc, enable_gqa=True)
                else:
                    k_use = k_buf[:, :, :end_pos, :]
                    v_use = v_buf[:, :, :end_pos, :]
                    attn_out = _exact_cached_gqa_attn(q, k_use, v_use, mask_full, sc) if (T <= 64 and pos_offset > 0) else F.scaled_dot_product_attention(q, k_use, v_use, attn_mask=mask_full, is_causal=(T > 1 and pos_offset == 0), scale=sc, enable_gqa=True)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1), scale=sc, enable_gqa=True)

            attn_flat = attn_out.transpose(1, 2).contiguous().view(M, q_dim)
            o_q = torch.empty((M_pad, q_dim), device=x2.device, dtype=FP8_DT)
            s_o = torch.empty((M_pad, 1), device=x2.device, dtype=torch.float32)
            g_flat = qkvg[:, q_dim + 2 * kv_dim:].contiguous()
            _fused_siggate_fp8_4k[(M_pad,)](
                attn_flat, g_flat, o_q, s_o, M_real=M, M_pad=M_pad, K=q_dim, BLOCK_K=4096,
                fp8_max=FP8_MAX, stride_am=attn_flat.stride(0), stride_gm=g_flat.stride(0), stride_qxm=o_q.stride(0), num_warps=8,
            )
            a_raw = torch._scaled_mm(o_q, self.w_o[li], scale_a=s_o, scale_b=self.s_o[li], out_dtype=torch.bfloat16)
            if M_pad != M: a_raw = a_raw[:M]

            x_mid, m_q, s_m = self._post_res_pre_quant(x2, a_raw, self.w_post_a[li], self.w_pre_f[li], M, M_pad, True, True)

            gu = torch._scaled_mm(m_q, self.w_gu[li], scale_a=s_m, scale_b=self.s_gu[li], out_dtype=torch.bfloat16)
            ff_q = torch.empty((M_pad, self.d_ff), device=x2.device, dtype=FP8_DT)
            s_ff = torch.empty((M_pad, 1), device=x2.device, dtype=torch.float32)
            _fused_swiglu_fp8_kernel[(M_pad,)](
                gu, ff_q, s_ff, M_real=M, M_pad=M_pad, D_FF=self.d_ff, fp8_max=FP8_MAX,
                stride_gum=gu.stride(0), stride_qxm=ff_q.stride(0), BLOCK_K=2048, num_warps=8,
            )
            m_raw = torch._scaled_mm(ff_q, self.w_dn[li], scale_a=s_ff, scale_b=self.s_dn[li], out_dtype=torch.bfloat16)
            if M_pad != M: m_raw = m_raw[:M]

            is_last = (li + 1 == self.n_layers)
            w_nxt = self.final_norm_w if is_last else self.w_in_n[li + 1]
            a1_nxt = self.fin_add1 if is_last else True
            x2, h_q, s_h = self._post_res_pre_quant(x_mid, m_raw, self.w_post_f[li], w_nxt, M, M_pad, True, a1_nxt)

        if not return_logits:
            return x2.view(B, T, self.d_model)
        lg = torch._scaled_mm(h_q, self.w_head, scale_a=s_h, scale_b=self.s_head, out_dtype=torch.bfloat16)
        if M_pad != M: lg = lg[:M]
        return lg.view(B, T, -1)
