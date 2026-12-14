//! Safe-math, fixed-order, contraction-disabled `Numerics::Exact` kernel launchers.
//!
//! Every kernel in this module lives in `kernels/exact_ops.metal`, which
//! `build.rs` compiles with `-fmetal-math-mode=safe -ffp-contract=off` and
//! keeps outside `FAST_MATH_ALLOWLIST`. Callers can dispatch these kernels
//! under `Numerics::Exact` without ever touching a fast-math shader.
//!
//! # Subnormals
//! Apple GPU hardware flushes f32 subnormals to zero regardless of compiler
//! flags. Bit-identity against `ojas-cpu` `Numerics::Exact` therefore holds on
//! all non-subnormal values; see `ojas_core::SubnormalMode::FlushToZero`.

use crate::dispatch::{dispatch_1d, set_f32, set_gpu_buf_offset, set_u32};
use crate::runtime::GpuRuntime;
use crate::tensor::GpuBuffer;

/// Fixed-order RMSNorm forward: one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_fwd_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    w: &GpuBuffer,
    w_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_rms_norm_fwd_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, w, w_off, 1);
        set_gpu_buf_offset(bnd, y, y_off, 2);
        set_u32(bnd, rows, 3);
        set_u32(bnd, dim, 4);
        set_f32(bnd, eps, 5);
    })
}

/// Fixed-order RMSNorm backward (dx + rstd): one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bwd_dx_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    w: &GpuBuffer,
    w_off: usize,
    gy: &GpuBuffer,
    gy_off: usize,
    gx: &GpuBuffer,
    gx_off: usize,
    rstd_out: &GpuBuffer,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_rms_norm_bwd_dx_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, w, w_off, 1);
        set_gpu_buf_offset(bnd, gy, gy_off, 2);
        set_gpu_buf_offset(bnd, gx, gx_off, 3);
        set_gpu_buf_offset(bnd, rstd_out, 0, 4);
        set_u32(bnd, rows, 5);
        set_u32(bnd, dim, 6);
        set_f32(bnd, eps, 7);
    })
}

/// Fixed-order RMSNorm backward (dw): one thread per column.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_bwd_dw_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    rstd: &GpuBuffer,
    gy: &GpuBuffer,
    gy_off: usize,
    gw: &GpuBuffer,
    gw_off: usize,
    rows: u32,
    dim: u32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_rms_norm_bwd_dw_f32")?;
    dispatch_1d(rt, &pipe, dim as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, rstd, 0, 1);
        set_gpu_buf_offset(bnd, gy, gy_off, 2);
        set_gpu_buf_offset(bnd, gw, gw_off, 3);
        set_u32(bnd, rows, 4);
        set_u32(bnd, dim, 5);
    })
}

/// Fixed-order Softmax forward: one thread per row.
pub fn softmax_fwd_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    rows: u32,
    dim: u32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_softmax_fwd_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, y, y_off, 1);
        set_u32(bnd, rows, 2);
        set_u32(bnd, dim, 3);
    })
}

/// Fixed-order Softmax backward (f64 dot): one thread per row.
#[allow(clippy::too_many_arguments)]
pub fn softmax_bwd_f32(
    rt: &GpuRuntime,
    y: &GpuBuffer,
    y_off: usize,
    gy: &GpuBuffer,
    gy_off: usize,
    gx: &GpuBuffer,
    gx_off: usize,
    rows: u32,
    dim: u32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_softmax_bwd_f32")?;
    dispatch_1d(rt, &pipe, rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, y, y_off, 0);
        set_gpu_buf_offset(bnd, gy, gy_off, 1);
        set_gpu_buf_offset(bnd, gx, gx_off, 2);
        set_u32(bnd, rows, 3);
        set_u32(bnd, dim, 4);
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExactSdpaParams {
    pub total_heads: u32,
    pub time: u32,
    pub dim: u32,
    pub scale: f32,
    pub kv_heads: u32,
    pub heads: u32,
    pub window: u32,
}

/// Fixed-order Causal SDPA forward: one thread per `(bh, t)` query row.
#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_fwd_f32(
    rt: &GpuRuntime,
    q: &GpuBuffer,
    q_off: usize,
    k: &GpuBuffer,
    k_off: usize,
    v: &GpuBuffer,
    v_off: usize,
    out: &GpuBuffer,
    out_off: usize,
    lse: &GpuBuffer,
    lse_off: usize,
    params: ExactSdpaParams,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_causal_sdpa_fwd_f32")?;
    let total_rows = (params.total_heads as usize)
        .checked_mul(params.time as usize)
        .ok_or_else(|| "exact_causal_sdpa_fwd_f32: row count overflow".to_string())?;
    let mut bytes = [0u8; 28];
    bytes[0..4].copy_from_slice(&params.total_heads.to_ne_bytes());
    bytes[4..8].copy_from_slice(&params.time.to_ne_bytes());
    bytes[8..12].copy_from_slice(&params.dim.to_ne_bytes());
    bytes[12..16].copy_from_slice(&params.scale.to_ne_bytes());
    bytes[16..20].copy_from_slice(&params.kv_heads.to_ne_bytes());
    bytes[20..24].copy_from_slice(&params.heads.to_ne_bytes());
    bytes[24..28].copy_from_slice(&params.window.to_ne_bytes());
    dispatch_1d(rt, &pipe, total_rows, |bnd| {
        set_gpu_buf_offset(bnd, q, q_off, 0);
        set_gpu_buf_offset(bnd, k, k_off, 1);
        set_gpu_buf_offset(bnd, v, v_off, 2);
        set_gpu_buf_offset(bnd, out, out_off, 3);
        set_gpu_buf_offset(bnd, lse, lse_off, 4);
        bnd.bind_bytes(&bytes, 5);
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExactCeParams {
    pub rows: u32,
    pub vocab: u32,
    pub has_ignore: u32,
    pub ignore_index: u32,
    pub denom: f32,
}

fn ce_param_bytes(p: ExactCeParams) -> [u8; 20] {
    let mut bytes = [0u8; 20];
    bytes[0..4].copy_from_slice(&p.rows.to_ne_bytes());
    bytes[4..8].copy_from_slice(&p.vocab.to_ne_bytes());
    bytes[8..12].copy_from_slice(&p.has_ignore.to_ne_bytes());
    bytes[12..16].copy_from_slice(&p.ignore_index.to_ne_bytes());
    bytes[16..20].copy_from_slice(&p.denom.to_ne_bytes());
    bytes
}

/// Fixed-order Cross-Entropy forward (per-row loss).
#[allow(clippy::too_many_arguments)]
pub fn ce_fwd_rows_f32(
    rt: &GpuRuntime,
    logits: &GpuBuffer,
    logits_off: usize,
    targets: &GpuBuffer,
    targets_off: usize,
    row_loss: &GpuBuffer,
    params: ExactCeParams,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_ce_fwd_rows_f32")?;
    let bytes = ce_param_bytes(params);
    dispatch_1d(rt, &pipe, params.rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, logits, logits_off, 0);
        set_gpu_buf_offset(bnd, targets, targets_off, 1);
        set_gpu_buf_offset(bnd, row_loss, 0, 2);
        bnd.bind_bytes(&bytes, 3);
    })
}

/// Fixed-order Cross-Entropy ascending mean reduction.
pub fn ce_fwd_mean_f32(
    rt: &GpuRuntime,
    row_loss: &GpuBuffer,
    out_mean: &GpuBuffer,
    out_off: usize,
    rows: u32,
    denom: f32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_ce_fwd_mean_f32")?;
    dispatch_1d(rt, &pipe, 1, |bnd| {
        set_gpu_buf_offset(bnd, row_loss, 0, 0);
        set_gpu_buf_offset(bnd, out_mean, out_off, 1);
        set_u32(bnd, rows, 2);
        set_f32(bnd, denom, 3);
    })
}

/// Fixed-order Cross-Entropy backward.
#[allow(clippy::too_many_arguments)]
pub fn ce_bwd_f32(
    rt: &GpuRuntime,
    logits: &GpuBuffer,
    logits_off: usize,
    targets: &GpuBuffer,
    targets_off: usize,
    grad: &GpuBuffer,
    grad_off: usize,
    params: ExactCeParams,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_ce_bwd_f32")?;
    let bytes = ce_param_bytes(params);
    dispatch_1d(rt, &pipe, params.rows as usize, |bnd| {
        set_gpu_buf_offset(bnd, logits, logits_off, 0);
        set_gpu_buf_offset(bnd, targets, targets_off, 1);
        set_gpu_buf_offset(bnd, grad, grad_off, 2);
        bnd.bind_bytes(&bytes, 3);
    })
}

/// Fixed-order unary elementwise exact dispatch (`exact_silu_fwd_f32`,
/// `exact_sigmoid_fwd_f32`, `exact_relu_fwd_f32`).
pub fn unary_f32(
    rt: &GpuRuntime,
    kernel_name: &str,
    x: &GpuBuffer,
    x_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline(kernel_name)?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, y, y_off, 1);
        set_u32(bnd, n, 2);
    })
}

/// Fixed-order binary elementwise exact dispatch (`exact_silu_bwd_f32`,
/// `exact_sigmoid_bwd_f32`, `exact_relu_bwd_f32`, `exact_mul_fwd_f32`,
/// `exact_residual_add_fwd_f32`).
#[allow(clippy::too_many_arguments)]
pub fn binary_f32(
    rt: &GpuRuntime,
    kernel_name: &str,
    a: &GpuBuffer,
    a_off: usize,
    b: &GpuBuffer,
    b_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline(kernel_name)?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, a, a_off, 0);
        set_gpu_buf_offset(bnd, b, b_off, 1);
        set_gpu_buf_offset(bnd, y, y_off, 2);
        set_u32(bnd, n, 3);
    })
}

/// Fixed-order scale forward (`exact_scale_fwd_f32`).
#[allow(clippy::too_many_arguments)]
pub fn scale_fwd_f32(
    rt: &GpuRuntime,
    x: &GpuBuffer,
    x_off: usize,
    y: &GpuBuffer,
    y_off: usize,
    n: u32,
    scale: f32,
) -> Result<(), String> {
    let pipe = rt.get_pipeline("exact_scale_fwd_f32")?;
    dispatch_1d(rt, &pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, x, x_off, 0);
        set_gpu_buf_offset(bnd, y, y_off, 1);
        set_u32(bnd, n, 2);
        set_f32(bnd, scale, 3);
    })
}

/// Fixed-order transactional f64 AdamW check + apply.
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_f32(
    rt: &GpuRuntime,
    param: &GpuBuffer,
    param_off: usize,
    grad: &GpuBuffer,
    grad_off: usize,
    m1: &GpuBuffer,
    m1_off: usize,
    m2: &GpuBuffer,
    m2_off: usize,
    bad_flag: &GpuBuffer,
    n: u32,
    flags: u32,
    f64_scalars: [f64; 8],
) -> Result<(), String> {
    let mut bytes = [0u8; 72];
    bytes[0..4].copy_from_slice(&n.to_ne_bytes());
    bytes[4..8].copy_from_slice(&flags.to_ne_bytes());
    for (idx, val) in f64_scalars.iter().enumerate() {
        let bits = val.to_bits();
        let hi = (bits >> 32) as u32;
        let lo = bits as u32;
        bytes[8 + idx * 8..8 + idx * 8 + 4].copy_from_slice(&hi.to_ne_bytes());
        bytes[8 + idx * 8 + 4..8 + idx * 8 + 8].copy_from_slice(&lo.to_ne_bytes());
    }
    let check_pipe = rt.get_pipeline("exact_adamw_check_f32")?;
    dispatch_1d(rt, &check_pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, param, param_off, 0);
        set_gpu_buf_offset(bnd, grad, grad_off, 1);
        set_gpu_buf_offset(bnd, m1, m1_off, 2);
        set_gpu_buf_offset(bnd, m2, m2_off, 3);
        set_gpu_buf_offset(bnd, bad_flag, 0, 4);
        bnd.bind_bytes(&bytes, 5);
    })?;
    let apply_pipe = rt.get_pipeline("exact_adamw_apply_f32")?;
    dispatch_1d(rt, &apply_pipe, n as usize, |bnd| {
        set_gpu_buf_offset(bnd, param, param_off, 0);
        set_gpu_buf_offset(bnd, grad, grad_off, 1);
        set_gpu_buf_offset(bnd, m1, m1_off, 2);
        set_gpu_buf_offset(bnd, m2, m2_off, 3);
        set_gpu_buf_offset(bnd, bad_flag, 0, 4);
        bnd.bind_bytes(&bytes, 5);
    })
}
