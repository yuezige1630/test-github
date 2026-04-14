"""
===================================================================
  频域参数辨识 — identify_freq.py
===================================================================
  功能：用 FFT 传递函数直接从 Chirp 激励数据估计电机参数。

  方法（参照 PACE 论文思路）：
    1. 低通滤波 → 去除量化噪声
    2. FFT → 传递函数 H(f) = V(f) / I(f)
    3. 直流增益 → d = Kt / |H(0)|
    4. 相位分析 → 估算 Ia（截止频率附近）

  估计范围：
    Kt  : 0.118 Nm/A（已知，固定为标称值）
    d   : 粘性阻尼（主要估计对象）
    Ia  : 惯量（粗略估计）
    tau_f: 库仑摩擦（主要在稳态低速时起作用）
    N_delay: 力矩延迟（从时间戳已确定 ≈ 0 步）

  适用于：
    - 无负载场景（电机运动极小，时域优化困难）
    - Chirp 激励（频率覆盖宽）
    - 速度信号含量化噪声

  输出：
    - 物理参数 dict
    - 归一化 x ∈ [0,1]（用于 CMA-ES 初始化）
===================================================================
"""

import numpy as np
from scipy.signal import butter, filtfilt, windows
from typing import Optional


def estimate_motor_params_from_chirp(
    current_A: np.ndarray,
    V_real: np.ndarray,
    P_real: Optional[np.ndarray] = None,
    Kt_fixed: float = 0.118,
    dt: float = 0.002,
    butter_order: int = 2,
    butter_cutoff: float = 0.45,
    freq_low_max: float = 20.0,
) -> dict:
    """
    从 Chirp 激励数据估计电机参数。

    Parameters
    ----------
    current_A : (N,)  电流指令（A）
    V_real    : (N,)  实测速度（rad/s）
    P_real    : (N,)  可选，实测位置（rad）
    Kt_fixed  : float  力矩常数（Nm/A），通常已知
    dt        : float  采样间隔（s）
    butter_order  : int   低通滤波阶数
    butter_cutoff : float 低通截止频率（归一化，0~0.5）
    freq_low_max  : float 低频段上限（Hz），用于估计 DC 增益

    Returns
    -------
    dict: Kt, d, Ia, tau_f, n_delay, enc_bias, confidence
    """
    N = len(current_A)
    f_s = 1.0 / dt

    # ── 1. 低通滤波（去除量化噪声，高频 SNR 极低）──────────────
    b, a = butter(butter_order, butter_cutoff, btype="low")
    I_filt = filtfilt(b, a, current_A)
    V_filt = filtfilt(b, a, V_real)

    # ── 2. 去均值、加窗、FFT ──────────────────────────────────
    I_c = I_filt - I_filt.mean()
    V_c = V_filt - V_filt.mean()
    win = windows.hann(N)
    I_fft = np.fft.rfft(I_c * win)
    V_fft = np.fft.rfft(V_c * win)
    freqs = np.fft.rfftfreq(N, dt)
    n_freq = len(freqs)

    # ── 3. 传递函数 H(f) = V / I ─────────────────────────────
    H = np.zeros(n_freq, dtype=complex)
    mask = np.abs(I_fft) > 1e-12
    H[mask] = V_fft[mask] / I_fft[mask]
    mag = np.abs(H)
    phase = np.angle(H, deg=True)

    # ── 4. 直流增益估计（低频段中值，避免量化噪声尖峰）─────────
    low_mask = (freqs > 0.5) & (freqs < freq_low_max)
    if low_mask.sum() < 5:
        low_mask = freqs > 0.5

    H_low = np.median(mag[low_mask])
    # 排除量化噪声尖峰（>10x 中值的视为噪声）
    clean_mask = low_mask & (mag < H_low * 10)
    if clean_mask.sum() >= 5:
        H_low = np.median(mag[clean_mask])

    # 直流增益 → 粘性阻尼 d
    d_est = Kt_fixed / H_low if H_low > 1e-6 else 0.5

    # ── 5. 相位分析 → 惯量 Ia 估计 ───────────────────────────
    # 一阶系统相位: φ(f) = -arctan(2πf·Ia/d)
    # 截止频率: f_c = d / (2π·Ia) → Ia = d / (2π·f_c)
    # 找相位 = -45° 附近的频率点
    phase_deg = phase.copy()
    target_phase = -45.0
    valid_phase_mask = clean_mask & (phase_deg < 0)
    if valid_phase_mask.sum() > 0:
        phases = phase_deg[valid_phase_mask]
        f_vals = freqs[valid_phase_mask]
        # 找最接近 -45° 的点
        idx_nearest = np.argmin(np.abs(phases - target_phase))
        f_c_45 = f_vals[idx_nearest]
        Ia_est = d_est / (2 * np.pi * f_c_45) if f_c_45 > 0.01 else 5.964e-5
    else:
        Ia_est = 5.964e-5

    # ── 6. 库仑摩擦估计 ────────────────────────────────────────
    # 低速时（|V| < 阈值），摩擦力主导
    # tau_f ≈ Kt·I_ss - d·V_ss，当 V→0 时
    if P_real is not None:
        # 积分速度得到位置（稳态部分）
        P_int = np.zeros_like(V_real)
        P_int[1:] = np.cumsum((V_real[:-1] + V_real[1:]) * 0.5 * dt)
        # 找速度最接近 0 的段
        low_v_mask = np.abs(V_real) < 0.05
        if low_v_mask.sum() > 10:
            I_at_low_v = current_A[low_v_mask]
            V_at_low_v = V_real[low_v_mask]
            # 线性拟合: V = (Kt/d)·I - (τ_f/d)·sign(V)
            # 近似: τ_f ≈ d·mean(|V|) 当 |I| 很小时
            # 用 sign(ω) 不一致比例估计
            sign_v = np.sign(V_at_low_v)
            sign_i = np.sign(I_at_low_v)
            disagree = np.mean(sign_v != sign_i)
            tau_f_est = disagree * Kt_fixed * np.mean(np.abs(I_at_low_v)) * 0.1
        else:
            tau_f_est = 0.001
    else:
        tau_f_est = 0.001

    # ── 7. 置信度评估 ────────────────────────────────────────
    # 低频 SNR
    sig_power = np.mean(mag[clean_mask] ** 2) if clean_mask.sum() > 0 else 0
    # 高频噪声底
    noise_mask = (freqs > 100) & (freqs < 200)
    noise_power = np.mean(mag[noise_mask] ** 2) if noise_mask.sum() > 0 else 1
    snr_db = 10 * np.log10(sig_power / (noise_power + 1e-12))
    confidence = min(1.0, max(0.0, snr_db / 30.0))  # 归一化到 [0,1]

    return dict(
        Kt=Kt_fixed,
        d=d_est,
        Ia=Ia_est,
        tau_f=tau_f_est,
        n_delay=0,
        enc_bias=0.0,
        confidence=confidence,
        # 调试信息
        H_low=H_low,
        mag=mag,
        phase=phase,
        freqs=freqs,
        clean_mask=clean_mask,
    )


def phys_to_x(
    p: dict,
    KT_MIN=0.11, KT_MAX=0.13,
    IA_NOM_LO=0.3, IA_NOM_HI=5.0,
    D_MIN=0.1, D_MAX=2.0,
    TAU_F_MIN=0.001, TAU_F_MAX=0.2,
    N_DELAY_MIN=0, N_DELAY_MAX=5,
    ENC_BIAS_MIN=-0.01, ENC_BIAS_MAX=0.01,
) -> np.ndarray:
    """
    物理参数 → 归一化 x ∈ [0,1]（用于 CMA-ES 初始化）。

    与 simulate.py 和 identify.py 的 _nominal_x 保持一致。
    """
    x = np.zeros(6, dtype=np.float64)

    x[0] = np.clip((p["Kt"]       - KT_MIN)  / (KT_MAX  - KT_MIN),  0, 1)
    x[1] = np.clip(
        (np.log(p["Ia"]) - np.log(5.964e-5 * IA_NOM_LO)) /
        (np.log(5.964e-5 * IA_NOM_HI) - np.log(5.964e-5 * IA_NOM_LO)),
        0, 1
    )
    x[2] = np.clip((p["d"]        - D_MIN)   / (D_MAX   - D_MIN),   0, 1)
    x[3] = np.clip((p["tau_f"]    - TAU_F_MIN) / (TAU_F_MAX - TAU_F_MIN), 0, 1)
    x[4] = np.clip((float(p["n_delay"]) - N_DELAY_MIN) / (N_DELAY_MAX - N_DELAY_MIN), 0, 1)
    x[5] = np.clip((p["enc_bias"] - ENC_BIAS_MIN) / (ENC_BIAS_MAX - ENC_BIAS_MIN), 0, 1)

    return x


# ═══════════════════════════════════════════════════════════════
#                     快速测试
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import os, sys
    BASE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, BASE)

    # 加载预处理数据
    npz = np.load(os.path.join(BASE, "data_preprocessed.npz"))
    current_A = npz["current_A"]
    V_real = npz["V_real"]
    P_real = npz["P_real"]

    print("=" * 60)
    print("  频域参数辨识")
    print("=" * 60)

    result = estimate_motor_params_from_chirp(
        current_A, V_real, P_real,
        Kt_fixed=0.118, dt=0.002
    )

    print(f"\n  估计结果:")
    print(f"    Kt       = {result['Kt']:.6f}  Nm/A  (固定)")
    print(f"    d        = {result['d']:.6f}  Nm·s/rad")
    print(f"    Ia       = {result['Ia']:.6e}  kg·m²")
    print(f"    τ_f      = {result['tau_f']:.6f}  Nm")
    print(f"    N_delay  = {result['n_delay']}  步")
    print(f"    enc_bias = {result['enc_bias']:.6f}  rad")
    print(f"    置信度   = {result['confidence']:.2f}")
    print(f"    |H|_low  = {result['H_low']:.5f}  rad/s/A")
    print()
    print(f"  对比标称值:")
    print(f"    d_nom    = 0.500000  Nm·s/rad")
    print(f"    Ia_nom   = 5.964e-5  kg·m²")
    print()

    x = phys_to_x(result)
    print(f"  CMA-ES 初始 x = {x}")
    print(f"  (归一化到 [0,1])")
