"""
===================================================================
  数据预处理 — preprocess.py
===================================================================
  CSV 格式（6列 comma 分隔）：
    [0] Time-us      — 指令时间戳（us，仅参考）
    [1] sendValue    — 电流指令（mA，Chirp 激励）
    [2] Time-us      — 实测时间戳（us）
    [3] I_mA         — 实测电流（mA）
    [4] V_degree/s   — 实测速度（deg/s）
    [5] P_degree     — 实测位置（deg）

  延迟估计策略：
    1. 从两列时间戳差值（实测 - 指令）直接计算（主方法）
       行内延迟 ≈ 0.8 ms ≈ 0 步（500 Hz 采样）
    2. 互相关作为备用（宽搜索窗口 30 步，防止陷入局部最优）

  数据统计（标称）：
    - 采样率: 500 Hz  (dt = 0.002 s)
    - 数据点: 1001 行
    - Kt_nominal = 0.118 Nm/A
    - Ia_nominal = 5.964e-5 kg·m²
===================================================================
"""

import os
import numpy as np

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR  = os.path.dirname(BASE_DIR)
DATA_PATH   = os.path.join(PARENT_DIR, "J180205_no_load1.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "data_preprocessed.npz")

DT          = 1 / 500.0    # 采样间隔 2 ms
ALIGN_RANGE = 30           # 互相关对齐搜索 ±30 步（宽搜索，防止局部最优）


# ═══════════════════════════════════════════════════════════════
#                       CSV 解析
# ═══════════════════════════════════════════════════════════════

def parse_csv(path: str) -> dict:
    """
    解析 CSV，返回指令和实测时间戳及信号。

    返回
    ----
    dict:
        't_cmd_us'  : (N,)  指令时间戳（us）
        't_mes_us'  : (N,)  实测时间戳（us）
        'sendVals'  : (N,)  电流指令（mA）
        'I_mA'      : (N,)  实测电流（mA）
        'V_dps'     : (N,)  实测速度（deg/s）
        'P_deg'     : (N,)  实测位置（deg）
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    rows = []
    for raw in lines[1:]:  # 跳过 header
        parts = raw.strip().split(",")
        if len(parts) < 6:
            continue
        try:
            t_c = float(parts[0])   # 指令时间戳 (us)
            sv  = float(parts[1])   # sendValue (mA)
            t_m = float(parts[2])   # 实测时间戳 (us)
            im  = float(parts[3])   # I_mA (mA)
            v   = float(parts[4])   # V_degree/s
            p   = float(parts[5])   # P_degree
        except ValueError:
            continue
        rows.append((t_c, sv, t_m, im, v, p))

    if not rows:
        raise ValueError("CSV 中未找到有效数据行")

    a = np.array(rows, dtype=np.float64)
    print(f"  有效行: {len(a)}")
    return dict(
        t_cmd_us=a[:, 0],
        sendVals=a[:, 1],
        t_mes_us=a[:, 2],
        I_mA=a[:, 3],
        V_dps=a[:, 4],
        P_deg=a[:, 5],
    )


# ═══════════════════════════════════════════════════════════════
#                       信号处理
# ═══════════════════════════════════════════════════════════════

def cross_corr_align(ref, tgt, search=10):
    """互相关对齐：找最优整数偏移。"""
    rn = (ref - ref.mean()) / (ref.std() + 1e-12)
    tn = (tgt - tgt.mean()) / (tgt.std() + 1e-12)
    N = len(ref)
    best_corr, best_off = -np.inf, 0
    for s in range(-search, search + 1):
        if s >= 0:
            r = rn[s:] @ tn[:N - s] / (N - abs(s))
        else:
            r = rn[:N - abs(s)] @ tn[-s:] / (N - abs(s))
        if r > best_corr:
            best_corr, best_off = r, s
    return best_off, best_corr


def detect_start(sig, ratio=0.05):
    """Chirp 信号起始索引。"""
    amp = np.abs(sig).max()
    for i, v in enumerate(sig):
        if np.abs(v) > amp * ratio:
            return i
    return 0


def estimate_delay_from_timestamps(t_cmd_us, t_mes_us, dt_s):
    """
    从两列时间戳差值直接估计延迟。

    每行延迟 = t_mes_us - t_cmd_us，均值即为系统固有延迟。
    转换到步数 = 延迟 / dt_s（dt_s 为采样周期，单位秒）
    """
    row_delay_us = t_mes_us - t_cmd_us
    delay_mean_us = row_delay_us.mean()
    delay_mean_s = delay_mean_us / 1e6
    delay_steps = delay_mean_s / dt_s
    return delay_steps, row_delay_us


def smooth(x, w=5):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def integrate_velocity(V, dt):
    """梯形积分：deg/s → deg。"""
    P = np.zeros_like(V)
    P[1:] = np.cumsum((V[:-1] + V[1:]) * 0.5 * dt)
    return P


# ═══════════════════════════════════════════════════════════════
#                       主流程
# ═══════════════════════════════════════════════════════════════

def preprocess(save_path=OUTPUT_PATH, plot=True):
    print("=" * 60)
    print("  数据预处理")
    print("=" * 60)

    # 1. 解析（含时间戳）
    print(f"\n[1] 解析: {DATA_PATH}")
    d = parse_csv(DATA_PATH)
    t_cmd_us = d["t_cmd_us"]
    t_mes_us = d["t_mes_us"]
    sv   = d["sendVals"]
    I_mA = d["I_mA"]
    V_d  = d["V_dps"]
    P_d  = d["P_deg"]
    N    = len(sv)
    print(f"    sendValue: [{sv.min():.1f}, {sv.max():.1f}] mA")
    print(f"    V_dps:     [{V_d.min():.3f}, {V_d.max():.3f}] deg/s")
    print(f"    P_deg:     [{P_d.min():.3f}, {P_d.max():.3f}] deg")

    # 2. 时间戳分析
    print(f"\n[2] 时间戳分析")
    row_delay_us = t_mes_us - t_cmd_us
    print(f"    行内延迟（实测 - 指令）:")
    print(f"      均值: {row_delay_us.mean():.1f} us = {row_delay_us.mean()/1000:.3f} ms")
    print(f"      标准差: {row_delay_us.std():.1f} us")
    print(f"      范围: [{row_delay_us.min():.1f}, {row_delay_us.max():.1f}] us")

    # 采样率验证
    dt_cmd = np.diff(t_cmd_us) / 1e6
    dt_mes = np.diff(t_mes_us) / 1e6
    print(f"    指令采样率: {1/dt_cmd.mean():.2f} Hz  (dt={dt_cmd.mean()*1000:.3f} ms)")
    print(f"    实测采样率: {1/dt_mes.mean():.2f} Hz  (dt={dt_mes.mean()*1000:.3f} ms)")

    # 3. 单位转换
    I_A  = sv / 1000.0            # mA → A
    V_rs = V_d * np.pi / 180.0   # deg/s → rad/s
    P_rd = P_d * np.pi / 180.0   # deg   → rad

    # 4. 速度积分 → 位置（与实测位置加权融合）
    P_int = integrate_velocity(V_d, DT)          # 积分位置
    P_fused = 0.6 * P_d + 0.4 * P_int          # 实测 60% + 积分 40%

    # 5. 平滑
    I_s = smooth(I_A,  5)
    V_s = smooth(V_rs, 5)
    P_s = smooth(P_rd, 5)

    # 6. 零位归一化
    P_s = P_s - P_s[0]

    # 7. Chirp 起始检测
    cs = detect_start(sv, ratio=0.05)
    print(f"\n[3] Chirp 起始索引: {cs}")

    # 8. 延迟估计（时间戳方法为主，互相关作为交叉验证）
    delay_ts, _ = estimate_delay_from_timestamps(t_cmd_us, t_mes_us, DT)
    print(f"\n[4] 延迟估计")
    print(f"    方法1 — 时间戳（主）:")
    print(f"      步数: {delay_ts:.2f} 步  ({delay_ts * DT * 1000:.1f} ms)")

    print(f"    方法2 — 互相关（交叉验证）:")
    delay_cc, corr = cross_corr_align(V_s[cs:], I_s[cs:], search=ALIGN_RANGE)
    print(f"      步数: {delay_cc} 步  ({delay_cc * DT * 1000:.1f} ms)  corr={corr:.4f}")

    # 以时间戳方法为主（物理意义明确）
    delay = round(delay_ts)
    print(f"\n    ★ 采用延迟: {delay} 步 ({delay * DT * 1000:.1f} ms)")

    # 对齐电流序列
    if delay > 0:
        I_aligned = np.concatenate([I_A[delay:], np.zeros(delay)])
    elif delay < 0:
        I_aligned = np.concatenate([np.zeros(-delay), I_A[:delay]])
    else:
        I_aligned = I_A.copy()

    # 9. 保存
    np.savez_compressed(save_path,
        dt=DT,
        current_A=I_aligned.astype(np.float32),
        V_real=V_s.astype(np.float32),
        P_real=P_s.astype(np.float32),
        current_mA=sv.astype(np.float32),
        I_measured_mA=I_mA.astype(np.float32),
        V_dps_raw=V_d.astype(np.float32),
        P_deg_raw=P_d.astype(np.float32),
        delay_best=delay,
        chirp_start=cs,
        N=N,
        # 新增：用于编码器偏置分析
        P_raw=P_rd.astype(np.float32),
    )
    print(f"\n[5] 保存: {save_path}")
    print(f"    电流:  [{I_aligned.min():.4f}, {I_aligned.max():.4f}] A")
    print(f"    速度:  [{V_s.min():.4f}, {V_s.max():.4f}] rad/s")
    print(f"    位置:  [{P_s.min():.4f}, {P_s.max():.4f}] rad")

    # 10. 可视化
    if plot:
        _plot(I_aligned, V_s, P_s, I_A, V_d, P_d, DT, cs)

    return dict(dt=DT, current_A=I_aligned, V_real=V_s, P_real=P_s,
                N=N, delay_best=delay, chirp_start=cs)


# ═══════════════════════════════════════════════════════════════
#                       可视化
# ═══════════════════════════════════════════════════════════════

def _plot(I_A, V_rs, P_rd, I_raw, V_d, P_d, dt, chirp_start):
    """
    Draw preprocessed data overview.

    Layout (4 rows x 1 col):
      Row 1 — Current Command:  sendValue（指令电流 Chirp 激励，单位 mA）
        经过对齐处理，chirp_start 标记激励起始位置
      Row 2 — Measured Velocity:  CSV 中实测速度，单位转换 deg/s→rad/s，平滑窗口 5
      Row 3 — Measured Position:  CSV 中实测位置，单位转换 deg→rad，零位归一化（减去第一帧值）
      Row 4 — Raw Measured Data:  原始实测值（deg/s 和 deg），橙色=速度，紫色=位置（双 Y 轴）
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t   = np.arange(len(I_A)) * dt
        t_r = np.arange(len(I_raw)) * dt

        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        fig.suptitle("Chirp Motor Identification — Preprocessed Data", fontsize=14)

        # ── Row 1: 指令电流（Chirp 激励）──────────────────────────
        # sendValue，单位 mA，chirp_start 标记激励开始时刻
        axes[0].plot(t, I_A * 1000, "b-", lw=1.2)
        axes[0].set_ylabel("Current (mA)")
        axes[0].set_title("Current Command (mA, aligned, chirp start=line {})".format(chirp_start))
        axes[0].grid(True, alpha=0.3)

        # ── Row 2: 实测速度 ──────────────────────────────────────
        # CSV V_degree/s，单位转换 deg/s→rad/s，平滑窗口 5
        axes[1].plot(t, V_rs, "r-", lw=1.2)
        axes[1].set_ylabel("Velocity (rad/s)")
        axes[1].set_title("Measured Velocity (smoothed, deg/s -> rad/s)")
        axes[1].grid(True, alpha=0.3)

        # ── Row 3: 实测位置 ──────────────────────────────────────
        # CSV P_degree，单位转换 deg→rad，零位归一化（减去第一帧值）
        axes[2].plot(t, P_rd, "g-", lw=1.2)
        axes[2].set_ylabel("Position (rad)")
        axes[2].set_title("Measured Position (zeroed, smoothed, deg -> rad)")
        axes[2].grid(True, alpha=0.3)

        # ── Row 4: 原始实测数据（deg/s 和 deg）───────────────────
        # 橙色：CSV V_degree/s（原始值，未转换）
        # 紫色：CSV P_degree（原始值，未转换）
        ax3 = axes[3]
        ax3.plot(t_r, V_d, "orange", lw=0.8, alpha=0.7, label="V (deg/s, raw)")
        ax3r = ax3.twinx()
        ax3r.plot(t_r, P_d, "purple", lw=0.8, alpha=0.7, label="P (deg, raw)")
        ax3.set_ylabel("V (deg/s)", color="orange")
        ax3r.set_ylabel("P (deg)", color="purple")
        ax3.set_xlabel("Time (s)")
        ax3.legend(loc="upper left"); ax3r.legend(loc="upper right")
        ax3.set_title("Raw Measured Data (Velocity in deg/s, Position in deg)")
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        out = os.path.join(BASE_DIR, "preprocess_result.png")
        plt.savefig(out, dpi=150)
        print(f"\n[Figure] Saved: {out}")
    except Exception as e:
        print(f"\n[Figure] Plot failed: {e}")


if __name__ == "__main__":
    data = preprocess(OUTPUT_PATH, plot=True)
    print("\nDone!")
    print(f"  Points: {data['N']}, dt: {data['dt']} s")
    print(f"  Delay:  {data['delay_best']} steps ({data['delay_best'] * data['dt'] * 1000:.1f} ms)")
