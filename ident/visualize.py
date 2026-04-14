"""
===================================================================
  结果可视化脚本 — visualize.py
===================================================================
  绘图：
    1. 轨迹对比（位置、速度、电流、误差）
    2. CMA-ES 收敛曲线（含 max/min loss）
    3. 迭代分数曲线（含 max/min）
    4. 参数历史演化（3 参数）
    5. 参数柱状对比（辨识值 vs 标称值）
===================================================================
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import torch

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COLOR_REAL   = "#e63946"
COLOR_SIM    = "#457b9d"
COLOR_CHIRP  = "#2a9d8f"
COLOR_BEST   = "#f4a261"
COLOR_MIN    = "#06d6a0"
COLOR_MAX    = "#ef476f"
GRAY_ALPHA   = 0.25


# ═══════════════════════════════════════════════════════════════
#                     主绘图函数
# ═══════════════════════════════════════════════════════════════

def plot_results(
    result_path: str,
    data_path: str,
    output_dir: str = ".",
    nominal_params: dict = None,
    device: str = "cuda",
):
    """绘制完整辨识结果。"""
    from simulate import ParallelMotorSimulator, DT
    from identify import OptimizationResult

    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading result: {result_path}")
    result: OptimizationResult = OptimizationResult.load(result_path)

    print(f"Loading data: {data_path}")
    data = np.load(data_path)
    current_A = data["current_A"]
    P_real    = data["P_real"]
    V_real    = data["V_real"]
    N         = data["N"]

    t = np.arange(N) * DT

    if nominal_params is None:
        nominal_params = dict(
            Kt=0.118, Ia=5.964e-5, d=0.5, tau_f=0.0,
            n_delay=1, enc_bias=0.0,
        )

    print("Running best-parameter simulation...")
    from identify import CMAESOptimizer

    optimizer = CMAESOptimizer(num_envs=1, data_len=N, device=device)
    best_physical = result.best_physical

    def phys_to_x(p):
        from simulate import IA_NOMINAL, IA_NOM_LO, IA_NOM_HI, D_MIN, D_MAX
        from simulate import TAU_F_MIN, TAU_F_MAX
        x = np.zeros(3, dtype=np.float64)
        log_lo = np.log(IA_NOMINAL * IA_NOM_LO)
        log_hi = np.log(IA_NOMINAL * IA_NOM_HI)
        x[0] = np.clip((np.log(p["Ia"]) - log_lo) / (log_hi - log_lo), 0, 1)
        x[1] = np.clip((p["d"]      - D_MIN)  / (D_MAX  - D_MIN),  0, 1)
        x[2] = np.clip((p["tau_f"]  - TAU_F_MIN) / (TAU_F_MAX - TAU_F_MIN), 0, 1)
        return x

    best_x = phys_to_x(best_physical)

    sim = ParallelMotorSimulator(num_envs=1, data_len=N, device=device)
    sim_result = sim.simulate_trajectory(best_x, current_A, P_real, V_real)
    P_best = sim_result["pos"]
    V_best = sim_result["vel"]
    loss_best = sim_result["loss"]

    print(f"  Best loss: {loss_best:.4f}")

    _plot_trajectory_comparison(
        t, current_A, P_real, V_real,
        P_best, V_best, best_physical, loss_best, output_dir,
    )
    _plot_convergence(result.history, output_dir)
    _plot_score_history(result.history, output_dir)
    _plot_param_history(result.history, best_physical, nominal_params, output_dir)
    _plot_param_comparison(best_physical, nominal_params, loss_best, output_dir)

    print(f"\nAll figures saved to: {output_dir}/")


# ═══════════════════════════════════════════════════════════════
#                     子绘图函数
# ═══════════════════════════════════════════════════════════════

def _plot_trajectory_comparison(
    t, current_A, P_real, V_real,
    P_best, V_best, best_params, loss_best, output_dir,
):
    """
    轨迹对比图（3 行 2 列）。

    Row 1, Col 1 — 位置: Sim P (blue) vs Real P (red)
    Row 1, Col 2 — 速度: Sim V (blue) vs Real V (red)
    Row 2, Col 1 — 位置误差: Sim P - Real P
    Row 2, Col 2 — 速度误差: Sim V - Real V
    Row 3 — Chirp 电流指令
    """
    bp = best_params
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f"Motor Identification: Sim vs Real\n"
        f"Best: Kt=0.118(fixed)  Ia={bp['Ia']:.3e}  "
        f"d={bp['d']:.4f}  τf={bp['tau_f']:.4f}  |  Loss={loss_best:.4e}",
        fontsize=12, fontweight="bold"
    )

    gs = gridspec.GridSpec(3, 2, hspace=0.35, wspace=0.25)

    # Row 1, Col 1: Position
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, P_best, color=COLOR_SIM,  lw=1.5, label="Sim P")
    ax1.plot(t, P_real, color=COLOR_REAL, lw=1.8, label="Real P")
    ax1.set_ylabel("Position (rad)")
    ax1.set_title("Position Trajectory")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.25)

    # Row 1, Col 2: Velocity
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, V_best, color=COLOR_SIM,  lw=1.5, label="Sim V")
    ax2.plot(t, V_real, color=COLOR_REAL, lw=1.8, label="Real V")
    ax2.set_ylabel("Velocity (rad/s)")
    ax2.set_title("Velocity Trajectory")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.25)

    # Row 2, Col 1: Position Error
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(t, P_best - P_real, color=COLOR_SIM, lw=1.2, label="Error")
    ax3.axhline(0, color="black", lw=0.8, alpha=0.4)
    ax3.fill_between(t, P_best - P_real, alpha=0.15, color=COLOR_SIM)
    ax3.set_ylabel("Position Error (rad)")
    ax3.set_title(f"Position Error  (MSE: {loss_best:.4e})")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.25)

    # Row 2, Col 2: Velocity Error
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(t, V_best - V_real, color=COLOR_SIM, lw=1.2, label="Error")
    ax4.axhline(0, color="black", lw=0.8, alpha=0.4)
    ax4.fill_between(t, V_best - V_real, alpha=0.15, color=COLOR_SIM)
    ax4.set_ylabel("Velocity Error (rad/s)")
    ax4.set_title("Velocity Error")
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.25)

    # Row 3: Current Command
    ax5 = fig.add_subplot(gs[2, :])
    ax5.plot(t, current_A * 1000, color=COLOR_CHIRP, lw=1.2, label="Current Command (mA)")
    ax5.set_ylabel("Current (mA)")
    ax5.set_xlabel("Time (s)")
    ax5.set_title("Chirp Current Command")
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.25)

    out_path = os.path.join(output_dir, "trajectory_comparison.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)


def _plot_convergence(history, output_dir):
    """
    收敛曲线（2 列）。

    Col 1 — Loss Convergence (log):
      橙色 — Best loss (min): 每代最优
      绿色 — Min loss: 每代种群最小
      红色 — Max loss: 每代种群最大
      蓝/灰阴影 — ±1 std
      目的：直观看到 Best 持续下降，Max-Min 差距缩小 → 收敛

    Col 2 — Population Diversity:
      橙色线 — Loss Std: 种群损失标准差（随代数下降表示收敛）
      绿色线 — Loss Range: Max - Min（表示搜索空间被压缩程度）
    """
    gens      = [h["generation"] for h in history]
    best_loss = [h["best_loss"]  for h in history]
    mean_loss = [h["mean_loss"] for h in history]
    min_loss  = [h.get("min_loss", h["best_loss"]) for h in history]
    max_loss  = [h.get("max_loss", h["worst_loss"]) for h in history]
    std_loss  = [h["std_loss"]  for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CMA-ES Convergence", fontsize=13, fontweight="bold")

    # Col 1: Loss Convergence
    ax = axes[0]
    ax.semilogy(gens, best_loss, color=COLOR_BEST, lw=2.0,
                 marker="o", markersize=3, label="Best (min)")
    ax.semilogy(gens, min_loss,  color=COLOR_MIN,  lw=1.5,
                 marker="s", markersize=2, alpha=0.7, label="Population min")
    ax.semilogy(gens, max_loss,  color=COLOR_MAX,  lw=1.5,
                 marker="^", markersize=2, alpha=0.7, label="Population max")
    mean_arr = np.array(mean_loss)
    std_arr  = np.array(std_loss)
    ax.fill_between(gens,
                    np.maximum(mean_arr - std_arr, 1e-12),
                    mean_arr + std_arr,
                    alpha=0.2, color=COLOR_SIM, label="+/-1 std")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Loss (log scale)")
    ax.set_title("Loss Convergence: Best / Min / Max")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25, which="both")

    # Col 2: Population Diversity
    ax2 = axes[1]
    ax2.semilogy(gens, std_loss, color=COLOR_BEST, lw=2.0,
                  label="Loss std")
    range_loss = np.array(max_loss) - np.array(min_loss)
    ax2.semilogy(gens, np.maximum(range_loss, 1e-12), color=COLOR_MAX, lw=1.5,
                  alpha=0.7, label="Max - Min")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Population Diversity (log)")
    ax2.set_title("Population Diversity")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.25, which="both")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "convergence.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)


def _plot_score_history(history, output_dir):
    """
    迭代分数曲线（1 列）。

    X轴 — Generation
    橙色 — Best score (min): 每代最优
    绿色 — Mean score: 每代均值
    红色 — Max score: 每代最差（新增！）
    灰色 — ±1 std
    目的：用户明确看到 Best/Max/Min 三条线
    """
    gens      = [h["generation"] for h in history]
    best_loss = [h["best_loss"]  for h in history]
    mean_loss = [h["mean_loss"] for h in history]
    min_loss  = [h.get("min_loss", h["best_loss"])  for h in history]
    max_loss  = [h.get("max_loss", h["worst_loss"]) for h in history]
    std_arr   = np.array([h["std_loss"] for h in history])
    mean_arr  = np.array(mean_loss)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("CMA-ES Score over Iterations (with Max/Min)", fontsize=13, fontweight="bold")

    # Best
    ax.semilogy(gens, best_loss, color=COLOR_BEST, lw=2.0,
                 marker="o", markersize=4, label="Best (min)")
    # Mean
    ax.semilogy(gens, mean_loss, color=COLOR_SIM, lw=1.5,
                 marker="s", markersize=3, alpha=0.7, label="Mean")
    # Max（最差解）
    ax.semilogy(gens, max_loss, color=COLOR_MAX, lw=1.5,
                 marker="^", markersize=3, alpha=0.7, label="Max (worst)")
    # Population min
    ax.semilogy(gens, min_loss, color=COLOR_MIN, lw=1.5,
                 marker="D", markersize=2, alpha=0.7, label="Population min")
    # ±std
    ax.fill_between(gens,
                    np.maximum(mean_arr - std_arr, 1e-12),
                    mean_arr + std_arr,
                    alpha=0.15, color="gray", label="+/-1 std")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Score (log scale)")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25, which="both")
    ax.set_xlim(0, max(gens) if gens else 1)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "score_history.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)


def _plot_param_history(history, best_params, nom_params, output_dir):
    """
    3 参数演化历史（2 行 x 2 列）。
    Col 1 — Ia (惯量 kg·m²)
    Col 2 — d (阻尼 Nm·s/rad)
    Col 3 — τ_f (摩擦 Nm)
    蓝线=辨识值，红色虚线=标称值，灰色阴影=搜索范围
    """
    from simulate import IA_NOMINAL, IA_NOM_LO, IA_NOM_HI, D_MIN, D_MAX
    from simulate import TAU_F_MIN, TAU_F_MAX

    param_info = [
        (r"$I_a$ (kg m$^2$)",  "Ia",
         IA_NOMINAL * IA_NOM_LO, IA_NOMINAL * IA_NOM_HI,
         nom_params.get("Ia", 5.964e-5)),
        (r"$d$ (Nm s/rad)",    "d",
         D_MIN, D_MAX,
         nom_params.get("d", 0.5)),
        (r"$\tau_f$ (Nm)",     "tau_f",
         TAU_F_MIN, TAU_F_MAX,
         nom_params.get("tau_f", 0.0)),
    ]

    gens = [h["generation"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Parameter Evolution History", fontsize=13, fontweight="bold")

    for i, (name, key, lo, hi, nv) in enumerate(param_info):
        ax = axes[i]
        bv = best_params[key]
        ax.axhline(bv, color=COLOR_SIM,  lw=2.0, label=f"Ident: {bv:.3e}")
        ax.axhline(nv, color=COLOR_REAL, lw=1.5, ls="--", alpha=0.8, label=f"Nominal: {nv:.3e}")
        ax.axhspan(lo, hi, alpha=0.1, color="gray", label="Search range")
        ax.set_xlabel("Generation")
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.tight_layout()
    out_path = os.path.join(output_dir, "param_history.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)


def _plot_param_comparison(best_params, nom_params, loss_best, output_dir):
    """
    辨识参数柱状对比图。

    3 组柱：Ia/1e-5、d、τ_f
    红色=标称值，蓝色=辨识值
    直观显示偏差大小
    """
    labels   = [r"$I_a$/1e-5", r"$d$", r"$\tau_f$"]
    best_vals = [
        best_params["Ia"] / 1e-5,
        best_params["d"],
        best_params["tau_f"],
    ]
    nom_vals  = [
        nom_params.get("Ia", 5.964e-5) / 1e-5,
        nom_params.get("d",  0.5),
        nom_params.get("tau_f", 0.0),
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, nom_vals,  width, label="Nominal",
                   color=COLOR_REAL, alpha=0.8)
    bars2 = ax.bar(x + width/2, best_vals, width, label="Identified",
                   color=COLOR_SIM, alpha=0.9)

    ax.set_ylabel("Parameter Value")
    ax.set_title(f"Parameter Comparison  (Loss: {loss_best:.4e})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.25, axis="y")

    def _lbl(bars, scale=1.0):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4g}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

    _lbl(bars1)
    _lbl(bars2)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "param_comparison.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {out_path}")
    plt.close(fig)
