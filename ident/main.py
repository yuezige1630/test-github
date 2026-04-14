"""
===================================================================
  主程序入口 — main.py
===================================================================
  功能：
    1. 数据预处理（首次运行）
    2. GPU 物理仿真器验证
    3. CMA-ES 并行参数辨识（精修，200 代）
    4. 自动可视化最优结果

  优化参数（3 个）：
    Ia, d, τ_f

  固定参数（不辨识）：
    Kt=0.118 Nm/A, N_delay=1 步(2ms), enc_bias=0

  使用方法：
    $ python main.py                      # 完整流程
    $ python main.py --skip-preprocess     # 跳过预处理
    $ python main.py --resume             # 从断点恢复
    $ python main.py --generations 50     # 自定义代数
    $ python main.py --num-envs 2048      # 自定义并行数
===================================================================
"""

import os
import sys
import argparse
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

DATA_CSV   = os.path.join(PARENT_DIR, "J180205_no_load1.csv")
DATA_NPZ   = os.path.join(BASE_DIR, "data_preprocessed.npz")
RESULT_PKL = os.path.join(BASE_DIR, "checkpoint_final.pkl")
CKPT_PKL   = os.path.join(BASE_DIR, "checkpoint.pkl")


# ═══════════════════════════════════════════════════════════════
#                     主流程
# ═══════════════════════════════════════════════════════════════

def run_preprocess():
    """运行数据预处理。"""
    print("\n" + "=" * 70)
    print("  步骤 1/4 — 数据预处理")
    print("=" * 70)
    from preprocess import preprocess
    data = preprocess(save_path=DATA_NPZ, plot=True)
    return data


def verify_simulator(data):
    """验证 GPU 仿真器基础功能（3 参数版）。"""
    print("\n" + "=" * 70)
    print("  步骤 2/4 — 仿真器验证")
    print("=" * 70)
    from simulate import ParallelMotorSimulator, IA_NOMINAL, IA_NOM_LO, IA_NOM_HI, D_MIN, D_MAX

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  使用设备: {device}")

    num_envs = 512
    data_len = len(data["current_A"])

    sim = ParallelMotorSimulator(
        num_envs=num_envs,
        data_len=data_len,
        device=device,
    )

    # 3 维归一化参数 [log_Ia, d, tau_f]
    x_nom = np.array([0.5, 0.5, 0.0], dtype=np.float64)  # 标称值初始
    x_batch = np.tile(x_nom, (num_envs, 1))

    I_t = torch.from_numpy(data["current_A"]).to(device)
    P_r = torch.from_numpy(data["P_real"]).to(device)
    V_r = torch.from_numpy(data["V_real"]).to(device)
    x_t = torch.from_numpy(x_batch.astype(np.float32)).to(device)

    with torch.no_grad():
        losses = sim(x_t, I_t, P_r, V_r)

    print(f"  标称参数批量损失: {losses.mean().item():.6f}")
    print(f"  min={losses.min().item():.6f}  max={losses.max().item():.6f}")
    print(f"  std={losses.std().item():.6f}")
    print("  仿真器验证通过！" if losses.mean().item() < 1e6 else "  ⚠ 损失异常！")
    return True


def run_optimization(
    data,
    num_envs: int = 4096,
    max_generations: int = 200,
    resume: bool = False,
):
    """启动 CMA-ES 优化（3 参数版）。"""
    print("\n" + "=" * 70)
    print("  步骤 3/4 — CMA-ES 参数辨识")
    print("=" * 70)
    from identify import CMAESOptimizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  并行环境数: {num_envs}")
    print(f"  最大代数: {max_generations}")
    print(f"  设备: {device}")
    print(f"  断点恢复: {resume}")

    optimizer = CMAESOptimizer(
        num_envs=num_envs,
        data_len=len(data["current_A"]),
        device=device,
        max_generations=max_generations,
        checkpoint_path=CKPT_PKL,
        epsilon=0.01,
        sigma=0.5,
    )

    optimizer.load_data(
        data["current_A"],
        data["P_real"],
        data["V_real"],
    )

    result = optimizer.optimize(resume=resume, verbose=True)
    print(result.summary(max_generations=max_generations))

    # 保存最终结果
    result.save(RESULT_PKL)
    print(f"\n  最终结果已保存: {RESULT_PKL}")

    return result


def run_visualization(result_path: str, data_path: str):
    """生成结果可视化图。"""
    print("\n" + "=" * 70)
    print("  步骤 4/4 — 结果可视化")
    print("=" * 70)
    from visualize import plot_results

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 标称参数（3 个 + 3 个固定）
    nominal_params = dict(
        Kt=0.118,          # 固定
        Ia=5.964e-5,
        d=0.5,              # 标称值
        tau_f=0.0,
        n_delay=1,           # 固定
        enc_bias=0.0,        # 固定
    )

    plot_results(
        result_path=result_path,
        data_path=data_path,
        output_dir=BASE_DIR,
        nominal_params=nominal_params,
        device=device,
    )


# ═══════════════════════════════════════════════════════════════
#                     主入口
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="钛虎电机 CMA-ES 参数并行辨识系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                          # 完整流程
  python main.py --skip-preprocess         # 跳过预处理
  python main.py --resume                 # 从断点恢复
  python main.py --generations 50          # 50 代快速测试
  python main.py --num-envs 2048          # 2048 并行环境
  python main.py --viz-only               # 仅生成可视化
        """
    )
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="跳过预处理步骤")
    parser.add_argument("--resume",          action="store_true",
                        help="从 checkpoint 恢复")
    parser.add_argument("--viz-only",        action="store_true",
                        help="仅生成可视化（需要已有 pkl 结果）")
    parser.add_argument("--generations",     type=int,   default=200,
                        help="CMA-ES 最大代数（默认 200）")
    parser.add_argument("--num-envs",        type=int,   default=4096,
                        help="并行环境数量（默认 4096）")
    parser.add_argument("--device",          type=str,   default="cuda",
                        help="计算设备（默认 cuda）")
    args = parser.parse_args()

    os.chdir(BASE_DIR)

    # ── 仅可视化 ──────────────────────────────────────────────
    if args.viz_only:
        if not os.path.exists(RESULT_PKL):
            print(f"错误: 结果文件不存在: {RESULT_PKL}")
            sys.exit(1)
        run_visualization(RESULT_PKL, DATA_NPZ)
        return

    # ── 数据预处理 ────────────────────────────────────────────
    data = None
    if args.skip_preprocess:
        if not os.path.exists(DATA_NPZ):
            print(f"错误: 数据文件不存在: {DATA_NPZ}")
            print("  请首次运行时不加 --skip-preprocess")
            sys.exit(1)
        print(f"  加载已有数据: {DATA_NPZ}")
        nd = np.load(DATA_NPZ)
        data = {k: nd[k] for k in nd.files}
        print(f"  数据点数: {data['N']}")
    else:
        data = run_preprocess()

    # ── 仿真器验证 ────────────────────────────────────────────
    if not args.skip_preprocess:
        verify_simulator(data)

    # ── CMA-ES 优化 ───────────────────────────────────────────
    result = run_optimization(
        data,
        num_envs=args.num_envs,
        max_generations=args.generations,
        resume=args.resume,
    )

    # ── 可视化 ───────────────────────────────────────────────
    run_visualization(RESULT_PKL, DATA_NPZ)

    print("\n" + "=" * 70)
    print("  全部完成！")
    print("=" * 70)
    print(f"  结果文件: {RESULT_PKL}")
    print(f"  可视化图: {BASE_DIR}/trajectory_comparison.png")
    print(f"  收敛曲线: {BASE_DIR}/convergence.png")
    print(f"  参数历史: {BASE_DIR}/param_history.png")
    print(f"  参数对比: {BASE_DIR}/param_comparison.png")


if __name__ == "__main__":
    main()
