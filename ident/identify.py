"""
===================================================================
  CMA-ES 并行优化器 — identify.py
===================================================================
  功能：
    1. 使用 cmaes 库进行全局参数优化
    2. 每一代评估 num_envs 个候选参数（GPU 并行仿真）
    3. 支持断点续跑、早停、TensorBoard 日志

  优化参数（3 个）：
    x[0]: log_Ia   : 惯量对数   kg·m²  [Ia_nom×0.3, Ia_nom×10]
    x[1]: d        : 粘性阻尼   Nm·s/rad [0.01, 2.0]
    x[2]: tau_f    : 库仑摩擦   Nm      [0.001, 0.5]

  固定参数（不辨识）：
    Kt      = 0.118  Nm/A  厂家给定
    N_delay = 1      步    2 ms
    enc_bias = 0     rad   用户确认无偏置

  损失函数（3 项加权）：
    pos_loss   : 位置 MSE（对齐搜索）
    vel_loss   : 速度 MSE
    sign_pen   : sign(v) 不一致惩罚
===================================================================
"""

import os
import time
import pickle
import numpy as np
import torch
import cmaes
from typing import Optional, List
from dataclasses import dataclass

from simulate import (
    ParallelMotorSimulator,
    IA_NOMINAL, IA_NOM_LO, IA_NOM_HI,
    D_MIN, D_MAX,
    TAU_F_MIN, TAU_F_MAX,
)

DT = 1 / 500.0


# ═══════════════════════════════════════════════════════════════
#                     优化结果数据结构
# ═══════════════════════════════════════════════════════════════

@dataclass
class OptimizationResult:
    best_x: np.ndarray
    best_physical: dict
    best_loss: float
    generation: int
    history: List[dict]
    time_total: float
    device: str
    converged_early: bool = False

    def save(self, path: str):
        state = {
            "best_x": self.best_x,
            "best_physical": self.best_physical,
            "best_loss": self.best_loss,
            "generation": self.generation,
            "history": self.history,
            "time_total": self.time_total,
            "device": self.device,
            "converged_early": self.converged_early,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        print(f"  结果已保存: {path}")

    @staticmethod
    def load(path: str) -> "OptimizationResult":
        with open(path, "rb") as f:
            return OptimizationResult(**pickle.load(f))

    def summary(self, max_generations: int = None) -> str:
        p = self.best_physical
        stop = "早停" if self.converged_early else f"{max_generations or self.generation}代耗尽"
        return (
            f"\n"
            f"  ╔══════════════════════════════════════════════════╗\n"
            f"  ║       CMA-ES 最优辨识结果                         ║\n"
            f"  ╠══════════════════════════════════════════════════╣\n"
            f"  ║  Kt        = {0.118:.6f}  Nm/A  (固定)        ║\n"
            f"  ║  Ia        = {p['Ia']:.6e}  kg·m²            ║\n"
            f"  ║  d         = {p['d']:.6f}  Nm·s/rad         ║\n"
            f"  ║  τ_f       = {p['tau_f']:.6f}  Nm             ║\n"
            f"  ║  N_delay   = 1  步 (2 ms)  (固定)           ║\n"
            f"  ╠══════════════════════════════════════════════════╣\n"
            f"  ║  损失      = {self.best_loss:.6f}                    ║\n"
            f"  ║  最优代数  = {self.generation}                          ║\n"
            f"  ║  总耗时    = {self.time_total:.1f} s                  ║\n"
            f"  ║  停止原因  = {stop}                        ║\n"
            f"  ╚══════════════════════════════════════════════════╝"
        )


# ═══════════════════════════════════════════════════════════════
#                     CMA-ES 优化器
# ═══════════════════════════════════════════════════════════════

class CMAESOptimizer:
    """
    GPU 并行 CMA-ES 参数辨识器。

    Parameters
    ----------
    num_envs        : int  并行评估数（= 种群大小 λ）
    data_len        : int  Chirp 数据长度
    device          : str  计算设备
    max_generations : int  最大迭代代数
    epsilon         : float  早停阈值（默认 0.01）
    sigma           : float  CMA-ES 初始步长
    checkpoint_path : str  断点保存路径
    save_interval   : int  保存间隔
    x_init          : np.ndarray  初始归一化参数（可选）
    """

    def __init__(
        self,
        num_envs: int = 4096,
        data_len: int = 1000,
        device: str = "cuda",
        max_generations: int = 200,
        epsilon: float = 0.01,
        sigma: float = 0.5,
        checkpoint_path: str = "checkpoint.pkl",
        save_interval: int = 10,
        x_init: np.ndarray = None,
    ):
        self.num_envs   = num_envs
        self.data_len   = data_len
        self.device     = device
        self.max_gener  = max_generations
        self.epsilon    = epsilon
        self.sigma      = sigma
        self.ckpt_path  = checkpoint_path
        self.save_interval = save_interval

        # 创建仿真器
        self.simulator = ParallelMotorSimulator(
            num_envs=num_envs,
            data_len=data_len,
            device=device,
        )

        self._current_A: Optional[torch.Tensor] = None
        self._P_real:    Optional[torch.Tensor] = None
        self._V_real:    Optional[torch.Tensor] = None

        # 初始归一化参数（3 维）
        self._x0 = self._nominal_x()
        if x_init is not None and len(x_init) == 3:
            self._x0 = np.asarray(x_init, dtype=np.float64)

        self.history: List[dict] = []
        self._start_time: Optional[float] = None
        self._converged_early = False

    # ─────────────────────────────────────────────────────────
    def _nominal_x(self) -> np.ndarray:
        """标称参数 → 归一化 [0,1] 空间（3 维）。"""
        return np.array([0.5, 0.5, 0.0], dtype=np.float64)  # Ia居中，d居中，τ_f小值

    # ─────────────────────────────────────────────────────────
    def load_data(self, current_A, P_real, V_real):
        self._current_A = torch.from_numpy(current_A.astype(np.float32)).to(self.device)
        self._P_real    = torch.from_numpy(P_real.astype(np.float32)).to(self.device)
        self._V_real    = torch.from_numpy(V_real.astype(np.float32)).to(self.device)
        self.data_len   = len(current_A)
        print(f"  数据已加载: {self.data_len} 步, 设备={self.device}")

    # ─────────────────────────────────────────────────────────
    def x_to_physical(self, x: np.ndarray) -> dict:
        """归一化 x → 物理参数 dict（3 维）。"""
        x_c = np.clip(x, 0.0, 1.0)

        log_lo = np.log(IA_NOMINAL * IA_NOM_LO)
        log_hi = np.log(IA_NOMINAL * IA_NOM_HI)
        Ia = np.exp(log_lo + x_c[0] * (log_hi - log_lo))

        d     = D_MIN  + x_c[1] * (D_MAX  - D_MIN)
        tau_f = TAU_F_MIN + x_c[2] * (TAU_F_MAX - TAU_F_MIN)

        return dict(Ia=Ia, d=d, tau_f=tau_f)

    # ─────────────────────────────────────────────────────────
    def evaluate_batch(self, X: np.ndarray) -> np.ndarray:
        """批量评估候选参数（GPU 并行仿真）。"""
        x_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            losses = self.simulator(x_t, self._current_A, self._P_real, self._V_real)
        return losses.cpu().numpy()

    # ─────────────────────────────────────────────────────────
    def optimize(
        self,
        resume: bool = False,
        verbose: bool = True,
    ) -> OptimizationResult:
        """启动 CMA-ES 优化。"""
        self._start_time = time.time()

        # ── 断点恢复 ─────────────────────────────────────────
        start_gen = 0
        cma_state = None
        best_loss = float("inf")
        best_x    = self._x0.copy()
        if resume and os.path.exists(self.ckpt_path):
            print("  从断点恢复...")
            cma_state = self._load_checkpoint()
            start_gen  = cma_state["generation"] + 1
            best_loss  = cma_state["best_loss"]
            best_x     = cma_state["best_x"]
            self.history = cma_state["history"]
            print(f"  恢复至第 {start_gen} 代，最优损失={best_loss:.6f}")

        # ── CMA-ES 初始化 ───────────────────────────────────
        pop_size = self.num_envs
        cma = cmaes.CMA(
            mean=best_x.copy() if cma_state else self._x0,
            sigma=self.sigma,
            population_size=pop_size,
            seed=42,
        )

        if verbose:
            print("=" * 75)
            print("  CMA-ES 参数辨识（3 参数版）")
            print("=" * 75)
            print(f"  并行环境数  : {self.num_envs}")
            print(f"  参数维度    : 3  (log_Ia, d, tau_f)")
            print(f"  最大代数    : {self.max_gener}")
            print(f"  早停阈值 ε  : {self.epsilon}")
            print(f"  设备        : {self.device}")
            print(f"  固定参数: Kt=0.118, N_delay=1, enc_bias=0")
            print(f"  损失项: pos_loss (仅此一项，vel_loss 因量纲失衡禁用)")
            p0 = self.x_to_physical(self._x0)
            print(f"  初始参数: Ia={p0['Ia']:.3e} d={p0['d']:.4f} tau_f={p0['tau_f']:.4f}")
            print(f"  初始 x: {self._x0}")
            print("=" * 75)

        # ── 主循环 ───────────────────────────────────────────
        for gen in range(start_gen, self.max_gener):
            t_gen = time.time()

            # 生成种群
            X_list = []
            for _ in range(pop_size):
                x = cma.ask()
                X_list.append(np.array(x, dtype=np.float64))
            X_batch = np.stack(X_list)  # (pop_size, 3)

            # 批量仿真评估
            losses = self.evaluate_batch(X_batch)  # (pop_size,)

            # CMA-ES 更新
            solutions = [(X_list[i], float(losses[i])) for i in range(pop_size)]
            cma.tell(solutions)

            # 最优更新
            gen_best_idx  = int(np.argmin(losses))
            gen_best_loss = float(losses[gen_best_idx])
            gen_best_x    = X_batch[gen_best_idx].copy()

            if gen_best_loss < best_loss:
                best_loss = gen_best_loss
                best_x    = gen_best_x.copy()

            # 早停判断
            diff_score = (losses.max() - losses.min()) / (losses.min() + 1e-12)
            self._converged_early = (diff_score < self.epsilon)

            # 历史记录
            entry = dict(
                generation=gen,
                best_loss=gen_best_loss,
                mean_loss=float(np.mean(losses)),
                worst_loss=float(np.max(losses)),
                min_loss=float(np.min(losses)),   # ← 新增
                max_loss=float(np.max(losses)),   # ← 新增
                std_loss=float(np.std(losses)),
                diff_score=float(diff_score),
            )
            self.history.append(entry)

            # 日志输出
            t_elapsed = time.time() - self._start_time
            t_dur     = time.time() - t_gen

            if verbose and (gen % 5 == 0 or gen == self.max_gener - 1 or self._converged_early):
                p = self.x_to_physical(best_x)
                conv_flag = " ★收敛★" if self._converged_early else ""
                print(
                    f"  Gen {gen:3d}/{self.max_gener} | "
                    f"最优={gen_best_loss:12.4f} | "
                    f"均值={np.mean(losses):12.4f} | "
                    f"最差={np.max(losses):12.4f} | "
                    f"Ia={p['Ia']:.3e} "
                    f"d={p['d']:.4f} "
                    f"τf={p['tau_f']:.4f}{conv_flag} | "
                    f"+{t_dur:.1f}s +{t_elapsed:.0f}s"
                )

            # 断点保存
            if gen % self.save_interval == 0 and gen > 0:
                self._save_checkpoint(gen, best_x, best_loss)

            # 早停
            if self._converged_early:
                print(f"\n  ★ 早停：diff_score={diff_score:.6f} < ε={self.epsilon}")
                best_x = np.array(cma._mean)
                break

        # ── 最终结果 ─────────────────────────────────────────
        total_time    = time.time() - self._start_time
        best_physical = self.x_to_physical(best_x)
        best_generation = min(
            range(len(self.history)),
            key=lambda i: self.history[i]["best_loss"]
        )

        result = OptimizationResult(
            best_x=best_x,
            best_physical=best_physical,
            best_loss=best_loss,
            generation=best_generation,
            history=self.history,
            time_total=total_time,
            device=self.device,
            converged_early=self._converged_early,
        )

        self._save_checkpoint(gen if "gen" in dir() else self.max_gener - 1, best_x, best_loss)
        final_path = self.ckpt_path.replace(".pkl", "_final.pkl")
        result.save(final_path)

        if verbose:
            print(result.summary(max_generations=self.max_gener))

        return result

    # ─────────────────────────────────────────────────────────
    def _save_checkpoint(self, generation: int, best_x: np.ndarray, best_loss: float):
        state = {
            "generation": generation,
            "best_x": best_x,
            "best_loss": best_loss,
            "history": self.history,
        }
        with open(self.ckpt_path, "wb") as f:
            pickle.dump(state, f)

    def _load_checkpoint(self) -> dict:
        with open(self.ckpt_path, "rb") as f:
            return pickle.load(f)


# ═══════════════════════════════════════════════════════════════
#                     快速验证
# ═══════════════════════════════════════════════════════════════

def quick_test():
    print("=" * 60)
    print("  CMA-ES 快速测试（5 代）")
    print("=" * 60)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  设备: {device}")

    optimizer = CMAESOptimizer(
        num_envs=512,
        data_len=200,
        device=device,
        max_generations=5,
        checkpoint_path="test_ckpt.pkl",
    )

    dt = 1 / 500.0
    t  = np.arange(200) * dt
    freq = 0.5 + 20 * t / t[-1]
    current = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    P_real  = np.zeros(200, dtype=np.float32)
    V_real  = np.zeros(200, dtype=np.float32)

    optimizer.load_data(current, P_real, V_real)
    result = optimizer.optimize(verbose=True)
    print(result.summary(max_generations=5))

    if os.path.exists("test_ckpt.pkl"):
        os.remove("test_ckpt.pkl")
    print("  快速测试完成！")


if __name__ == "__main__":
    quick_test()
