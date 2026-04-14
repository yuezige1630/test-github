"""
===================================================================
  GPU 物理仿真引擎 — simulate.py
===================================================================
  功能：
    1. GPU 并行仿真 N 个独立环境（每个一套参数）
    2. 动力学方程: τ = Kt·I_delayed − d·ω − τ_f·sign(ω)
    3. 欧拉积分: ω += τ/Ia·dt,  θ += ω·dt
    4. 力矩延迟缓冲区（延迟作用于力矩）

  优化参数（3 个，仅辨识）：
    [0] log_Ia   : 惯量对数   kg·m²  [log(5.96e-5×0.3), log(5.96e-5×10)]
    [1] d        : 粘性阻尼   Nm·s/rad [0.01, 2.0]
    [2] tau_f    : 库仑摩擦   Nm      [0.001, 0.5]

  固定参数（不辨识）：
    Kt       = 0.118   Nm/A  厂家给定
    N_delay  = 1       步    2ms
    enc_bias = 0        rad   用户确认无偏置

  使用方法:
    >>> sim = ParallelMotorSimulator(num_envs=4096, data_len=1000, device="cuda")
    >>> params = torch.randn(4096, 3, device="cuda")
    >>> losses = sim(params, current_A, P_real, V_real)
===================================================================
"""

import torch
import numpy as np
from typing import Optional

DT = 1 / 500.0

# ── 固定参数（不参与辨识）──────────────────────────────
KT_FIXED    = 0.118          # Nm/A  厂家给定
N_DELAY_FIXED = 1            # 步     2 ms
ENC_BIAS_FIXED = 0.0         # rad    用户确认无偏置

# ── 辨识参数搜索范围 ──────────────────────────────────
IA_NOMINAL  = 5.964e-5      # kg·m²  标称惯量
IA_NOM_LO   = 0.3           # 搜索范围下界倍率
IA_NOM_HI   = 10.0          # 搜索范围上界倍率
D_MIN       = 0.001         # Nm·s/rad  (扫描显示真实最优在 0.036 附近)
D_MAX       = 2.0
TAU_F_MIN   = 0.001         # Nm
TAU_F_MAX   = 0.5

SIGN_PENALTY_WEIGHT = 0.0   # 无负载小信号，sign 惩罚会导致 loss 爆炸
VEL_LOSS_WEIGHT     = 0.0   # 关键：V_real.var() ≈ 0.0097（极小噪声方差）导致
                             # vel_loss = raw_vel_MSE / 0.0097 被放大 ~2500 万倍，
                             # 完全淹没 pos_loss 梯度，CMA-ES 无法辨识 d/τ_f
ALIGN_RANGE         = 15


# ═══════════════════════════════════════════════════════════════
#                     损失函数工具
# ═══════════════════════════════════════════════════════════════

def compute_aligned_mse(
    P_sim: torch.Tensor,
    P_real: torch.Tensor,
    align_range: int = 10,
) -> torch.Tensor:
    """
    带对齐搜索的归一化 MSE。

    参照 PACE cma_es.py 第 72-75 行：
    loss = Σ (sim_pos - real_pos - bias)^2
    其中 bias 是编码器偏置（由优化器提供）。

    Parameters
    ----------
    P_sim  : (num_envs, N)  仿真位置轨迹（编码器坐标系）
    P_real : (N,) 或 (1, N)  实测位置轨迹

    Returns
    -------
    losses : (num_envs,)  归一化 MSE
    """
    if P_real.ndim == 1:
        P_real = P_real.unsqueeze(0)
    num_envs, N = P_sim.shape
    device = P_sim.device

    p_var = torch.var(P_real) + 1e-12

    best_losses = torch.full((num_envs,), float("inf"), device=device)

    for offset in range(-align_range, align_range + 1):
        if offset > 0:
            l = N - offset
            mse = torch.mean(
                (P_sim[:, offset:offset + l] - P_real[:, :l]) ** 2, dim=1
            )
        elif offset < 0:
            skip = -offset
            l = N - skip
            mse = torch.mean(
                (P_sim[:, :l] - P_real[:, skip:skip + l]) ** 2, dim=1
            )
        else:
            mse = torch.mean((P_sim - P_real) ** 2, dim=1)
        best_losses = torch.minimum(best_losses, mse)

    return best_losses / p_var


def compute_velocity_loss(
    V_sim: torch.Tensor,
    V_real: torch.Tensor,
) -> torch.Tensor:
    """
    速度 MSE 损失（用于无负载场景）。

    无负载时位置变化极小（≈ 0.0086 rad），仅用位置损失无法辨识参数。
    加入速度损失可以在电流→速度的动态响应上提供额外约束。

    使用 V_real 的方差归一化（而非位置方差）。
    """
    if V_real.ndim == 1:
        V_real = V_real.unsqueeze(0)
    v_var = torch.var(V_real) + 1e-12
    return torch.mean((V_sim - V_real) ** 2, dim=1) / v_var


def compute_sign_penalty(
    V_sim: torch.Tensor,
    V_real: torch.Tensor,
) -> torch.Tensor:
    """sign(v) 不一致惩罚（PACE 同款）。"""
    if V_real.ndim == 1:
        V_real = V_real.unsqueeze(0)
    sign_sim  = torch.sign(V_sim)
    sign_real = torch.sign(V_real)
    return torch.mean((sign_sim != sign_real).float(), dim=1)


# ═══════════════════════════════════════════════════════════════
#              GPU 并行电机仿真器（PACE 架构）
# ═══════════════════════════════════════════════════════════════

class ParallelMotorSimulator:
    """
    GPU 并行电机仿真器。

    固定参数：
      Kt=0.118 Nm/A, N_delay=1 步, enc_bias=0

    优化参数（3 个，归一化 x ∈ [0,1]）：
      [0] log_Ia : 惯量对数   kg·m²
      [1] d      : 粘性阻尼   Nm·s/rad
      [2] tau_f  : 库仑摩擦   Nm
    """

    def __init__(
        self,
        num_envs: int,
        data_len: int,
        device: str = "cuda",
        max_delay_steps: int = 10,
    ):
        self.num_envs        = num_envs
        self.data_len        = data_len
        self.device          = device
        self.max_delay_steps = max_delay_steps

        # 预分配 GPU 缓冲区
        self.state            = torch.zeros(num_envs, 2, dtype=torch.float32, device=device)
        self.torque_delay_buf = torch.zeros(num_envs, max_delay_steps, dtype=torch.float32, device=device)
        self.delay_ptr       = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.pos_traj        = torch.zeros(num_envs, data_len, dtype=torch.float32, device=device)
        self.vel_traj        = torch.zeros(num_envs, data_len, dtype=torch.float32, device=device)

    # ─────────────────────────────────────────────────────────
    @staticmethod
    def x_to_params(x: torch.Tensor) -> dict:
        """
        归一化参数 x ∈ [0,1] → 物理参数。

        Parameters
        ----------
        x : (num_envs, 3)  归一化参数 [log_Ia, d, tau_f]

        Returns
        -------
        dict: Kt(=0.118), Ia, d, tau_f, n_delay(=1), enc_bias(=0)
        """
        x_c = torch.clamp(x, 0.0, 1.0)

        # Ia：对数空间
        log_ia_min = np.log(IA_NOMINAL * IA_NOM_LO)
        log_ia_max = np.log(IA_NOMINAL * IA_NOM_HI)
        log_ia     = log_ia_min + x_c[:, 0] * (log_ia_max - log_ia_min)
        Ia         = torch.exp(log_ia)

        # d, tau_f
        d     = D_MIN + x_c[:, 1] * (D_MAX - D_MIN)
        tau_f = TAU_F_MIN + x_c[:, 2] * (TAU_F_MAX - TAU_F_MIN)

        return dict(
            Kt=KT_FIXED,
            Ia=Ia,
            d=d,
            tau_f=tau_f,
            n_delay=N_DELAY_FIXED,
            enc_bias=ENC_BIAS_FIXED,
        )

    # ─────────────────────────────────────────────────────────
    def reset(self):
        """重置仿真状态。"""
        self.state.zero_()
        self.torque_delay_buf.zero_()
        self.delay_ptr.zero_()
        self.pos_traj.zero_()
        self.vel_traj.zero_()

    # ─────────────────────────────────────────────────────────
    def step(self, I: torch.Tensor, params: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        执行一步仿真。

        流程：
          1. 力矩延迟缓冲区写入
          2. 延迟读取（固定 N_DELAY_FIXED = 1 步）
          3. 动力学计算（欧拉积分）
          4. 返回位置（无偏置）和速度

        Returns
        -------
        pos, vel : (num_envs,), (num_envs,)
        """
        # ── 1. 力矩延迟缓冲区写入 ──────────────────────────────
        ptr = self.delay_ptr
        self.torque_delay_buf[:, ptr] = I.to(torch.float32)
        self.delay_ptr = (ptr + 1) % self.max_delay_steps

        # ── 2. 延迟读取 ──────────────────────────────────────
        n_delay   = N_DELAY_FIXED
        read_pos  = (self.delay_ptr - n_delay + self.max_delay_steps) % self.max_delay_steps
        I_delayed = self.torque_delay_buf.gather(dim=1, index=read_pos.unsqueeze(1)).squeeze(1)

        # ── 3. 动力学 ────────────────────────────────────────
        theta     = self.state[:, 0]
        omega     = self.state[:, 1]

        tau_motor = params["Kt"] * I_delayed
        tau_damp  = params["d"]  * omega
        sign_omega = torch.where(
            omega.abs() < 1e-8,
            torch.sign(torch.randn_like(omega) * 1e-6),
            torch.sign(omega)
        )
        tau_fric  = params["tau_f"] * sign_omega
        tau_eff   = tau_motor - tau_damp - tau_fric

        # ── 4. 欧拉积分 ────────────────────────────────────
        omega_new = (omega + (tau_eff / params["Ia"]) * DT).clamp(-500.0, 500.0)
        theta_new = (theta + omega_new * DT).clamp(-500.0, 500.0)

        self.state[:, 0] = theta_new
        self.state[:, 1] = omega_new

        return theta_new, omega_new

    # ─────────────────────────────────────────────────────────
    def __call__(
        self,
        x: torch.Tensor,
        current_A: torch.Tensor,
        P_real: torch.Tensor,
        V_real: torch.Tensor,
        return_trajectories: bool = False,
    ) -> torch.Tensor:
        """
        完整仿真并计算损失。

        Parameters
        ----------
        x               : (num_envs, 3)  归一化参数 [log_Ia, d, tau_f]
        current_A       : (data_len,)    电流指令（A）
        P_real         : (data_len,)    实测位置（rad）
        V_real         : (data_len,)    实测速度（rad/s）
        return_trajectories : bool        是否返回完整轨迹

        Returns
        -------
        losses : (num_envs,)  归一化损失
        """
        params = self.x_to_params(x)
        self.reset()

        # 用第一个电流值初始化力矩延迟缓冲区
        init_cur = current_A[0]
        self.torque_delay_buf.fill_(init_cur.to(torch.float32))
        self.delay_ptr.zero_()

        # 主仿真循环
        for t in range(self.data_len):
            pos_t, vel_t = self.step(current_A[t], params)
            self.pos_traj[:, t] = pos_t
            self.vel_traj[:, t] = vel_t

        # 损失计算（PACE 同款 + 速度损失）
        # 无负载时位置变化极小（≈ 0.0086 rad），加入速度损失增强约束
        pos_mse   = compute_aligned_mse(self.pos_traj, P_real, ALIGN_RANGE)
        vel_mse   = compute_velocity_loss(self.vel_traj, V_real)
        sign_pen  = compute_sign_penalty(self.vel_traj, V_real)
        losses    = pos_mse + VEL_LOSS_WEIGHT * vel_mse + SIGN_PENALTY_WEIGHT * sign_pen

        if return_trajectories:
            return losses, self.pos_traj, self.vel_traj
        return losses

    # ─────────────────────────────────────────────────────────
    def simulate_trajectory(
        self,
        x_single: np.ndarray,
        current_A: np.ndarray,
        P_real: Optional[np.ndarray] = None,
        V_real: Optional[np.ndarray] = None,
    ) -> dict:
        """
        单套参数仿真（可视化用）。

        Parameters
        ----------
        x_single  : (3,)  归一化参数 [log_Ia, d, tau_f]
        current_A : (N,)  电流指令（A）
        P_real    : (N,)  可选，实测位置
        V_real    : (N,)  可选，实测速度

        Returns
        -------
        dict: pos, vel, loss, pos_loss, vel_loss, sign_pen
        """
        x_gpu = torch.from_numpy(x_single.astype(np.float32)).to(self.device).unsqueeze(0)
        I_gpu = torch.from_numpy(current_A.astype(np.float32)).to(self.device)

        params = self.x_to_params(x_gpu)

        self.reset()
        self.torque_delay_buf.fill_(I_gpu[0].item())
        self.delay_ptr.zero_()

        pos_arr = np.zeros(len(current_A), dtype=np.float32)
        vel_arr = np.zeros(len(current_A), dtype=np.float32)

        for t in range(len(current_A)):
            pos_t, vel_t = self.step(I_gpu[t], params)
            self.pos_traj[0, t] = pos_t[0]
            self.vel_traj[0, t] = vel_t[0]
            pos_arr[t] = pos_t[0].cpu().item()
            vel_arr[t] = vel_t[0].cpu().item()

        result = dict(pos=pos_arr, vel=vel_arr)

        if P_real is not None:
            P_gpu = torch.from_numpy(P_real.astype(np.float32)).to(self.device)
            V_gpu = (torch.from_numpy(V_real.astype(np.float32)).to(self.device)
                     if V_real is not None else None)

            pos_loss = compute_aligned_mse(self.pos_traj, P_gpu, ALIGN_RANGE)[0].item()
            vel_loss = compute_velocity_loss(self.vel_traj, V_gpu)[0].item()
            sign_pen = compute_sign_penalty(self.vel_traj, V_gpu)[0].item()
            loss = pos_loss + VEL_LOSS_WEIGHT * vel_loss + SIGN_PENALTY_WEIGHT * sign_pen
            result["loss"] = loss
            result["pos_loss"] = pos_loss
            result["vel_loss"] = vel_loss
            result["sign_pen"] = sign_pen

        return result


# ═══════════════════════════════════════════════════════════════
#                     单元测试
# ═══════════════════════════════════════════════════════════════

def verify():
    print("=" * 60)
    print("  GPU 仿真器验证（PACE 架构）")
    print("=" * 60)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  设备: {device}")

    num_envs = 512
    data_len = 200

    sim = ParallelMotorSimulator(num_envs=num_envs, data_len=data_len, device=device)

    t    = np.arange(data_len) * DT
    freq = 0.5 + 20 * t / t[-1]
    chirp = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    I    = torch.from_numpy(chirp).to(device)
    P_r  = torch.zeros(data_len, device=device, dtype=torch.float32)
    V_r  = torch.zeros(data_len, device=device, dtype=torch.float32)

    # 3 个参数 [log_Ia, d, tau_f]
    X = np.random.rand(num_envs, 3).astype(np.float32)
    Xt = torch.from_numpy(X).to(device)

    with torch.no_grad():
        losses = sim(Xt, I, P_r, V_r)

    print(f"  环境数: {num_envs}, 步数: {data_len}, 参数数: 6")
    print(f"  损失: mean={losses.mean().item():.4f} min={losses.min().item():.4f}")
    print("  仿真器验证通过！" if losses.mean().item() < 1e6 else "  ⚠ 损失异常！")


if __name__ == "__main__":
    verify()
