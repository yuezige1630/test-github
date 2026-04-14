# 钛虎电机参数并行辨识

基于 CMA-ES 进化算法 + GPU 物理仿真的无负载电机参数辨识系统。支持 Isaac Sim 物理引擎和纯 PyTorch GPU 仿真器两种后端。

## 硬件与固件要求

- **电机**：钛虎 B18 无刷直流电机
- **驱动器**：支持电流环指令（Chirp 扫频激励）
- **编码器**：绝对值编码器（精度影响辨识精度）
- **采样率**：500 Hz（dt = 2 ms）
- **测试条件**：无负载（电机轴垂直悬挂，排除重力干扰）

## 目录结构

```
电机测试无负载/
├── J180205_no_load1.csv          # 实测数据（Chirp 扫频激励）
├── J180205_no_load.csv           # 备用数据
├── meshes/                        # Isaac Sim 视觉网格（obj/stl）
├── urdf/                          # Isaac Sim 机器人 URDF
└── ident/                        # 辨识代码主目录
    ├── requirements.txt           # Python 依赖
    ├── README.md                  # 本文件
    ├── preprocess.py             # 数据预处理（步骤一）
    ├── simulate.py                # GPU 并行物理仿真引擎
    ├── identify.py                # CMA-ES 优化器
    ├── visualize.py              # 结果可视化
    ├── main.py                    # 主程序入口（步骤三）
    ├── isaac_extension.py        # Isaac Sim 扩展 Launcher（备选）
    ├── identify_freq.py          # 频域辨识（辅助参考）
    └── test_sim.py               # 仿真器单元测试
```

## 运行步骤

### 第一步：Isaac Sim 准备（仅 Isaac Sim 后端需要）

如使用纯 PyTorch GPU 仿真器（默认、推荐），可跳过此步骤。

**前置条件**：
- 已安装 NVIDIA Isaac Sim（Omniverse 2023.1 或更新版本）
- Isaac Sim Python 环境可用（`$ISAAC_SIM/python.sh`）

**操作**：

1. **检查 URDF 文件**：
   ```bash
   cat urdf/robot.urdf    # 确认关节名称、惯性参数
   ```

2. **修改 isaac_extension.py 中的 URDF 路径**（如 URDF 路径不同）：
   ```python
   # isaac_extension.py 第 73 行
   urdf_path = "/path/to/电机测试无负载/urdf/robot.urdf"
   ```

3. **运行 Isaac Sim 扩展**（在 Isaac Sim 环境中）：
   ```bash
   cd $ISAAC_SIM
   ./python.sh /path/to/电机测试无负载/ident/isaac_extension.py \
       --urdf /path/to/电机测试无负载/urdf/robot.urdf \
       --envs 4096
   ```

   扩展将：
   - 创建 4096 个并行 URDF 克隆
   - 配置 PhysX 物理场景（重力=0，关节摩擦/阻尼=0）
   - 启动 ROS2 主题通信或 Direct API 数据交换

**注意**：Isaac Sim 扩展为框架代码（占位），实际辨识默认使用 `simulate.py` 的纯 PyTorch 实现，无需 Isaac Sim 即可运行。

---

### 第二步：数据预处理

将原始 CSV 实测数据转换为辨识系统所需的标准化 `.npz` 格式。

**输入**：`J180205_no_load1.csv`（6 列：t_cmd, sendValue, t_mes, I_mA, V_dps, P_deg）

**输出**：`ident/data_preprocessed.npz`

**执行**：

```bash
cd ident
python main.py                        # 完整流程（包含预处理）
# 或仅运行预处理
python -c "from preprocess import preprocess; preprocess(save_path='data_preprocessed.npz', plot=True)"
```

预处理流水线：
1. 时间戳分析 → 延迟估计（约 0.8 ms ≈ 0 步）
2. 单位转换（deg/s → rad/s, deg → rad, mA → A）
3. 位置融合（60% 实测 + 40% 积分位置，去除量化噪声和累积漂移）
4. 5 点滑动平均平滑
5. 零位归一化
6. Chirp 激励起始检测

---

### 第三步：运行主程序

三种运行模式，按需选择：

#### 模式 A：完整流程（首次运行）

```bash
cd ident
python main.py --skip-preprocess --generations 200 --num-envs 4096
```

流程：加载预处理数据 → GPU 仿真器验证 → CMA-ES 200 代优化 → 生成可视化图

#### 模式 B：跳过预处理（已有 npz 文件）

```bash
cd ident
python main.py --skip-preprocess --generations 200 --num-envs 4096
```

#### 模式 C：断点恢复（中断后继续）

```bash
cd ident
python main.py --resume --generations 200
```

从 `checkpoint.pkl` 恢复 CMA-ES 状态，继续优化。

#### 模式 D：仅生成可视化（已有 pkl 结果）

```bash
cd ident
python main.py --viz-only
```

#### 命令行参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--skip-preprocess` | 否 | 跳过预处理步骤 |
| `--resume` | 否 | 从断点恢复 |
| `--viz-only` | 否 | 仅生成可视化图 |
| `--generations N` | 200 | CMA-ES 最大代数 |
| `--num-envs N` | 4096 | GPU 并行环境数量（建议 2048 以上） |
| `--device cuda/cpu` | cuda | 计算设备 |

---

## 参数说明

### 待辨识参数（3 个）

| 参数 | 物理意义 | 单位 | 搜索范围 | 说明 |
|------|---------|------|---------|------|
| Ia | 转子惯量 | kg·m² | [Ia_nom×0.3, Ia_nom×10] | 对数空间搜索 |
| d | 粘性阻尼系数 | Nm·s/rad | [0.001, 20.0] | 与电流/速度乘积相关 |
| τ_f | 库仑摩擦力矩 | Nm | [0.001, 0.3] | sign(ω) × τ_f |

### 固定参数（不辨识）

| 参数 | 值 | 来源 |
|------|-----|------|
| Kt | 0.118 Nm/A | 厂家给定 |
| N_delay | 1 步（2 ms） | 时间戳分析 |
| enc_bias | 0 rad | 用户确认 |

### 动力学模型

```
τ_eff = Kt · I_delayed − d · ω − τ_f · sign(ω)
ω_new = ω + (τ_eff / Ia) · dt
θ_new = θ + ω_new · dt
```

---

## 输出文件

| 文件 | 内容 |
|------|------|
| `checkpoint_final.pkl` | 最终优化结果（最优参数） |
| `trajectory_comparison.png` | 仿真 vs 实测轨迹对比 |
| `convergence.png` | CMA-ES 收敛曲线 |
| `param_history.png` | 参数随代数演化 |
| `param_comparison.png` | 标称值 vs 辨识值柱状图 |
| `score_history.png` | 详细迭代分数曲线 |

---

## 依赖

```
numpy>=2.0.0
torch>=2.0.0
cmaes>=0.13.0
scipy>=1.10.0
matplotlib>=3.7.0
pandas>=2.0.0
```

安装：`pip install -r requirements.txt`

推荐使用 conda 环境并确保 CUDA 可用（用于 GPU 加速）：
```bash
conda create -n motor_ident python=3.10
conda activate motor_ident
pip install -r requirements.txt
```

---

## 设计决策说明

### 1. 为什么只辨识 3 个参数

无负载 Chirp 扫频数据的信息量不足以同时辨识所有 6 个电机参数（Kt, Ia, d, τ_f, N_delay, enc_bias）。固定 Kt（厂家给定）、N_delay（时间戳确定）、enc_bias（用户确认），仅辨识 Ia, d, τ_f 是信息量与模型复杂度之间的最优平衡。

### 2. 为什么仅用位置损失

无负载时电机运动极小（约 0.0086 rad），速度方差仅约 0.01。开启速度损失后，速度 MSE 被其方差归一化放大约 2500 万倍，完全淹没位置损失梯度，导致 CMA-ES 无法辨识 d 和 τ_f。删除速度损失后，仅用归一化位置 MSE 可以有效辨识。

### 3. 为什么用 CMA-ES 而不是梯度下降

- 损失函数不可微（对齐搜索、最小化操作）
- 参数空间非凸，存在多个局部最优
- 3 维参数空间，CMA-ES 的协方差自适应机制效率高
- GPU 并行 4096 个候选解，消除每次迭代的 CPU-GPU 往返开销
