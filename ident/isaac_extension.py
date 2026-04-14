"""
===================================================================
  Isaac Sim 扩展 Launcher — isaac_extension.py
===================================================================
  功能：
    1. 作为 Isaac Sim Omniverse 扩展运行（$ISAAC_SIM/python.sh）
    2. 提供 4096 个并行物理环境的 USD Stage 初始化
    3. 将 URDF 加载到物理引擎（PhysX），禁用摩擦/阻尼
    4. 通过 ROS2 主题或 Direct API 将电流指令发送给物理引擎
    5. 将物理引擎的状态（位置/速度）传回 GPU 仿真器

  使用方法（在 Isaac Sim 环境中）：
    $ cd $ISAAC_SIM
    $ ./python.sh your/path/to/isaac_extension.py

  或在 Omniverse Code 中作为 Extension 加载：
    将此文件放入 ~/.local/share/ov/pkg/.../exts/ 目录

  依赖：
    - carb, omni, omni.physx, omni.graph, pxr
    - Isaac Sim 或 Omniverse Kit SDK

  重要配置：
    - physics_dt = 1/500 s (与实测采样率对齐)
    - 重力 = (0,0,0)（关节垂直放置，电机自重平衡）
    - 关节 friction = 0, damping = 0
    - num_envs = 4096
===================================================================
"""

import os
import sys
import numpy as np
from typing import Optional

# ═══════════════════════════════════════════════════════════════
#                     Isaac Sim 环境检测
# ═══════════════════════════════════════════════════════════════

def is_isaac_sim_available() -> bool:
    """检测 Isaac Sim 环境是否可用。"""
    try:
        import carb
        import omni
        return True
    except ImportError:
        return False


# ═══════════════════════════════════════════════════════════════
#           Isaac Sim 并行物理仿真扩展（Extension）
# ═══════════════════════════════════════════════════════════════

class IsaacSimExtension:
    """
    Isaac Sim Omniverse 扩展：并行单关节电机物理仿真。

    功能：
      1. 从 URDF 加载机器人模型
      2. 创建 4096 个并行克隆（Instanciate）
      3. 配置 PhysX：重力=0，关节摩擦/阻尼=0
      4. 提供 step() 方法执行物理仿真
      5. 提供 set_current() / get_state() 与外部 GPU 仿真器对接

    注意：
      此扩展运行在 Isaac Sim 主循环中，通过 carb 事件系统驱动。
      GPU 物理仿真器（simulate.py）可作为快速替代，在无 Isaac Sim 时使用。
    """

    # ─────────────────────────────────────────────────────────
    def __init__(
        self,
        urdf_path: str,
        num_envs: int = 4096,
        physics_dt: float = 1 / 500.0,
        device: str = "cuda",
    ):
        """
        Parameters
        ----------
        urdf_path   : str    URDF 文件路径
        num_envs    : int    并行环境数量（克隆数）
        physics_dt  : float  物理步长（默认 2 ms = 500 Hz）
        device      : str    GPU 设备
        """
        if not is_isaac_sim_available():
            raise RuntimeError(
                "Isaac Sim 环境不可用！\n"
                "请使用 GPU 仿真器（simulate.py）替代，\n"
                "或在 Isaac Sim 环境中运行：\n"
                "  $ ./python.sh isaac_extension.py"
            )

        self.urdf_path   = urdf_path
        self.num_envs    = num_envs
        self.physics_dt  = physics_dt
        self.device      = device
        self._stage      = None
        self._physics_scene = None
        self._robot_prims: list = []
        self._joint_paths: list = []
        self._initialized = False

    # ─────────────────────────────────────────────────────────
    def on_startup(self, ext_id: str):
        """
        Omniverse 扩展启动回调。
        由 Kit 框架自动调用。
        """
        import carb
        from pxr import Usd, UsdPhysics, PhysxSchema, Gf, UsdGeom
        import omni.physx as _physx

        carb.log_info(f"[IsaacSimExtension] 启动, ext_id={ext_id}")
        carb.log_info(f"  URDF: {self.urdf_path}")
        carb.log_info(f"  环境数: {self.num_envs}")
        carb.log_info(f"  物理步长: {self.physics_dt} s")

        # ── 创建 USD Stage ──────────────────────────────────
        self._stage = Usd.Stage.CreateNew("/tmp/isaac_sim_stage.usd")

        # ── 配置物理场景 ─────────────────────────────────────
        self._setup_physics_scene()

        # ── 加载 URDF ────────────────────────────────────────
        self._load_urdf()

        # ── 创建并行克隆 ──────────────────────────────────────
        self._create_envs()

        # ── 保存 Stage ───────────────────────────────────────
        stage_path = "/tmp/isaac_sim_stage.usd"
        self._stage.Save()
        carb.log_info(f"  Stage 已保存: {stage_path}")

        self._initialized = True
        carb.log_info("[IsaacSimExtension] 初始化完成！")

    # ─────────────────────────────────────────────────────────
    def _setup_physics_scene(self):
        """配置 PhysX 物理场景：重力=0，步长=2ms。"""
        from pxr import Usd, UsdGeom, Gf, Sdf
        import carb
        from pxr import UsdPhysics, PhysxSchema, Gf
        import omni.physx

        # 创建物理场景
        scene = UsdPhysics.Scene.Define(self._stage, "/World/PhysicsScene")
        self._physics_scene = scene

        # 禁用重力（关节垂直放置）
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0, 0, 0))
        scene.CreateGravityMagnitudeAttr().Set(0.0)

        # 物理步长（500 Hz）
        if scene.GetPrim().HasAttribute("physxScene:physics:dt"):
            scene.GetPrim().GetAttribute("physxScene:physics:dt").Set(self.physics_dt)
        if scene.GetPrim().HasAttribute("physxScene:substeps"):
            scene.GetPrim().GetAttribute("physxScene:substeps").Set(1)

        # 启用 GPU 加速 PhysX
        scene.GetPrim().CreateAttribute("physxScene:enableGPUDynamics", True)

        carb.log_info(
            f"  物理场景: 重力=(0,0,0), dt={self.physics_dt}s, GPU Dynamics=True"
        )

    # ─────────────────────────────────────────────────────────
    def _load_urdf(self):
        """通过 URDF Importer 加载机器人模型。"""
        import carb
        from pxr import Usd, UsdGeom, UsdPhysics

        try:
            from omni.kit.urdf import URDFImporter
            urdf_importer = URDFImporter(self.urdf_path)
        except Exception:
            carb.log_warn("  URDF Importer 不可用，跳过 URDF 加载")
            return

        import_args_list = [
            "--import-timeout", "10000",
            "--normalize-rotation",
            "--import-scale", "1.0",
            "--create-world",
            "--default-state", "default",
        ]

        try:
            result = urdf_importer.import_urdf(
                self.urdf_path,
                "/World/Robot",
                import_args_list,
            )
            if result:
                success, prim = (result[0], result[1]) if isinstance(result, tuple) else (True, result)
                if success and prim:
                    self._robot_prims.append(prim)
                    carb.log_info(f"  URDF 已加载: /World/Robot")
        except Exception as e:
            carb.log_warn(f"  URDF 加载异常: {e}")

        # ── 禁用关节摩擦和阻尼 ────────────────────────────────
        self._disable_joint_damping()

    # ─────────────────────────────────────────────────────────
    def _disable_joint_damping(self):
        """将所有关节的 friction 和 damping 设为 0。"""
        import carb
        from pxr import Usd, UsdPhysics, PhysxSchema

        stage = self._stage
        joint_prims = [
            p for p in stage.TraverseAll()
            if p.IsA(UsdPhysics.RevoluteJoint)
            or p.IsA(UsdPhysics.PrismaticJoint)
            or p.IsA(UsdPhysics.Joint)
        ]

        disabled = 0
        for joint in joint_prims:
            joint_path = joint.GetPath().pathString

            # 阻尼 = 0
            if joint.HasAttribute("physics:damping"):
                joint.GetAttribute("physics:damping").Set(0.0)

            # 摩擦 = 0
            if joint.HasAttribute("physics:friction"):
                joint.GetAttribute("physics:friction").Set(0.0)

            # PhysX 额外属性
            if joint.HasAttribute("physxJoint:angularDrive:damping"):
                joint.GetAttribute("physxJoint:angularDrive:damping").Set(0.0)
            if joint.HasAttribute("physxJoint:angularDrive:stiffness"):
                # 保持 stiffness 用于控制，但不施加摩擦
                pass

            self._joint_paths.append(joint_path)
            disabled += 1

        carb.log_info(f"  已禁用 {disabled} 个关节的摩擦和阻尼")

    # ─────────────────────────────────────────────────────────
    def _create_envs(self):
        """
        创建 4096 个并行克隆（Instanced Prim）。
        每个克隆拥有独立的变换矩阵，实现空间隔离。
        """
        import carb
        from pxr import Usd, UsdGeom, Gf

        stage = self._stage

        # 基础机器人路径
        robot_path = "/World/Robot"
        robot_prim = stage.GetPrimAtPath(robot_path)
        if not robot_prim.IsValid():
            raise RuntimeError(f"机器人路径无效: {robot_path}")

        # 创建 Instanceable 原语
        UsdGeom.PrimvarsAPI(robot_prim).CreateInstanceablePrimvar(
            "instanceable", SdfValueTypeNames.Bool
        ).Set(False)   # 非模板实例（每个独立）

        # 创建网格偏移（用于区分环境，视觉辅助）
        spacing = 0.5   # 相邻环境间隔 0.5 m
        disabled_count = 0

        for i in range(self.num_envs):
            row = i % 64        # 每行 64 个
            col = i // 64

            x = row * spacing
            z = col * spacing   # z 轴堆叠（关节垂直放置）

            env_path = f"/World/Envs/Env_{i:04d}"
            env_prim = stage.DefinePrim(env_path, "Scope")

            # 克隆机器人
            ref_path = f"{env_path}/Robot"
            ref_prim = stage.DefinePrim(ref_path, "Xform")
            ref_prim.GetReferences().AddReference(robot_prim.GetPath())

            # 设置位置（仅视觉分离，不影响物理）
            xform = UsdGeom.Xformable(ref_prim)
            xform.AddTranslateOp().Set(Gf.Vec3d(x, 0, z))

            if i % 500 == 0:
                carb.log_info(f"  已创建 {i}/{self.num_envs} 个克隆")

        carb.log_info(f"  已创建 {self.num_envs} 个并行环境克隆")

    # ─────────────────────────────────────────────────────────
    def on_shutdown(self):
        """扩展关闭回调。"""
        import carb
        carb.log_info("[IsaacSimExtension] 关闭")
        self._stage = None
        self._physics_scene = None
        self._initialized = False

    # ─────────────────────────────────────────────────────────
    def step(self, currents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        执行一步物理仿真。

        Parameters
        ----------
        currents : (num_envs,)  每个环境的电流指令（A）

        Returns
        -------
        positions : (num_envs,)  关节位置（rad）
        velocities: (num_envs,)  关节速度（rad/s）
        """
        if not self._initialized:
            raise RuntimeError("扩展未初始化！")

        # ── 应用电流指令为力矩 ────────────────────────────────
        # 由于 URDF 中无电流-力矩映射，手动力矩施加：
        #   τ = Kt * I  （由外部 GPU 仿真器计算，这里仅接受力矩值）
        self._apply_joint_efforts(currents)

        # ── 触发 PhysX 仿真一步 ──────────────────────────────
        import omni.physx
        omni.physx.get_physx_interface().simulate(self.physics_dt)
        omni.physx.get_physx_interface().fetch_results()

        # ── 读取关节状态 ──────────────────────────────────────
        positions, velocities = self._read_joint_states()
        return positions, velocities

    # ─────────────────────────────────────────────────────────
    def _apply_joint_efforts(self, efforts: np.ndarray):
        """
        将 effort（力矩）施加到每个环境的关节上。
        注意：这里需要读取 GPU 仿真器计算的 effort，
        因为电流→力矩映射 (Kt, d, τ_f) 在 GPU 仿真器中。
        """
        from pxr import UsdPhysics, PhysxSchema

        for i, effort in enumerate(efforts):
            for jpath in self._joint_paths:
                prim = self._stage.GetPrimAtPath(f"/World/Envs/Env_{i:04d}/{jpath}")
                if prim.IsValid():
                    if prim.HasAttribute("physics:effort"):
                        prim.GetAttribute("physics:effort").Set(float(effort))

    # ─────────────────────────────────────────────────────────
    def _read_joint_states(self) -> tuple[np.ndarray, np.ndarray]:
        """读取所有环境的关节位置和速度。"""
        import carb
        from pxr import UsdPhysics

        positions  = np.zeros(self.num_envs, dtype=np.float32)
        velocities = np.zeros(self.num_envs, dtype=np.float32)

        for i in range(self.num_envs):
            try:
                prim = self._stage.GetPrimAtPath(
                    f"/World/Envs/Env_{i:04d}/{self._joint_paths[0]}"
                )
                if prim.IsValid():
                    pos_attr = prim.GetAttribute("physics:position")
                    vel_attr = prim.GetAttribute("physics:velocity")
                    if pos_attr.HasValue():
                        positions[i]  = pos_attr.Get()
                    if vel_attr.HasValue():
                        velocities[i] = vel_attr.Get()
            except Exception as e:
                carb.log_warn(f"  读取 Env_{i} 失败: {e}")

        return positions, velocities


# ═══════════════════════════════════════════════════════════════
#           GPU 物理仿真器 — Isaac Sim 等效实现
# ═══════════════════════════════════════════════════════════════
#  当 Isaac Sim 不可用时，使用此备选实现（已在 simulate.py 中完成）
#  此处仅提供接口兼容层

class IsaacSimGPUBridge:
    """
    GPU 物理仿真器接口（Isaac Sim 兼容模式）。

    当 Isaac Sim 不可用时，自动回退到 PyTorch GPU 仿真器。
    提供与 IsaacSimExtension 相同的 API。
    """

    def __init__(self, data_len: int, num_envs: int = 4096, device: str = "cuda"):
        self._data_len = data_len
        self._num_envs = num_envs
        self._device   = device
        self._initialized = False

        if is_isaac_sim_available():
            carb.log_warn("Isaac Sim 可用，建议使用 isaac_extension.py")
        else:
            from simulate import ParallelMotorSimulator
            self._simulator = ParallelMotorSimulator(
                num_envs=num_envs,
                data_len=data_len,
                device=device,
            )
            self._simulator = self._simulator.cuda() if device == "cuda" else self._simulator
            self._initialized = True

    def set_current(self, currents: np.ndarray):
        """设置电流指令（当前步）。"""
        self._currents = currents

    def step(self) -> tuple[np.ndarray, np.ndarray]:
        """执行一步，返回 (positions, velocities)。"""
        raise NotImplementedError("使用 simulate.py 的 forward() 方法替代")

    def reset(self):
        """重置仿真器。"""
        if hasattr(self, "_simulator"):
            self._simulator.reset_buffers()


# ═══════════════════════════════════════════════════════════════
#                     Isaac Sim Extension 注册
# ═══════════════════════════════════════════════════════════════

# 以下代码用于在 Isaac Sim 环境中直接运行
# Omniverse Kit 会自动调用 on_startup() / on_shutdown()

# __all__ = ["IsaacSimExtension", "IsaacSimGPUBridge"]

# if __name__ == "__main__":
#     import argparse
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--urdf",  required=True, help="URDF 文件路径")
#     parser.add_argument("--envs",  type=int, default=4096, help="并行环境数")
#     parser.add_argument("--dt",    type=float, default=1/500, help="物理步长 (s)")
#     args = parser.parse_args()
#
#     ext = IsaacSimExtension(
#         urdf_path=args.urdf,
#         num_envs=args.envs,
#         physics_dt=args.dt,
#     )
#     ext.on_startup(ext_id="motor_ident")
#     print("Isaac Sim 扩展已启动！")
