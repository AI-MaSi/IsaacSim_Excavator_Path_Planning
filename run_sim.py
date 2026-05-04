import argparse
import logging
import math
import os
import time
import sys
from typing import List, Optional, Tuple

import csv

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)

from isaaclab.app import AppLauncher


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Path planning pathing demo")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
    parser.add_argument(
        "--algorithm",
        type=str,
        default="a_star",
        choices=[
            "a_star",
            "rrt",
            "rrt_star",
            "prm",
            "a_star_plane",
            "rrt_plane",
            "rrt_star_plane",
            "prm_plane",
        ],
        help="Path planning algorithm to use.",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug mode with verbose logging")
    parser.add_argument("--draw", action="store_true", help="Draw the full planned path")
    parser.add_argument("--log", action="store_true", help="Enable trajectory CSV/metrics logging")
    parser.add_argument("--debug-planning", action="store_true", help="Enable verbose path planning algorithm output")
    parser.add_argument("--pause-on-goal", action="store_true", help="Pause simulation when goal is reached for inspection")
    # Overrides pathing_config parameters for quick experimentation without modifying the config file directly
    parser.add_argument("--safety-margin", type=float, default=None,
                        help="Safety margin value")
    parser.add_argument("--speed", type=float, default=None,
                        help="Speed of the end effector in m/s")
    parser.add_argument("--grid-resolution", type=float, default=None,
                        help="Grid resolution for A* planner")
    parser.add_argument("--num-trajectories", type=int, default=None,
                        help="Termination after N logged trajectories (not counting move to the first target from initial pose)")
    parser.add_argument("--log-dir", type=str, default=None,
                        help="Override log output directory")
    parser.add_argument("--point-b-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Position of point B (outside the box) in world coordinates")
    parser.add_argument("--point-set-name", type=str, default=None, 
                        help="Optional label for point B configuration")

    AppLauncher.add_app_launcher_args(parser)
    return parser


def _parse_args() -> argparse.Namespace:
    args = _build_arg_parser().parse_args()
    args.device = "cpu"
    return args


def _configure_logging(args: argparse.Namespace) -> None:
    if args.debug:
        logging.basicConfig(level=logging.DEBUG, format='[%(levelname)s] %(message)s')
        logger.setLevel(logging.DEBUG)
        logging.getLogger("pathing.path_planning_algorithms").setLevel(logging.DEBUG)
        return
    if args.debug_planning:
        logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
        logger.setLevel(logging.INFO)
        logging.getLogger("pathing.path_planning_algorithms").setLevel(logging.DEBUG)
        return
    logging.basicConfig(level=logging.WARNING, format='[%(levelname)s] %(message)s')
    logger.setLevel(logging.INFO)


args_cli = _parse_args()
_configure_logging(args_cli)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


if not args_cli.headless:
    import isaacsim.util.debug_draw._debug_draw as omni_debug_draw
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import (
    subtract_frame_transforms,
    compute_pose_error,
    matrix_from_quat,
    quat_inv,
    quat_from_euler_xyz,
    combine_frame_transforms,
)
from pathing.path_planning_algorithms import (
    ObstacleChecker,
    AStarParams,
    RRTParams,
    RRTStarParams,
    PRMParams,
    PathPlanningError,
    NoPathFoundError,
    CollisionError,
    TimeoutError as PathTimeoutError,
)
from pathing.normalized_planners import (
    NormalizerParams,
    plan_to_target,
)
from pathing.path_utils import (
    calculate_path_length,
    precompute_cumulative_distances,
    interpolate_at_s,
    make_obstacle_data,
)
from configuration_files.pathing_config import (
    EnvironmentConfig,
    DEFAULT_ENV_CONFIG,
    DEFAULT_CONFIG,
)


def load_control_config(config_path: str = None) -> dict:
    """Load control configuration from YAML file (matches IRL 1:1)."""
    if config_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "configuration_files", "control_config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


CONTROL_CONFIG = load_control_config()

# Apply CLI overrides to config
if args_cli.safety_margin is not None:
    DEFAULT_CONFIG.safety_margin = args_cli.safety_margin
if args_cli.speed is not None:
    DEFAULT_CONFIG.speed_mps = args_cli.speed
if args_cli.grid_resolution is not None:
    DEFAULT_CONFIG.grid_resolution = args_cli.grid_resolution
if args_cli.point_b_pos is not None:
    DEFAULT_ENV_CONFIG.point_b_pos = tuple(args_cli.point_b_pos)

from sim_controllers.differential_ik_cfg import DifferentialIKControllerCfg
from sim_controllers.differential_ik import DifferentialIKController
from isaaclab_assets import MASI_PATHING_CFG as CFG  # isort:skip

# Visualization toggles
SHOW_RELATIVE_PULL_MARKER: bool = True
RELATIVE_PULL_MARKER_SCALE_M: float = 0.01
RELATIVE_PULL_MARKER_POSITION_SCALE: float = 3.0
ALGORITHM_LABELS = {
    "a_star": "A*",
    "rrt": "RRT",
    "rrt_star": "RRT*",
    "prm": "PRM",
    "a_star_plane": "A* Plane",
    "rrt_plane": "RRT Plane",
    "rrt_star_plane": "RRT* Plane",
    "prm_plane": "PRM Plane",
}


# ============================================================================
# KLT bin collision fetching (mirrors fetch_collisions.py)
# ============================================================================

def fetch_cube_collisions(klt_prim_path: str) -> list:
    """Find all Cube_* children under the KLT bin prim and return their transforms.

    Each returned dict has:
        - name  : prim name (e.g. "Cube_009")
        - pos   : world-space position  [x, y, z]
        - rot   : world-space quaternion [w, x, y, z]
        - scale : world-space scale      [sx, sy, sz]

    Args:
        klt_prim_path: Concrete USD prim path to the spawned KLT bin root
                       (e.g. "/World/envs/env_0/KLT_Bin").
    """
    stage = sim_utils.get_current_stage()

    cube_prims = sim_utils.get_all_matching_child_prims(
        prim_path=klt_prim_path,
        predicate=lambda p: p.GetName().startswith("Cube"),
        stage=stage,
    )

    results = []
    for prim in cube_prims:
        pos, rot = sim_utils.resolve_prim_pose(prim)
        scale = sim_utils.resolve_prim_scale(prim)
        results.append({
            "name":  prim.GetName(),
            "pos":   list(pos),
            "rot":   list(rot),
            "scale": list(scale),
        })
    return results


# ============================================================================
# Scene configuration
# ============================================================================

@configclass
class PathPlanningSceneCfg(InteractiveSceneCfg):
    """Configuration for the path planning scene."""

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    robot = CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
    )

    klt_bin = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/KLT_Bin",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/KLT_Bin/small_KLT.usd",
            scale=(1.4, 1.4, 1.4),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                kinematic_enabled=True,  # Fixed to world
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=DEFAULT_ENV_CONFIG.klt_bin_pos,
            rot=DEFAULT_ENV_CONFIG.klt_bin_rot,  # [w, x, y, z] identity = no rotation
        ),
    )


# ============================================================================
# Main environment class
# ============================================================================

class PathPlanningEnvironment:
    """Main class for path planning with obstacle avoidance."""

    def _as_device_tensor(self, data, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.as_tensor(data, device=self.sim.device, dtype=dtype)

    def __init__(self, sim: sim_utils.SimulationContext, scene: InteractiveScene,
                 enable_logging: bool = True, headless: bool = False):
        self.sim = sim
        self.scene = scene
        self.enable_logging = enable_logging
        self.headless = headless
        self.robot = scene["robot"]
        self.obstacle_data = []

        self.path_config = DEFAULT_CONFIG
        self.env_config = DEFAULT_ENV_CONFIG
        
        # PD gains for approximate torque reconstruction (from MASI_PATHING_CFG)
        self._pd_stiffness = torch.tensor([600.0, 600.0, 600.0, 600.0], device=sim.device)
        self._pd_damping   = torch.tensor([40.0, 40.0, 40.0, 40.0],   device=sim.device)
        self._sim_dt       = 1.0 / DEFAULT_CONFIG.update_frequency  # 0.01s

        if not self.headless:
            self._init_markers()

        self._init_ik_controller()

        self.robot_entity_cfg = SceneEntityCfg(
            "robot",
            joint_names=["revolute_cabin", "revolute_lift", "revolute_tilt", "revolute_scoop"],
            body_names=["ee"]
        )
        self.robot_entity_cfg.resolve(scene)

        if self.robot.is_fixed_base:
            self.ee_jacobi_idx = self.robot_entity_cfg.body_ids[0] - 1
        else:
            self.ee_jacobi_idx = self.robot_entity_cfg.body_ids[0]

        self.final_target_pos = torch.zeros(scene.num_envs, 3, device=self.sim.device)
        self.final_target_quat = torch.zeros(scene.num_envs, 4, device=self.sim.device)
        self.final_target_quat[:, 0] = 1.0

        self.current_waypoint_pos = torch.zeros(scene.num_envs, 3, device=self.sim.device)
        self.current_waypoint_quat = torch.zeros(scene.num_envs, 4, device=self.sim.device)
        self.current_waypoint_quat[:, 0] = 1.0

        self.interpolated_trajectory: Optional[torch.Tensor] = None
        self.trajectory_start_time = None
        self.trajectory_total_time = None

        self.current_waypoint_index = 0
        self.current_progress = 0.0

        self.trajectory_log = []
        self.execution_start_time = None
        self.calculation_time = 0.0
        self.execution_time = 0.0
        self.total_distance_planned = 0.0
        self.total_distance_executed = 0.0
        self.max_tracking_error = 0.0
        self.avg_tracking_error = 0.0
        self.at_threshold_time = None
        self.trajectory_counter = 0
        self.trajectory_waypoints = 0
        self.simulation_steps_logged = 0
        
        # Effort/energy accumulators (reset per trajectory)
        self.cumulative_abs_torque = 0.0      # Σ|τ_j|·dt  (N·m·s)
        self.cumulative_mechanical_work = 0.0 # Σ|τ_j·ω_j|·dt  (J)
        self.cumulative_joint_velocity = 0.0  # Σ|ω_j|·dt  (rad)
        self.cumulative_joint_accel = 0.0     # Σ|α_j|·dt  (rad/s)
        self.peak_torque = 0.0                # max|τ_j|   (N·m)
        
        # IK diagnostics accumulators (reset per trajectory)
        self.sum_condition_number = 0.0
        self.max_condition_number = 0.0
        self.sum_yoshikawa_index = 0.0
        self.min_yoshikawa_index = float('inf')
        self.ik_diagnostic_steps = 0
        
        logger.debug("Path planner initialized")

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def init_logging(self, algorithm_name: str, base_log_dir: str = "logs"):
        """Initialize logging directories and files."""
        if not self.enable_logging:
            return
        os.makedirs(base_log_dir, exist_ok=True)
        algo_folders = [f for f in os.listdir(base_log_dir) if f.startswith(f"{algorithm_name}_sim_")]
        if algo_folders:
            existing_nums = [int(f.split("_")[2]) for f in algo_folders
                             if len(f.split("_")) > 2 and f.split("_")[2].isdigit()]
            folder_num = max(existing_nums) + 1 if existing_nums else 1
        else:
            folder_num = 1
        self.log_dir = os.path.join(base_log_dir, f"{algorithm_name}_sim_{folder_num}")
        os.makedirs(self.log_dir, exist_ok=True)
        print(f"[INFO] Logging to: {self.log_dir}")

    def start_trajectory_tracking(self):
        """Start tracking a new trajectory execution."""
        self.trajectory_log.clear()
        self.execution_start_time = time.time()
        self.max_tracking_error = 0.0
        self.total_distance_executed = 0.0
        self.at_threshold_time = None
        self.prev_ee_pos = None
        self.trajectory_time_complete = False
        
        self.cumulative_abs_torque = 0.0
        self.cumulative_mechanical_work = 0.0
        self.cumulative_joint_velocity = 0.0
        self.cumulative_joint_accel = 0.0
        self.peak_torque = 0.0
        
        self.sum_condition_number = 0.0
        self.max_condition_number = 0.0
        self.sum_yoshikawa_index = 0.0
        self.min_yoshikawa_index = float('inf')
        self.ik_diagnostic_steps = 0
        
        if hasattr(self, '_execution_complete_logged'):
            delattr(self, '_execution_complete_logged')

    def log_trajectory_step(self, planned_pos: torch.Tensor, actual_pos: torch.Tensor,
                            planned_quat: torch.Tensor, actual_quat: torch.Tensor,
                            joint_angles: torch.Tensor, joint_vel: torch.Tensor, joint_acc: torch.Tensor,
                            joint_pos_des: torch.Tensor):
        
        """Log a single step of trajectory execution."""
        if not self.enable_logging:
            return
        planned_pos_np  = planned_pos.cpu().numpy()
        actual_pos_np   = actual_pos.cpu().numpy()
        planned_quat_np = planned_quat.cpu().numpy()
        actual_quat_np  = actual_quat.cpu().numpy()
        joint_angles_np = joint_angles.cpu().numpy()
        joint_vel_np    = joint_vel.cpu().numpy()
        joint_acc_np    = joint_acc.cpu().numpy()
        joint_pos_des_np = joint_pos_des.cpu().numpy()
        
        # IK diagnostics from controller (updated each compute() call)
        cond_num = float(self.diff_ik_controller.ik_condition_number[0].item())
        yoshikawa = float(self.diff_ik_controller.ik_yoshikawa_index[0].item())
        sv = self.diff_ik_controller.ik_singular_values[0].cpu().numpy()
        
        self.trajectory_log.append([
            float(planned_pos_np[0]),  float(planned_pos_np[1]),  float(planned_pos_np[2]),
            float(actual_pos_np[0]),   float(actual_pos_np[1]),   float(actual_pos_np[2]),
            float(planned_quat_np[0]), float(planned_quat_np[1]), float(planned_quat_np[2]), float(planned_quat_np[3]),
            float(actual_quat_np[0]),  float(actual_quat_np[1]),  float(actual_quat_np[2]),  float(actual_quat_np[3]),
            float(joint_angles_np[0]), float(joint_angles_np[1]), float(joint_angles_np[2]), float(joint_angles_np[3]),
            float(joint_vel_np[0]), float(joint_vel_np[1]), float(joint_vel_np[2]), float(joint_vel_np[3]),
            float(joint_acc_np[0]), float(joint_acc_np[1]), float(joint_acc_np[2]), float(joint_acc_np[3]),
            float(joint_pos_des_np[0]), float(joint_pos_des_np[1]), float(joint_pos_des_np[2]), float(joint_pos_des_np[3]),
            float(cond_num), float(yoshikawa), float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3]),
            int(self.current_waypoint_index),
            float(self.current_progress),
        ])

        error = torch.norm(planned_pos - actual_pos).item()
        self.max_tracking_error = max(self.max_tracking_error, error)

        if self.prev_ee_pos is not None:
            self.total_distance_executed += torch.norm(actual_pos - self.prev_ee_pos).item()
        self.prev_ee_pos = actual_pos.clone()
        
        # Approximate PD torque: τ = k_p · (q_des - q) - k_d · q̇
        tau_approx = (self._pd_stiffness * (joint_pos_des - joint_angles) 
                    - self._pd_damping * joint_vel)

        dt = self._sim_dt
        tau_np = tau_approx.cpu().numpy()
        vel_np = joint_vel.cpu().numpy()
        acc_np = joint_acc.cpu().numpy()

        # Accumulate effort metrics
        self.cumulative_abs_torque      += float(np.sum(np.abs(tau_np))) * dt
        self.cumulative_mechanical_work += float(np.sum(np.abs(tau_np * vel_np))) * dt
        self.cumulative_joint_velocity  += float(np.sum(np.abs(vel_np))) * dt
        self.cumulative_joint_accel     += float(np.sum(np.abs(acc_np))) * dt
        self.peak_torque = max(self.peak_torque, float(np.max(np.abs(tau_np))))

        self.sum_condition_number += cond_num
        self.max_condition_number = max(self.max_condition_number, cond_num)
        self.sum_yoshikawa_index += yoshikawa
        self.min_yoshikawa_index = min(self.min_yoshikawa_index, yoshikawa)
        self.ik_diagnostic_steps += 1

    def save_trajectory_log(self, algorithm_name: str):
        """Save trajectory log to CSV file."""
        if not self.enable_logging or not self.trajectory_log:
            return

        self.trajectory_counter += 1
        self.execution_time = time.time() - self.execution_start_time
        self.simulation_steps_logged = len(self.trajectory_log)

        errors = [np.linalg.norm(np.array(log[3:6]) - np.array(log[0:3])) for log in self.trajectory_log]
        self.avg_tracking_error = np.mean(errors) if errors else 0.0

        columns = ['x_g', 'y_g', 'z_g', 'x_e', 'y_e', 'z_e',
                   'quat_g_w', 'quat_g_x', 'quat_g_y', 'quat_g_z',
                   'quat_e_w', 'quat_e_x', 'quat_e_y', 'quat_e_z',
                   'joint_1', 'joint_2', 'joint_3', 'joint_4',
                   'vel_1', 'vel_2', 'vel_3', 'vel_4',
                   'acc_1', 'acc_2', 'acc_3', 'acc_4',
                   'pos_des_1', 'pos_des_2', 'pos_des_3', 'pos_des_4',
                   'condition_number', 'yoshikawa_index',
                   'sv_1', 'sv_2', 'sv_3', 'sv_4',
                   'waypoint_idx', 'progress']
        
        csv_path = os.path.join(self.log_dir, f"{algorithm_name}_{self.trajectory_counter}_sim.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(self.trajectory_log)

        at_threshold_time_s = None
        if self.at_threshold_time is not None:
            at_threshold_time_s = self.at_threshold_time - self.execution_start_time - self.calculation_time

        real_execution_time = self.execution_time - self.calculation_time
        sim_hz = (self.simulation_steps_logged / real_execution_time) if real_execution_time > 0 else None

        metrics = {
            'trajectory_id':          self.trajectory_counter,
            'algorithm':              algorithm_name,
            'data_source':            'simulation',
            'calculation_time_s':     self.calculation_time,
            'execution_time_s':       real_execution_time,
            'at_threshold_time_s':    at_threshold_time_s,
            'trajectory_waypoints':   self.trajectory_waypoints,
            'simulation_steps':       self.simulation_steps_logged,
            'sim_hz':                 sim_hz,
            'planned_distance_m':     self.total_distance_planned,
            'executed_distance_m':    self.total_distance_executed,
            'max_tracking_error_m':   self.max_tracking_error,
            'avg_tracking_error_m':   self.avg_tracking_error,
            'efficiency_ratio':       (self.total_distance_executed / self.total_distance_planned
                                       if self.total_distance_planned > 0 else 0),
            'relative_pos_gain':      None,
            'relative_rot_gain':      None,
            'ik_velocity_mode':       None,
            'ik_velocity_error_gain': None,
            'ik_use_rotational_velocity': None,
            'timestamp':              time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        metrics['speed_mps']                   = self.path_config.speed_mps
        metrics['dt']                          = self.path_config.dt
        metrics['update_frequency']            = self.path_config.update_frequency
        metrics['grid_resolution']             = self.path_config.grid_resolution
        metrics['safety_margin']               = self.path_config.safety_margin
        metrics['use_3d']                      = self.path_config.use_3d
        metrics['final_target_tolerance']      = self.path_config.final_target_tolerance
        metrics['orientation_tolerance']       = self.path_config.orientation_tolerance
        metrics['ik_velocity_mode']            = self.ik_config.get('velocity_mode', None)
        metrics['ik_velocity_error_gain']      = self.ik_config.get('velocity_error_gain', None)
        metrics['ik_use_rotational_velocity']  = self.ik_config.get('use_rotational_velocity', None)
        metrics['ik_method']                   = self.ik_config.get('method', None)
        metrics['ik_command_type']             = self.ik_config.get('command_type', None)
        metrics['ik_use_relative_mode']        = self.ik_config.get('use_relative_mode', None)
        if self.ik_config.get('use_relative_mode', False):
            metrics['relative_pos_gain'] = self.ik_config.get('relative_pos_gain', None)
            metrics['relative_rot_gain'] = self.ik_config.get('relative_rot_gain', None)

        # KLT bin spawn configuration
        metrics['klt_bin_pos_x'] = self.env_config.klt_bin_pos[0]
        metrics['klt_bin_pos_y'] = self.env_config.klt_bin_pos[1]
        metrics['klt_bin_pos_z'] = self.env_config.klt_bin_pos[2]
        metrics['klt_bin_rot_w'] = self.env_config.klt_bin_rot[0]
        metrics['klt_bin_rot_x'] = self.env_config.klt_bin_rot[1]
        metrics['klt_bin_rot_y'] = self.env_config.klt_bin_rot[2]
        metrics['klt_bin_rot_z'] = self.env_config.klt_bin_rot[3]
        # Number of collision cubes actually fetched and registered
        metrics['klt_obstacle_cubes'] = len(self.obstacle_data)

        # Start and Goal points
        ## inside the box point A
        metrics['point_a_pos_x'] = self.env_config.point_a_pos[0]
        metrics['point_a_pos_y'] = self.env_config.point_a_pos[1] 
        metrics['point_a_pos_z'] = self.env_config.point_a_pos[2]
        metrics['point_a_rotation_deg'] = self.env_config.point_a_rotation_deg

        ## outside the box point B
        metrics['point_b_pos_x'] = self.env_config.point_b_pos[0]
        metrics['point_b_pos_y'] = self.env_config.point_b_pos[1]
        metrics['point_b_pos_z'] = self.env_config.point_b_pos[2]
        metrics['point_b_rotation_deg'] = self.env_config.point_b_rotation_deg

        ## point B name for easiness (B0, B1, B2 etc.)
        metrics['point_set_name'] = args_cli.point_set_name
        
        # Effort / energy metrics
        metrics['cumulative_abs_torque_Nms']     = self.cumulative_abs_torque
        metrics['cumulative_mech_work_J']        = self.cumulative_mechanical_work
        metrics['cumulative_joint_velocity_rad'] = self.cumulative_joint_velocity
        metrics['cumulative_joint_accel_rads']   = self.cumulative_joint_accel
        metrics['peak_torque_Nm']                = self.peak_torque
        
        # IK diagnostic summary metrics
        n = max(self.ik_diagnostic_steps, 1)
        metrics['avg_condition_number']  = self.sum_condition_number / n
        metrics['max_condition_number']  = self.max_condition_number
        metrics['avg_yoshikawa_index']   = self.sum_yoshikawa_index / n
        metrics['min_yoshikawa_index']   = self.min_yoshikawa_index if self.min_yoshikawa_index != float('inf') else 0.0

        metrics_path = os.path.join(self.log_dir, "metrics.csv")
        file_exists = os.path.exists(metrics_path)
        with open(metrics_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=metrics.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(metrics)

        logger.info(f"Saved trajectory {self.trajectory_counter} to {csv_path}")
        logger.info(f"Calculation time: {self.calculation_time:.2f}s, "
                    f"Execution time: {real_execution_time:.2f}s, "
                    f"Avg Error: {self.avg_tracking_error:.4f}m")

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _print_robot_info(self):
        print("\n[INFO]: Robot Configuration:")
        print("-" * 30)
        print(f"  Bodies: {len(self.robot.data.body_names)} total")
        print(f"  Joints: {len(self.robot.data.joint_names)} total")
        print(f"  EE Jacobian Index: {self.ee_jacobi_idx}")
        print("-" * 30 + "\n")

    def _init_markers(self):
        frame_marker_cfg = FRAME_MARKER_CFG.copy()
        frame_marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
        self.ee_marker = VisualizationMarkers(frame_marker_cfg.replace(prim_path="/Visuals/ee_current"))
        self.draw_interface = omni_debug_draw.acquire_debug_draw_interface()

        goal_frame_marker_cfg = FRAME_MARKER_CFG.copy()
        goal_frame_marker_cfg.markers["frame"].scale = (0.08, 0.08, 0.08)
        self.goal_marker = VisualizationMarkers(goal_frame_marker_cfg.replace(prim_path="/Visuals/ee_goal"))

        final_frame_marker_cfg = FRAME_MARKER_CFG.copy()
        final_frame_marker_cfg.markers["frame"].scale = (0.06, 0.06, 0.06)
        self.final_target_marker = VisualizationMarkers(final_frame_marker_cfg.replace(prim_path="/Visuals/ee_final_target"))

        pull_marker_cfg = FRAME_MARKER_CFG.copy()
        s = float(RELATIVE_PULL_MARKER_SCALE_M)
        pull_marker_cfg.markers["frame"].scale = (s, s, s)
        self.rel_pull_marker = VisualizationMarkers(pull_marker_cfg.replace(prim_path="/Visuals/ee_rel_pull"))

    def clear_path_draw(self):
        """Clear any debug-drawn planned path."""
        if self.headless or not hasattr(self, "draw_interface"):
            return
        self.draw_interface.clear_lines()

    def draw_path(self, path_points_world: list[tuple[float, float, float]], color=(0.1, 0.8, 1.0, 1.0), thickness: float = 3.0):
        """Draw a polyline path in world coordinates."""
        self.clear_path_draw()
        if self.headless or not hasattr(self, "draw_interface") or len(path_points_world) < 2:
            return
        starts = [list(point) for point in path_points_world[:-1]]
        ends = [list(point) for point in path_points_world[1:]]
        colors = [list(color)] * len(starts)
        thicknesses = [float(thickness)] * len(starts)
        self.draw_interface.draw_lines(starts, ends, colors, thicknesses)
    
    def _init_ik_controller(self):
        ik_cfg  = CONTROL_CONFIG.get("ik", {})
        ctrl_cfg = CONTROL_CONFIG.get("controller", {})
        self.ik_config = ik_cfg

        joint_limits = None
        joint_limits_cfg = ik_cfg.get("joint_limits_relative", [])
        if joint_limits_cfg:
            jl = []
            for limits in joint_limits_cfg:
                lo_f, hi_f = float(limits[0]), float(limits[1])
                if abs(lo_f) > math.pi or abs(hi_f) > math.pi:
                    lo_f, hi_f = math.radians(lo_f), math.radians(hi_f)
                jl.append((lo_f, hi_f))
            joint_limits = jl

        diff_ik_cfg = DifferentialIKControllerCfg(
            command_type=ik_cfg.get("command_type", "pose"),
            use_relative_mode=ik_cfg.get("use_relative_mode", True),
            ik_method=ik_cfg.get("method", "dls"),
            ik_params=ik_cfg.get("params", {}),
            ignore_axes=list(ik_cfg.get("ignore_axes", ["roll", "yaw"])),
            use_reduced_jacobian=ik_cfg.get("use_reduced_jacobian", True),
            joint_limits=joint_limits,
            velocity_mode=bool(ik_cfg.get("velocity_mode", True)),
            velocity_error_gain=float(ik_cfg.get("velocity_error_gain", 200.0)),
            use_rotational_velocity=bool(ik_cfg.get("use_rotational_velocity", True)),
            enable_velocity_limiting=ctrl_cfg.get("enable_velocity_limiting", True),
            max_joint_velocities=ctrl_cfg.get("per_joint_max_velocity", None),
            enable_adaptive_damping=ik_cfg.get("enable_adaptive_damping", True),
        )

        self.diff_ik_controller = DifferentialIKController(
            diff_ik_cfg,
            num_envs=self.scene.num_envs,
            device=self.sim.device,
        )

    # ------------------------------------------------------------------
    # KLT bin container management
    # ------------------------------------------------------------------
    # The KLT bin is declared in PathPlanningSceneCfg and spawned automatically
    # with the rest of the scene. No runtime spawning is needed here.

    def fetch_klt_obstacles(self, klt_prim_path: str):
        """Query the USD stage for Cube_* collision prims and register them with planners.

        Must be called *after* the simulator has been stepped at least once so
        that the USD transforms are fully resolved in the stage.

        Args:
            klt_prim_path: Concrete prim path to the spawned bin root, e.g.
                           "/World/envs/env_0/KLT_Bin".
        """
        cubes = fetch_cube_collisions(klt_prim_path)

        if not cubes:
            logger.warning(
                f"No Cube_* prims found under {klt_prim_path}. "
                "Planners will have no obstacle data for the KLT bin."
            )
            return

        for cube in cubes:
            self.obstacle_data.append(make_obstacle_data(cube))

        # Debug print matching fetch_collisions.py style
        print(f"\n[INFO] Fetched {len(cubes)} Cube_* collision prims from {klt_prim_path}")
        print("-" * 70)
        for c in cubes:
            p, s = c["pos"], c["scale"]
            print(
                f"  {c['name']:12s}  "
                f"pos=({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})  "
                f"scale=({s[0]:.4f}, {s[1]:.4f}, {s[2]:.4f})"
            )
        print("-" * 70)
        print(f"[INFO] Registered {len(self.obstacle_data)} obstacle cubes with path planners.\n")

        logger.debug(f"fetch_klt_obstacles: {len(self.obstacle_data)} cubes registered")

    # ------------------------------------------------------------------
    # Target management
    # ------------------------------------------------------------------

    def set_target(self, target_pos: Tuple[float, float, float],
                   target_rot: Tuple[float, float, float]):
        self.final_target_pos[:] = torch.tensor(target_pos, device=self.sim.device)

        roll_rad  = torch.tensor([math.radians(target_rot[0])], device=self.sim.device)
        pitch_rad = torch.tensor([math.radians(target_rot[1])], device=self.sim.device)
        yaw_rad   = torch.tensor([math.radians(target_rot[2])], device=self.sim.device)
        self.final_target_quat[:] = quat_from_euler_xyz(roll_rad, pitch_rad, yaw_rad).repeat(self.scene.num_envs, 1)

        ee_pose_w   = self.robot.data.body_state_w[:, self.robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        current_pos_b, current_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],   ee_pose_w[:, 3:7]
        )
        self.current_waypoint_pos[:]  = current_pos_b
        self.current_waypoint_quat[:] = current_quat_b

        logger.info(f"Target set to position: {target_pos}, rotation: {target_rot}")

    # ------------------------------------------------------------------
    # Trajectory generation
    # ------------------------------------------------------------------

    def generate_trajectory(self, target_pos: Tuple[float, float, float],
                            target_rot: Tuple[float, float, float],
                            algorithm=args_cli.algorithm):
        """Generate trajectory using standardized pathfinding algorithms."""

        calc_start_time = time.time()

        ee_pose_w   = self.robot.data.body_state_w[:, self.robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        current_pos_w = ee_pose_w[0, :3].cpu().numpy()

        target_pos_tensor = torch.tensor(target_pos, device=self.sim.device).unsqueeze(0)
        target_pos_w, _ = combine_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            target_pos_tensor,
            torch.tensor([1, 0, 0, 0], device=self.sim.device).unsqueeze(0)
        )
        target_pos_w = target_pos_w[0].cpu().numpy()

        logger.debug(f"Current EE world: {current_pos_w}")
        logger.debug(f"Target base frame: {target_pos}")
        logger.debug(f"Target world frame: {target_pos_w}")

        try:
            normalizer = NormalizerParams(
                speed_mps=self.path_config.speed_mps,
                dt=self.path_config.dt,
                return_poses=self.path_config.normalizer_return_poses,
                force_goal=self.path_config.normalizer_force_goal,
            )

            if algorithm == "a_star":
                algorithm_name = "A*"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="a_star",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    astar_params=AStarParams(),
                    use_3d=True,
                    verbose=True,
                )
            elif algorithm == "rrt":
                algorithm_name = "RRT"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="rrt",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    rrt_params=RRTParams(),
                    use_3d=True,
                    verbose=True,
                )
            elif algorithm == "rrt_star":
                algorithm_name = "RRT*"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="rrt_star",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    rrt_star_params=RRTStarParams(),
                    use_3d=True,
                    verbose=True,
                )
            elif algorithm == "prm":
                algorithm_name = "PRM"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="prm",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    prm_params=PRMParams(),
                    use_3d=True,
                    verbose=True,
                )
            elif algorithm == "a_star_plane":
                algorithm_name = "A* Plane"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="a_star_plane",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    astar_params=AStarParams(),
                    verbose=True,
                )
            elif algorithm == "rrt_plane":
                algorithm_name = "RRT Plane"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="rrt_plane",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    rrt_params=RRTParams(),
                    verbose=True,
                )
            elif algorithm == "rrt_star_plane":
                algorithm_name = "RRT* Plane"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="rrt_star_plane",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    rrt_star_params=RRTStarParams(),
                    verbose=True,
                )
            elif algorithm == "prm_plane":
                algorithm_name = "PRM Plane"
                result = plan_to_target(
                    start_pos_world=tuple(current_pos_w),
                    target_pos_world=tuple(target_pos_w),
                    obstacle_data=self.obstacle_data,
                    algorithm="prm_plane",
                    grid_resolution=self.path_config.grid_resolution,
                    safety_margin=self.path_config.safety_margin,
                    normalizer_params=normalizer,
                    prm_params=PRMParams(),
                    verbose=True,
                )

            exec_poses_world = self._as_device_tensor(result["exec_poses"])
            target_pos_w_t   = self._as_device_tensor(target_pos_w)

            last_to_target = torch.norm(exec_poses_world[-1, :3] - target_pos_w_t).item()
            min_thresh = self.path_config.speed_mps * self.path_config.dt * 0.5

            if last_to_target > min_thresh:
                final_pose = torch.cat(
                    [target_pos_w_t, torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.sim.device)]
                ).unsqueeze(0)
                exec_poses_world = torch.cat([exec_poses_world, final_pose], dim=0)
                logger.info(f"[{algorithm_name}] Appended final target ({last_to_target*1000:.2f}mm gap)")
            else:
                logger.info(f"[{algorithm_name}] Path already ends at target ({last_to_target*1000:.2f}mm)")

            self.trajectory_waypoints  = exec_poses_world.shape[0]
            if args_cli.draw:
                self.draw_path(exec_poses_world[:, :3].cpu().numpy())
            self.total_distance_planned = float(result["total_length_m"][0])
            if last_to_target > min_thresh:
                self.total_distance_planned += last_to_target
            self.trajectory_total_time = self.total_distance_planned / self.path_config.speed_mps

            logger.info(f"[{algorithm_name}] Path length: {self.total_distance_planned:.3f}m")
            logger.info(f"[{algorithm_name}] Speed: {self.path_config.speed_mps:.3f}m/s")
            logger.info(f"[{algorithm_name}] Estimated time: {self.trajectory_total_time:.1f}s")
            logger.info(f"[{algorithm_name}] Execution waypoints: {self.trajectory_waypoints}")

            trajectory = []
            for pose_w in exec_poses_world:
                pos_w  = pose_w[:3].unsqueeze(0)
                quat_w = pose_w[3:7].unsqueeze(0)
                pos_b, quat_b = subtract_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7],
                    pos_w, quat_w
                )
                trajectory.append(torch.cat([pos_b, quat_b], dim=-1))

            self.interpolated_trajectory = torch.stack(trajectory, dim=0)
            self.trajectory_start_time   = time.time()
            self.calculation_time        = time.time() - calc_start_time

            logger.info(f"{algorithm_name} calculation time: {self.calculation_time:.3f}s")

        except CollisionError as e:
            print(f"[ERROR] {algorithm_name} planning failed: Start or goal position is in collision")
            print(f"        Details: {e}")
            raise
        except NoPathFoundError as e:
            print(f"[ERROR] {algorithm_name} planning failed: No valid path exists")
            print(f"        Details: {e}")
            raise
        except PathTimeoutError as e:
            print(f"[ERROR] {algorithm_name} planning failed: Planning exceeded time limit")
            print(f"        Details: {e}")
            raise
        except PathPlanningError as e:
            print(f"[ERROR] {algorithm_name} planning failed: {e}")
            raise
        except Exception as e:
            print(f"[ERROR] {algorithm_name} planning failed with unexpected error: {e}")
            raise PathPlanningError(f"{algorithm_name} path planning failed: {e}") from e

    # ------------------------------------------------------------------
    # Goal checking
    # ------------------------------------------------------------------

    def is_goal_reached(self, position_tolerance: float = 0.018,
                        orientation_tolerance: float = 0.2) -> bool:
        ee_pose_w   = self.robot.data.body_state_w[:, self.robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        current_pos_b, current_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],   ee_pose_w[:, 3:7]
        )

        if hasattr(self, "current_progress") and self.current_progress < 1.0:
            return False

        pos_error_vec = self.final_target_pos - current_pos_b
        pos_error     = torch.norm(pos_error_vec, dim=-1).item()

        _, rot_error_axis = compute_pose_error(
            current_pos_b, current_quat_b,
            self.final_target_pos, self.final_target_quat,
            rot_error_type="axis_angle"
        )
        rot_error_y = torch.abs(rot_error_axis[:, 1]).item()

        pos_tol = float(self.path_config.final_target_tolerance)
        rot_tol = float(self.path_config.orientation_tolerance)

        pos_error_vec_mm = pos_error_vec[0].cpu().numpy() * 1000.0
        pos_error_mm     = pos_error * 1000.0
        rot_error_deg    = rot_error_y * 180.0 / math.pi

        goal_reached = pos_error < pos_tol and rot_error_y < rot_tol

        if goal_reached:
            if self.at_threshold_time is None:
                self.at_threshold_time = time.time()
            logger.info(
                f"Target reached: "
                f"pos_err=[{pos_error_vec_mm[0]:.2f}, {pos_error_vec_mm[1]:.2f}, {pos_error_vec_mm[2]:.2f}]mm "
                f"({pos_error_mm:.2f}mm), rot_err={rot_error_deg:.2f}deg"
            )
        else:
            logger.info(
                f"Waiting for target: "
                f"pos_err=[{pos_error_vec_mm[0]:.2f}, {pos_error_vec_mm[1]:.2f}, {pos_error_vec_mm[2]:.2f}]mm "
                f"({pos_error_mm:.2f}mm < {pos_tol*1000:.2f}mm tol), "
                f"rot_err={rot_error_deg:.2f}deg (< {rot_tol*180/math.pi:.2f}deg tol)"
            )
        return goal_reached

    # ------------------------------------------------------------------
    # Waypoint tracking
    # ------------------------------------------------------------------

    def update_current_waypoint(self):
        if (self.interpolated_trajectory is None
                or self.trajectory_start_time is None
                or self.trajectory_total_time is None):
            return

        elapsed  = time.time() - self.trajectory_start_time
        progress = min(elapsed / self.trajectory_total_time, 1.0) if self.trajectory_total_time > 0 else 1.0
        self.current_progress = progress

        num_steps    = self.interpolated_trajectory.shape[0]
        target_index = 0 if num_steps <= 1 else min(int(progress * (num_steps - 1)), num_steps - 1)
        self.current_waypoint_index = target_index

        if progress >= 1.0:
            self.trajectory_time_complete = True
            current_step_pose = self.interpolated_trajectory[-1]
            if current_step_pose.dim() == 2:
                current_step_pose = current_step_pose[0]
            elif current_step_pose.dim() == 3:
                current_step_pose = current_step_pose[0, 0]
            self.current_waypoint_pos[:]  = current_step_pose[:3].unsqueeze(0)
            self.current_waypoint_quat[:] = current_step_pose[3:7].unsqueeze(0)
            if not hasattr(self, '_execution_complete_logged'):
                print("[Progress] 100.0% - At target, waiting for settle...")
                self._execution_complete_logged = True

        elif target_index < len(self.interpolated_trajectory):
            current_step_pose = self.interpolated_trajectory[target_index]
            if current_step_pose.dim() == 2:
                current_step_pose = current_step_pose[0]
            elif current_step_pose.dim() == 3:
                current_step_pose = current_step_pose[0, 0]
            self.current_waypoint_pos[:]  = current_step_pose[:3].unsqueeze(0)
            self.current_waypoint_quat[:] = current_step_pose[3:7].unsqueeze(0)

            if int(elapsed) % int(self.path_config.progress_update_interval) == 0 and elapsed > 0:
                remaining_time = max(0, self.trajectory_total_time - elapsed)
                ee_pose_w   = self.robot.data.body_state_w[:, self.robot_entity_cfg.body_ids[0], 0:7]
                root_pose_w = self.robot.data.root_state_w[:, 0:7]
                ee_pos_b, ee_quat_b = subtract_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7],
                    ee_pose_w[:, 0:3],   ee_pose_w[:, 3:7]
                )
                pos_err = torch.norm(self.current_waypoint_pos - ee_pos_b, dim=-1).item()
                _, rot_err_vec = compute_pose_error(
                    ee_pos_b, ee_quat_b,
                    self.current_waypoint_pos, self.current_waypoint_quat,
                    rot_error_type="axis_angle"
                )
                rot_err_y = torch.abs(rot_err_vec[:, 1]).item()

                if not hasattr(self, '_last_progress_print') or \
                        time.time() - self._last_progress_print > self.path_config.progress_update_interval:
                    print(
                        f"[Progress] {progress*100:.1f}% "
                        f"({elapsed:.1f}s/{self.trajectory_total_time:.1f}s, {remaining_time:.1f}s remaining) "
                        f"| err_pos={pos_err*1000:.1f}mm, err_rot={rot_err_y*180/math.pi:.1f}deg"
                    )
                    self._last_progress_print = time.time()

        if not self.headless:
            root_pose_w = self.robot.data.root_state_w[:, 0:7]
            root_pos_w  = root_pose_w[:, 0:3]
            ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.sim.device).unsqueeze(0)
            self.goal_marker.visualize(root_pos_w + self.current_waypoint_pos,
                                       self.current_waypoint_quat if self.current_waypoint_quat is not None else ident)
            self.final_target_marker.visualize(root_pos_w + self.final_target_pos,
                                               self.final_target_quat if self.final_target_quat is not None else ident)

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(self):
        """Execute one simulation step with IK control."""
        self.update_current_waypoint()

        jacobian    = self.robot.root_physx_view.get_jacobians()[:, self.ee_jacobi_idx, :, self.robot_entity_cfg.joint_ids]
        ee_pose_w   = self.robot.data.body_state_w[:, self.robot_entity_cfg.body_ids[0], 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        joint_pos   = self.robot.data.joint_pos[:, self.robot_entity_cfg.joint_ids]
        joint_vel   = self.robot.data.joint_vel[:, self.robot_entity_cfg.joint_ids]
        joint_acc   = self.robot.data.joint_acc[:, self.robot_entity_cfg.joint_ids]

        base_rot_matrix = matrix_from_quat(quat_inv(root_pose_w[:, 3:7]))
        jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])

        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7],
            ee_pose_w[:, 0:3],   ee_pose_w[:, 3:7]
        )

        use_relative = getattr(self.diff_ik_controller.cfg, "use_relative_mode", False)

        if use_relative:
            pos_error = self.current_waypoint_pos - ee_pos_b

            slew_angle_rad = joint_pos[:, 0]
            slew_quat = torch.zeros(self.scene.num_envs, 4, device=self.sim.device)
            slew_quat[:, 0] = torch.cos(slew_angle_rad / 2)
            slew_quat[:, 3] = torch.sin(slew_angle_rad / 2)

            from isaaclab.utils.math import quat_mul, quat_conjugate
            waypoint_quat_local = quat_mul(quat_conjugate(slew_quat), self.current_waypoint_quat)

            _, rot_error_axis = compute_pose_error(
                ee_pos_b, ee_quat_b,
                self.current_waypoint_pos, waypoint_quat_local,
                rot_error_type="axis_angle"
            )

            pos_error      = float(self.ik_config.get('relative_pos_gain', 1.0)) * pos_error
            rot_error_axis = float(self.ik_config.get('relative_rot_gain', 1.0)) * rot_error_axis
            command = torch.cat([pos_error, rot_error_axis], dim=-1)
        else:
            command = torch.cat([self.current_waypoint_pos, self.current_waypoint_quat], dim=-1)

        self.diff_ik_controller.set_command(command, ee_pos=ee_pos_b, ee_quat=ee_quat_b)

        desired_ee_velocity = None
        if self.ik_config.get("velocity_mode", False):
            lin_vel_w = self.robot.data.body_lin_vel_w[:, self.robot_entity_cfg.body_ids[0], :]
            ang_vel_w = self.robot.data.body_ang_vel_w[:, self.robot_entity_cfg.body_ids[0], :]
            lin_vel_b = torch.bmm(base_rot_matrix, lin_vel_w.unsqueeze(-1)).squeeze(-1)
            ang_vel_b = torch.bmm(base_rot_matrix, ang_vel_w.unsqueeze(-1)).squeeze(-1)
            if not self.ik_config.get("use_rotational_velocity", True):
                ang_vel_b = torch.zeros_like(ang_vel_b)
            desired_ee_velocity = torch.cat([lin_vel_b, ang_vel_b], dim=1)

        joint_pos_des = self.diff_ik_controller.compute(
            ee_pos_b, ee_quat_b, jacobian, joint_pos,
            desired_ee_velocity=desired_ee_velocity,
            dt=float(self.sim.get_physics_dt()),
        )

        self.robot.set_joint_position_target(joint_pos_des, joint_ids=self.robot_entity_cfg.joint_ids)
        self.scene.write_data_to_sim()
        
        if hasattr(self, 'current_waypoint_pos') and hasattr(self, 'trajectory_log'):
            self.log_trajectory_step(
                planned_pos=self.current_waypoint_pos[0],
                actual_pos=ee_pos_b[0],
                planned_quat=self.current_waypoint_quat[0],
                actual_quat=ee_quat_b[0],
                joint_angles=joint_pos[0],
                joint_vel=joint_vel[0],
                joint_acc=joint_acc[0],
                joint_pos_des=joint_pos_des[0],
            )

        if not self.headless:
            self.ee_marker.visualize(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7])
            if use_relative and SHOW_RELATIVE_PULL_MARKER:
                pull_pos_b = ee_pos_b + (RELATIVE_PULL_MARKER_POSITION_SCALE * pos_error)
                pull_pos_w, pull_quat_w = combine_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7],
                    pull_pos_b, ee_quat_b
                )
                self.rel_pull_marker.visualize(pull_pos_w, pull_quat_w)


# ============================================================================
# Main simulation loop
# ============================================================================

def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene,
                  simulation_app) -> None:
    """Main simulation loop."""
    enable_logging = args_cli.log
    env = PathPlanningEnvironment(sim, scene, enable_logging=enable_logging, headless=args_cli.headless)

    algorithm_logging_name = args_cli.algorithm.replace("_", "")
    if enable_logging:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_log_dir = args_cli.log_dir if args_cli.log_dir else os.path.join(script_dir, "logs_sim")
        env.init_logging(algorithm_logging_name, base_log_dir)

    algorithm_name = ALGORITHM_LABELS.get(args_cli.algorithm, "Unknown")

    # Initialize robot
    joint_pos = env.robot.data.default_joint_pos.clone()
    joint_vel = env.robot.data.default_joint_vel.clone()
    env.robot.write_joint_state_to_sim(joint_pos, joint_vel)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    env.diff_ik_controller.reset()
    env._print_robot_info()

    klt_prim_path = "/World/envs/env_0/KLT_Bin"
    env.fetch_klt_obstacles(klt_prim_path)

    # Target positions (from pathing_config)
    env_config = DEFAULT_ENV_CONFIG
    target_positions = [
        (env_config.point_a_pos, (0.0, 0.0, env_config.point_a_rotation_deg)),
        (env_config.point_b_pos, (0.0, 0.0, env_config.point_b_rotation_deg)),
    ]

    env._target_index  = 0
    is_first_trajectory = True
    current_target      = None
    goal_reached_time   = None
    wait_at_goal_seconds = 5.0

    try:
        target_pos, target_rot = target_positions[env._target_index]
        env.set_target(target_pos, target_rot)
        env.start_trajectory_tracking()
        logger.info("Blind move to Point A (not logged, matches hardware)")
        env.generate_trajectory(target_pos, target_rot)
        current_target = (target_pos, target_rot)
    except CollisionError as e:
        print("\n" + "="*60)
        print("[FATAL] Failed to set initial target: Start or goal is in collision")
        print(f"        Details: {e}")
        print("="*60)
        print("[PAUSED] Path planning failed. Press Enter to exit...")
        input()
        return
    except NoPathFoundError as e:
        print("\n" + "="*60)
        print("[FATAL] Failed to set initial target: No path exists to target")
        print(f"        Details: {e}")
        print("="*60)
        print("[PAUSED] Path planning failed. Press Enter to exit...")
        input()
        return
    except PathPlanningError as e:
        print("\n" + "="*60)
        print(f"[FATAL] Failed to set initial target: {e}")
        print("="*60)
        print("[PAUSED] Path planning failed. Press Enter to exit...")
        input()
        return

    if args_cli.headless:
        target_dt = 1.0 / float(DEFAULT_CONFIG.update_frequency)
        next_tick = time.time()

    loop_count = 0
    t_env = t_sim = t_scene = 0.0
    timing_report_interval  = 5.0
    timing_report_wallclock = time.time()

    while simulation_app.is_running():
        t0 = time.time(); env.step()
        t1 = time.time(); sim.step(render=not args_cli.headless)
        t2 = time.time(); scene.update(sim.get_physics_dt())
        t3 = time.time()

        t_env += t1 - t0; t_sim += t2 - t1; t_scene += t3 - t2
        loop_count += 1

        now          = time.time()
        wall_elapsed = now - timing_report_wallclock
        if wall_elapsed >= timing_report_interval and loop_count > 0:
            actual_hz = loop_count / wall_elapsed
            t_compute = t_env + t_sim + t_scene
            max_hz    = loop_count / t_compute if t_compute > 0 else 0
            avg_ms    = t_compute / loop_count * 1000
            print(
                f"[Timing] {actual_hz:.1f} Hz actual (max {max_hz:.0f} Hz, {avg_ms:.1f}ms/step) | "
                f"env={t_env/t_compute*100:.0f}%, sim={t_sim/t_compute*100:.0f}%, "
                f"scene={t_scene/t_compute*100:.0f}%"
            )
            loop_count = 0; t_env = t_sim = t_scene = 0.0
            timing_report_wallclock = now

        if args_cli.headless:
            next_tick += target_dt
            sleep_s = next_tick - time.time()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                next_tick = time.time()

        if current_target is not None and env.is_goal_reached():
            if goal_reached_time is None:
                goal_reached_time = time.time()
                print(f"[Goal] At target! Settling for {wait_at_goal_seconds:.0f}s...")
                if args_cli.pause_on_goal:
                    print("\n" + "="*60)
                    print("[PAUSED] Goal reached - simulation paused for inspection")
                    print("         Press Enter to continue...")
                    print("="*60)
                    input()
                    goal_reached_time = time.time()

            if (time.time() - goal_reached_time) >= wait_at_goal_seconds:
                total_exec_time = time.time() - env.execution_start_time - env.calculation_time
                print(
                    f"[Goal] Path complete! "
                    f"Planned: {env.trajectory_total_time:.2f}s, "
                    f"Executed: {total_exec_time:.2f}s "
                    f"(incl. {wait_at_goal_seconds:.0f}s settle)"
                )

                if is_first_trajectory:
                    print("[Goal] First trajectory (blind move) - not logged (matches hardware)")
                    is_first_trajectory = False
                else:
                    env.save_trajectory_log(algorithm_logging_name)

                    # Auto-terminate if trajectory count reached
                    if (args_cli.num_trajectories is not None and
                        env.trajectory_counter >= args_cli.num_trajectories):
                        print(f"\n[AUTO-STOP] Completed {env.trajectory_counter} trajectories. Exiting.")
                        os._exit(0)
                        #return
                
                print("[Goal] Alternating target...")
                try:
                    env._target_index = (env._target_index + 1) % len(target_positions)
                    target_pos, target_rot = target_positions[env._target_index]
                    env.set_target(target_pos, target_rot)
                    env.start_trajectory_tracking()
                    logger.info(f"Using {algorithm_name} path planning")
                    env.generate_trajectory(target_pos, target_rot)
                    current_target    = (target_pos, target_rot)
                    goal_reached_time = None
                except CollisionError as e:
                    print("\n" + "="*60)
                    print("[ERROR] Failed to plan to next target: Start or goal is in collision")
                    print(f"        Details: {e}")
                    print("="*60)
                    print("[PAUSED] Press Enter to continue or Ctrl+C to exit...")
                    input(); goal_reached_time = None
                except NoPathFoundError as e:
                    print("\n" + "="*60)
                    print("[ERROR] Failed to plan to next target: No path exists")
                    print(f"        Details: {e}")
                    print("="*60)
                    print("[PAUSED] Press Enter to continue or Ctrl+C to exit...")
                    input(); goal_reached_time = None
                except PathPlanningError as e:
                    print("\n" + "="*60)
                    print(f"[ERROR] Failed to find new safe target: {e}")
                    print("="*60)
                    print("[PAUSED] Press Enter to continue or Ctrl+C to exit...")
                    input(); goal_reached_time = None
        else:
            goal_reached_time = None
    


def main():
    """Main function."""
    sim_dt  = 1 / DEFAULT_CONFIG.update_frequency
    sim_cfg = sim_utils.SimulationCfg(dt=sim_dt, render_interval=1, device=args_cli.device)
    sim     = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([0.5, 2.0, 0.5], [0.2, 0.0, 0.0])

    scene_cfg = PathPlanningSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene     = InteractiveScene(scene_cfg)

    sim.reset()
    print("[INFO]: setup complete...")

    run_simulator(sim, scene, simulation_app)
    simulation_app.close()


if __name__ == "__main__":
    main()