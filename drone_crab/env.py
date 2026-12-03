"""Isaac Lab direct-workflow environment: a drone (Iris with a three-finger arm, iris_with_arm_free.usd) spawns in the
air and must fly to a crab on the ground. The vehicle setup is the same as in grasp_env.py; here the arm joints
are simply held at their default (open) pose.

Action  (4, in [-1, 1])   stick-style velocity command [vx, vy, vz, yaw_rate]
                          (vx forward, vy left, vz up, yaw_rate counter-clockwise; heading frame).
                          A cascaded PD controller converts it to thrust + body torques at every physics step,
                          which is what makes the drone flyable with a PS5 controller.
Policy obs (flat vector)  [ state (14) | bottom-camera RGB, CHW, flattened, 0..1 ]
Critic obs (privileged)   [ crab position in heading frame (3), height (1), distance (1) ]
                          crab position and distance are measured from the END OF THE MANIPULATOR (the fingers, see
                          tip_body_regex / tip_offset), not from the drone body. So are the progress reward and the
                          success check. The camera tracking term (pinhole model) and the out-of-bounds check still
                          use the drone body, because the camera is mounted on it.

Written against Isaac Lab 2.3.x / Isaac Sim 5.x (quaternions are (w, x, y, z)).
Isaac Lab 3.0 changes quaternion order, returns warp arrays and renames the writers, so it needs a port.

IMPORTANT: this module imports isaaclab, so import it only AFTER AppLauncher has started the app.
"""
from __future__ import annotations

import math
import os
import re

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_conjugate,
    quat_from_euler_xyz,
    quat_mul,
    wrap_to_pi,
)
from isaaclab_tasks.direct.crab.crab_env import CrabEnvCfg

from drone_crab.consts import ACT_DIM, IMG_H, IMG_W, OBS_DIM
from drone_crab.crab import CrabWalker

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))     # .../drone_crab  (crab2.usd lives here)

# Prim path of the drone camera of environment 0 (used to look through it in the GUI).
FPV_CAMERA_PRIM = "/World/envs/env_0/Robot/body/bottom_cam"


# Camera pitch below the horizon: 90 = looking STRAIGHT DOWN (default). Override: export DRONE_CAM_PITCH_DEG=60
_CAM_PITCH_DEG = float(os.environ.get("DRONE_CAM_PITCH_DEG", "90"))


def _quat_look_down(pitch_deg: float = _CAM_PITCH_DEG) -> tuple:
    """Camera offset rotation (library quaternion order): +pitch about the body Y axis.

    With convention="world" the camera looks along +X with +Z up. Rotating +90 deg about Y makes it look
    along body -Z (straight down). Image 'up' = drone nose, image 'right' = drone right.
    """
    q = quat_from_euler_xyz(torch.zeros(1), torch.full((1,), math.radians(pitch_deg)), torch.zeros(1))[0]
    return tuple(float(v) for v in q)


# ---- the vehicle: Iris with the three-finger arm (same as grasp_env.py) ----------------------------------------------
# Use the copy whose ArticulationRootAPI was moved onto /vehicle/body (iris_with_arm_free.usd). Override with DRONE_ARM_USD.
_ARM_USD = os.environ.get("DRONE_ARM_USD", os.path.join(_PKG_DIR, "iris_with_arm_free.usd"))
# camera position in the body frame (x forward, y left, z up), looking straight down
_CAM_POS = tuple(float(v) for v in os.environ.get("DRONE_CAM_POS", "0.1,0.0,-0.05").split(","))


def _root_props() -> sim_utils.ArticulationRootPropertiesCfg:
    kwargs = dict(
        enabled_self_collisions=False,
        solver_position_iteration_count=16,     # an arm needs more solver iterations than a bare quadrotor
        solver_velocity_iteration_count=4,
    )
    if "fix_root_link" in getattr(sim_utils.ArticulationRootPropertiesCfg, "__dataclass_fields__", {}):
        kwargs["fix_root_link"] = False         # the drone must float even if the USD has a root joint to the world
    return sim_utils.ArticulationRootPropertiesCfg(**kwargs)


# ---- settings the crab walking policy was TRAINED with (physics rate and friction) ------------------------------
# Running the policy at another rate or on different friction is a common reason for a sim-to-sim walker to flop.
# Set DRONE_MATCH_CRAB_RATE=0 to use 100 Hz physics / decimation 2 instead.
try:
    _CRAB_TRAIN = CrabEnvCfg()
except Exception as _exc:  # noqa: BLE001
    print(f"[warn] could not build CrabEnvCfg ({_exc}); using default physics settings")
    _CRAB_TRAIN = None
_MATCH_CRAB = os.environ.get("DRONE_MATCH_CRAB_RATE", "1") != "0" and _CRAB_TRAIN is not None
_SIM_DT = float(_CRAB_TRAIN.sim.dt) if _MATCH_CRAB else 1 / 100
_DECIMATION = int(_CRAB_TRAIN.decimation) if _MATCH_CRAB else 2


def _default_material():
    return sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="multiply",
        restitution_combine_mode="multiply",
        static_friction=1.0,
        dynamic_friction=1.0,
        restitution=0.0,
    )


_SIM_MATERIAL = getattr(getattr(_CRAB_TRAIN, "sim", None), "physics_material", None) if _MATCH_CRAB else None
_GROUND_MATERIAL = getattr(getattr(_CRAB_TRAIN, "terrain", None), "physics_material", None) if _MATCH_CRAB else None
_SIM_MATERIAL = _SIM_MATERIAL or _default_material()
_GROUND_MATERIAL = _GROUND_MATERIAL or _default_material()


def _rgb_to_hsv_cv(rgb: torch.Tensor):
    """rgb [..., 3] float 0..1 -> (h, s, v) in OpenCV ranges: h 0..180, s 0..255, v 0..255 (same as cv2.COLOR_RGB2HSV)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = rgb.max(dim=-1).values
    minc = rgb.min(dim=-1).values
    delta = maxc - minc
    dsafe = delta.clamp(min=1e-6)
    h = torch.where(
        maxc == r,
        ((g - b) / dsafe) % 6.0,
        torch.where(maxc == g, (b - r) / dsafe + 2.0, (r - g) / dsafe + 4.0),
    )
    h = torch.where(delta > 0, h, torch.zeros_like(h)) * 30.0
    s = torch.where(maxc > 0, delta / maxc.clamp(min=1e-6), torch.zeros_like(maxc)) * 255.0
    v = maxc * 255.0
    return h, s, v


# Crab model scale. 0.01 turns a centimetre-unit model into metres. Override with: export DRONE_CRAB_SCALE=0.02
_CRAB_SCALE = float(os.environ.get("DRONE_CRAB_SCALE", "0.001"))


def _usd_ground_offset(usd_path: str, scale, rot=None) -> float:
    """Height to lift a (scaled, rotated) USD model so that its LOWEST point sits exactly on the ground (z = 0).

    Opens the file on its own, measures the bounding box of the default prim (without its own transform, because
    the spawner overrides that), applies the per-axis scale and the crab's default root rotation (CRAB_CFG's
    init_state.rot, library quaternion order) to the 8 box corners, and returns -min(z).
    Returns 0.0 (and prints a warning) if the file cannot be measured.
    """
    try:
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(usd_path)
        prim = stage.GetDefaultPrim()
        cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
        )
        if prim and prim.IsValid():
            box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        else:
            box = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
        if box.IsEmpty():
            raise RuntimeError("empty bounding box")
        lo, hi = box.GetMin(), box.GetMax()
        corners = torch.tensor(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=torch.float32
        ) * torch.tensor([float(s) for s in scale], dtype=torch.float32)
        if rot is not None:
            q = torch.tensor([float(v) for v in rot], dtype=torch.float32).expand(corners.shape[0], 4)
            corners = quat_apply(q, corners)
        min_z = float(corners[:, 2].min())
        offset = -min_z
        print(f"[DroneCrabEnv] crab lowest point at z={min_z:+.4f} m after scale/rotation "
              f"-> lifting by {offset:+.4f} m so it rests on the ground")
        return offset
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not measure the crab USD ({exc}); placing its origin on the ground. "
              "Set crab_z_offset in DroneCrabEnvCfg to correct by hand.")
        return 0.0


@configclass
class DroneCrabEnvCfg(DirectRLEnvCfg):
    # ------------------------------------------------------------------ env
    episode_length_s = 20.0
    decimation = _DECIMATION       # same as the crab's training env (else 2); policy rate = 1 / (dt * decimation)
    action_space = ACT_DIM
    observation_space = OBS_DIM
    state_space = 0
    rerender_on_reset = True       # camera observations must be fresh right after a reset
    stagger_resets: bool = True    # randomise episode progress at first reset (set False for teleop / eval)

    # ------------------------------------------------------------------ simulation
    # dt, decimation and friction materials are copied from the crab's own training env (CrabEnvCfg) so the walking
    # policy sees the physics it was trained on. DRONE_MATCH_CRAB_RATE=0 switches back to 100 Hz / decimation 2.
    sim: SimulationCfg = SimulationCfg(
        dt=_SIM_DT,
        render_interval=decimation,
        physics_material=_SIM_MATERIAL,
    )
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=_GROUND_MATERIAL,
        debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=32, env_spacing=12.0, replicate_physics=True)

    # ------------------------------------------------------------------ robot + camera
    # One PD actuator group for ALL joints: with no grip command here, the rotor joints and the arm/finger joints are
    # all held at their default pose (the thrust comes from the external force in _apply_action, not from the rotors).
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_ARM_USD,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
            articulation_props=_root_props(),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)),
        actuators={
            "all": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=float(os.environ.get("DRONE_ARM_STIFFNESS", "50.0")),
                damping=float(os.environ.get("DRONE_ARM_DAMPING", "5.0")),
            )
        },
    )

    # bottom camera: a NEW prim on the body (cannot clash with the "camera" prim already in the USD), straight down
    tiled_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/body/bottom_cam",
        offset=TiledCameraCfg.OffsetCfg(pos=_CAM_POS, rot=_quat_look_down(), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0,           # ~60 deg horizontal FOV: more pixels on the crab from high up (10.0 = ~92 deg)
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 60.0),
        ),
        width=IMG_W,                     # 160 x 120, looking STRAIGHT DOWN (see _CAM_PITCH_DEG)
        height=IMG_H,
    )

    # ------------------------------------------------------------------ crab (walking robot, spawned at the env origin)
    # The crab is built from your CRAB_CFG (isaaclab_assets.robots.crab) pointing at drone_crab/crab2.usd, and driven by
    # your pretrained CrabEnv walking policy (crab.py). It is reset to the env origin and the DRONE is randomised
    # around it. If CRAB_CFG cannot be imported, a static red box is used instead.
    crab_usd_path: str = os.environ.get("DRONE_CRAB_USD", os.path.join(_PKG_DIR, "crab2.usd"))
    crab_scale: tuple = (_CRAB_SCALE, _CRAB_SCALE, _CRAB_SCALE)   # GEOMETRY scale only, default 0.01
    crab_auto_ground: bool = True            # measure the USD and spawn it so its lowest point touches the ground
    crab_z_offset: float = 0.0               # extra manual lift/lowering in metres (added on top of auto grounding)
    crab_size: tuple = (0.6, 0.4, 0.15)      # placeholder box size (x, y, z) in metres
    # Target point for the flight task (progress reward, success, critic obs): the crab's xy at a FIXED height above the
    # ground. The manipulator tip (end effector) must get within success_radius of this point, i.e. be over the crab's xy
    # at about this height. With target_on_crab=True the height would instead follow the crab's own root height.
    target_on_crab: bool = False
    target_height: float = 0.001               # metres above the ground (used when target_on_crab=False)

    # ---- crab walking policy (see drone_crab/crab.py). Uses your CrabEnv / LocomotionEnv code for obs + actions.
    # Walking-policy checkpoint (your crab_direct.pth, rl_games format, or a TorchScript file).
    crab_policy_path: str = os.environ.get("DRONE_CRAB_POLICY", os.path.join(_PKG_DIR, "crab_direct.pth"))
    crab_walk: bool = 0 #os.environ.get("DRONE_CRAB_WALK", "1") != "0"   # DRONE_CRAB_WALK=0 -> crab stays passive
    # Stationary crab: instead of going limp, hold the default standing pose with a joint position controller.
    crab_hold_pose: bool = True
    crab_hold_stiffness: float = 200.0       # tune if the held crab sags (too low) or jitters (too high)
    crab_hold_damping: float = 20.0
    # effective crab action scale = CrabEnvCfg.action_scale * this. Same x100 as in your crab_rl_env.py.
    # (Separate from crab_scale, which is the geometry scale only.)
    crab_action_scale_multiply: float = 100.0
    crab_heading_axis: tuple = (0.0, 1.0, 0.0)   # the crab's forward axis (+Y), as in your RlAnimalController
    crab_policy_activation: str = "elu"      # rl_games MLP activation (Isaac Lab default)
    crab_clip_obs: float = 5.0               # rl_games clip_observations (Isaac Lab default)
    crab_clip_actions: float = 1.0           # rl_games clip_actions (Isaac Lab default); 0 = no clipping
    crab_walk_radius: float = 4.0            # the crab walks between random targets within this radius of its origin
    crab_reach_dist: float = 0.5             # pick a new target when closer than this (metres)
    crab_retarget_s: float = 8.0             # ...or after this many seconds

    # ------------------------------------------------------------------ low-level controller
    max_vel_xy: float = 0.25          # m/s at full stick
    max_vel_z: float = 0.25           # m/s
    max_yaw_rate: float = 1.0        # rad/s
    max_tilt: float = 0.5            # rad, tilt limit commanded by the velocity loop
    thrust_to_weight: float = 2.2    # more headroom than the Crazyflie (1.9): heavier vehicle with an arm
    kv_xy: float = 3.0               # velocity loop gains [1/s]
    kv_z: float = 4.0
    kp_att: float = 150.0            # attitude loop gains (applied to angular acceleration)
    kd_att: float = 20.0
    kd_yaw: float = 15.0
    inertia_fallback: tuple = (1.4e-5, 1.4e-5, 2.17e-5)   # only used if it cannot be read from the sim
    body_name: str = "body"          # rigid body that receives thrust and torques (the drone's main body)
    # End of the manipulator. All task distances (progress, success, privileged obs, and in the grasp env the grasp
    # geometry) are measured from this point instead of the drone's base. It is the mean position of the bodies matching
    # tip_body_regex (the three fingers), plus tip_offset, which is expressed in the DRONE BODY frame (x forward,
    # y left, z up, metres). Use the offset if the finger body origins sit at the finger pivots rather than the fingertips.
    tip_body_regex: str = os.environ.get("DRONE_GRIPPER_BODIES", "grip_[123]")
    tip_offset: tuple = tuple(float(v) for v in os.environ.get("DRONE_TIP_OFFSET", "0,0,0").split(","))
    # Integral terms (0 = off). They remove the steady-state error caused by the off-centre centre of mass (arm) and
    # by a payload (lifted crab). On by default now because the vehicle always has the arm.
    ki_att: float = 40.0             # attitude loop integral gain
    ki_z: float = 5.0                # vertical velocity loop integral gain
    int_limit_att: float = 1.0       # anti-windup clamp on the attitude integrals (rad*s)
    int_limit_z: float = 1.5         # anti-windup clamp on the vertical-velocity integral (m)

    # ------------------------------------------------------------------ task
    spawn_xy_range: float = 0.010                 # drone spawns within +-this (x, y) of the crab: almost straight above it
    spawn_z_range: tuple = (0.5, 0.5)           # spawn altitude (metres)
    success_radius: float = 0.04             # distance to target point that counts as "reached"
    min_height: float = 0.2                    # below this = crashed (low, so a grasp near the ground is not a "crash")
    max_distance: float = 3.0                  # farther than this from the crab = out of bounds
    max_tilt_terminate: float = 1.2             # rad, flipped over

    # ------------------------------------------------------------------ crab detection in the camera image
    # Same idea as CrabFollowEnv._update_crab_visibility_from_image: HSV colour mask -> (morphological close) ->
    # blob area / centroid. On the GPU for all envs at once, so the "largest connected component" is replaced by
    # "all matching pixels" (fine as long as nothing else in the scene has the crab's colour).
    # Ranges are (lower, upper) in OpenCV HSV (h 0..180, s/v 0..255). Your env's primary default (175..100) matches
    # nothing in OpenCV, so it is replaced by the red wrap-around 175..180; the second range is your (0,58,79)-(5,255,255).
    # Tune them to your crab's colour with test_env.py (Triangle saves the camera frame and the detection mask).
    crab_hsv_ranges: tuple = (((0, 58, 79), (5, 255, 255)), ((175, 45, 75), (180, 255, 255)))
    crab_min_area_frac: float = 0.0003          # blob must cover at least this fraction of the image (~6 px at 160x120)
    crab_morph_kernel: int = 3                  # morphological close kernel (odd; 0/1 = off)
    tracking_offset_norm_m: float = 1.2         # real-world offset (m) at which the centred-ness reward reaches 0
    tilt_discount_start: float = 0.611          # rad (35 deg) combined |roll|+|pitch| where the tracking reward starts fading
    tilt_discount_zero: float = 0.873           # rad (50 deg) where it is fully off
    crab_lost_terminate: bool = os.environ.get("DRONE_LOST_TERMINATE", "0") == "1"   # end the episode if the crab is not seen
    crab_lost_steps: int = 25                   # ...for this many consecutive env steps

    # ------------------------------------------------------------------ reward
    progress_scale: float = 5.0
    time_penalty: float = 0.01
    action_rate_scale: float = 0.02
    ang_vel_scale: float = 0.005
    success_bonus: float = 10.0
    crash_penalty: float = 5.0
    tracking_scale: float = 0.1                 # reward per step for a visible, centred crab (x tilt discount)
    invisible_penalty: float = 0.1              # penalty per step while the crab is NOT detected in the image
    lost_penalty: float = 1.0                   # extra terminal penalty when crab_lost_terminate ends the episode


class DroneCrabEnv(DirectRLEnv):
    cfg: DroneCrabEnvCfg

    def __init__(self, cfg: DroneCrabEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device

        self._actions = torch.zeros(n, ACT_DIM, device=dev)        # action applied during the last env step
        self._prev_actions = torch.zeros(n, ACT_DIM, device=dev)   # the one before
        self._thrust = torch.zeros(n, 1, 3, device=dev)
        self._moment = torch.zeros(n, 1, 3, device=dev)
        self._prev_dist = torch.full((n,), -1.0, device=dev)       # -1 = no previous distance yet (no progress reward)
        self._all_ids = torch.arange(n, device=dev)

        if getattr(self._robot, "is_fixed_base", False):
            raise RuntimeError(
                "The drone articulation is FIXED to the world (is_fixed_base=True), so it cannot fly. Make sure "
                "DRONE_ARM_USD points at iris_with_arm_free.usd (ArticulationRootAPI on /vehicle/body), "
                "and run scripts/inspect_drone_usd.py to check."
            )

        body_ids = self._robot.find_bodies(self.cfg.body_name)[0]
        if len(body_ids) == 0:
            raise RuntimeError(
                f"no rigid body named '{self.cfg.body_name}' in the drone. Bodies are: {list(self._robot.body_names)}. "
                "Set body_name in the cfg to the drone's main body."
            )
        self._body_id = body_ids

        # end of the manipulator (see tip_body_regex)
        tip_re = re.compile(cfg.tip_body_regex)
        tip_ids = [i for i, nm in enumerate(self._robot.body_names) if tip_re.search(nm)]
        if not tip_ids:
            tip_ids = [int(body_ids[0])]
            print(f"[DroneCrabEnv] WARNING: no body matches tip_body_regex '{cfg.tip_body_regex}' (bodies: "
                  f"{list(self._robot.body_names)}); measuring distances from the main body instead.")
        self._tip_body_ids = torch.tensor(tip_ids, dtype=torch.long, device=dev)
        self._tip_offset = torch.tensor(cfg.tip_offset, dtype=torch.float32, device=dev).view(1, 3)
        print(f"[DroneCrabEnv] distances measured from the manipulator tip: "
              f"{[self._robot.body_names[i] for i in tip_ids]} + offset {tuple(cfg.tip_offset)}")
        try:    # where is every link relative to the drone body? (x forward, y left, z up). Use it to set DRONE_TIP_OFFSET.
            dd = self._robot.data
            rel_b = quat_apply(quat_conjugate(dd.root_quat_w[:1]).expand(len(self._robot.body_names), 4),
                               dd.body_pos_w[0] - dd.root_pos_w[0])
            for nm, p in zip(self._robot.body_names, rel_b.tolist()):
                print(f"[DroneCrabEnv]   link {nm:10s} in body frame: x {p[0]:+.3f}  y {p[1]:+.3f}  z {p[2]:+.3f} m")
        except Exception as exc:  # noqa: BLE001
            print(f"[DroneCrabEnv] (could not print link positions: {exc})")

        self._int_roll = torch.zeros(n, device=dev)       # integral states of the (optional) integral terms
        self._int_pitch = torch.zeros(n, device=dev)
        self._int_vz = torch.zeros(n, device=dev)
        self._gravity = float(torch.tensor(self.sim.cfg.gravity).norm())
        self._mass = self._read_mass()
        self._inertia = self._read_inertia()

        self._target_w = self._terrain.env_origins.clone()
        self._target_w[:, 2] += cfg.crab_size[2] / 2.0 if cfg.target_on_crab else cfg.target_height     # refined in _update_target

        self._walker = CrabWalker(self._crab, self._terrain.env_origins, cfg, dev) if self._crab is not None else None

        self.success_buf = torch.zeros(n, dtype=torch.bool, device=dev)   # valid for the step that just ended
        self.crash_buf = torch.zeros(n, dtype=torch.bool, device=dev)
        self.lost_buf = torch.zeros(n, dtype=torch.bool, device=dev)

        # crab-in-frame detection state (see _detect_crab)
        self.crab_visible_buf = torch.zeros(n, dtype=torch.bool, device=dev)
        self.crab_mask = torch.zeros(n, IMG_H, IMG_W, dtype=torch.bool, device=dev)
        self.crab_centeredness = torch.zeros(n, device=dev)
        self._invisible_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self._px = torch.arange(IMG_W, device=dev, dtype=torch.float32).view(1, IMG_W).expand(IMG_H, IMG_W)
        self._py = torch.arange(IMG_H, device=dev, dtype=torch.float32).view(IMG_H, 1).expand(IMG_H, IMG_W)
        cam = cfg.tiled_camera.spawn
        self._focal_px = float(cam.focal_length / cam.horizontal_aperture * IMG_W)   # pinhole focal length in pixels

        print(
            f"[DroneCrabEnv] mass={self._mass:.4f} kg  inertia(diag)={[f'{v:.2e}' for v in self._inertia.tolist()]}"
            f"  hover thrust={self._mass * self._gravity:.4f} N"
        )
        print(
            f"[DroneCrabEnv] physics dt={self.cfg.sim.dt:.5f}s ({1 / self.cfg.sim.dt:.0f} Hz), decimation={self.cfg.decimation}"
            f" -> policy/crab rate {1 / self.step_dt:.0f} Hz | camera {IMG_W}x{IMG_H}, pitch {_CAM_PITCH_DEG:.0f} deg, "
            f"focal {self._focal_px:.0f} px | match crab training rate: {_MATCH_CRAB}"
        )

    # ------------------------------------------------------------------ public helpers
    @property
    def robot(self) -> Articulation:
        return self._robot

    @property
    def camera(self) -> TiledCamera:
        return self._camera

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self._camera = TiledCamera(self.cfg.tiled_camera)
        self.scene.sensors["tiled_camera"] = self._camera

        # crab at every env origin
        # Same recipe as your get_crab_cfg(): deep-copy CRAB_CFG, then set prim path, scale and spawn position.
        self._crab = None
        crab_cfg = None
        try:
            from copy import deepcopy

            from isaaclab_assets.robots.crab import CRAB_CFG

            crab_cfg = deepcopy(CRAB_CFG)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not import CRAB_CFG from isaaclab_assets.robots.crab ({exc})")

        if crab_cfg is not None:
            crab_cfg.prim_path = "/World/envs/env_.*/Crab"
            if os.path.isfile(self.cfg.crab_usd_path):
                crab_cfg.spawn.usd_path = self.cfg.crab_usd_path          # drone_crab/crab2.usd
            else:
                print(f"[warn] {self.cfg.crab_usd_path} not found -> keeping CRAB_CFG's own usd_path "
                      f"({crab_cfg.spawn.usd_path})")
            crab_cfg.spawn.scale = tuple(self.cfg.crab_scale)             # geometry only (default 0.01)
            z = self.cfg.crab_z_offset + 0.02          # small margin, the crab settles onto the ground
            if self.cfg.crab_auto_ground:
                z += _usd_ground_offset(crab_cfg.spawn.usd_path, self.cfg.crab_scale, crab_cfg.init_state.rot)
            crab_cfg.init_state.pos = (0.0, 0.0, z)    # joint init pose and ROTATION stay as in CRAB_CFG
            if self.cfg.crab_hold_pose:
                # stationary crab: a joint position controller holds the default standing pose
                crab_cfg.actuators = {
                    "hold": ImplicitActuatorCfg(
                        joint_names_expr=[".*"],
                        stiffness=self.cfg.crab_hold_stiffness,
                        damping=self.cfg.crab_hold_damping,
                    )
                }
            self._crab = Articulation(crab_cfg)
            self.scene.articulations["crab"] = self._crab
        else:
            print("[warn] using a static red box instead of the crab")
            spawn = sim_utils.CuboidCfg(
                size=tuple(self.cfg.crab_size),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.05, 0.05)),
            )
            spawn.func("/World/envs/env_.*/Crab", spawn, translation=(0.0, 0.0, self.cfg.crab_size[2] / 2.0))

        # ground + clone
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _read_mass(self) -> float:
        try:
            return float(self._robot.data.default_mass[0].sum())
        except Exception:
            return float(self._robot.root_physx_view.get_masses()[0].sum())

    def _read_inertia(self) -> torch.Tensor:
        try:
            data = self._robot.data
            link_inertia = data.default_inertia[0].reshape(-1, 3, 3).to(self.device).float()      # [B, 3, 3]
            inertia = link_inertia.sum(dim=0)
            try:
                # parallel-axis theorem about the whole vehicle's centre of mass (matters for a drone with an arm)
                m = data.default_mass[0].to(self.device).float()                                    # [B]
                pos = data.body_pos_w[0].to(self.device).float()                                    # [B, 3]
                com = (m.unsqueeze(-1) * pos).sum(dim=0) / m.sum()
                d = pos - com
                eye = torch.eye(3, device=self.device)
                inertia = inertia + (m.view(-1, 1, 1) * ((d * d).sum(-1).view(-1, 1, 1) * eye - d.unsqueeze(-1) * d.unsqueeze(-2))).sum(0)
            except Exception:  # noqa: BLE001
                pass
            diag = torch.diagonal(inertia).to(self.device).float()
            if bool((diag > 1e-8).all()) and bool((diag < 10.0).all()):
                return diag
        except Exception:
            pass
        return torch.tensor(self.cfg.inertia_fallback, device=self.device, dtype=torch.float32)

    def _euler(self):
        roll, pitch, yaw = euler_xyz_from_quat(self._robot.data.root_quat_w)
        return wrap_to_pi(roll), wrap_to_pi(pitch), wrap_to_pi(yaw)

    def _tip_pos(self) -> torch.Tensor:
        """World position [N, 3] of the end of the manipulator: mean of the tip bodies, plus tip_offset in the body frame."""
        d = self._robot.data
        pos = d.body_pos_w[:, self._tip_body_ids].mean(dim=1)
        if bool((self._tip_offset != 0).any()):
            pos = pos + quat_apply(d.root_quat_w, self._tip_offset.expand(pos.shape[0], 3))
        return pos

    # ------------------------------------------------------------------ control
    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev_actions[:] = self._actions
        self._actions = actions.clone().clamp(-1.0, 1.0)
        if self._walker is not None:
            self._walker.update(self.step_dt)       # crab walking policy, once per env step

    def _update_target(self):
        """Target point = the crab's current position (the crab walks). See target_on_crab for the height."""
        if self._crab is not None:
            self._target_w[:, :2] = self._crab.data.root_pos_w[:, :2]
            if self.cfg.target_on_crab:
                self._target_w[:, 2] = self._crab.data.root_pos_w[:, 2]
                return
        else:
            self._target_w[:, :2] = self._terrain.env_origins[:, :2]
        self._target_w[:, 2] = self._terrain.env_origins[:, 2] + (
            self.cfg.crab_size[2] / 2.0 if (self.cfg.target_on_crab and self._crab is None) else self.cfg.target_height
        )

    def _detect_crab(self):
        """Find the crab in the bottom-camera image, like CrabFollowEnv does, but batched on the GPU.

        HSV colour mask (any of cfg.crab_hsv_ranges) -> morphological close -> blob area and centroid.
        Returns (visible [N] bool, cx [N], cy [N] in pixels, area_frac [N]); also stores self.crab_mask [N,H,W].
        """
        c = self.cfg
        rgb = self._camera.data.output["rgb"][..., :3]
        rgb = rgb.float() / 255.0 if rgb.dtype == torch.uint8 else rgb.float()
        h, s, v = _rgb_to_hsv_cv(rgb)

        mask = torch.zeros_like(h, dtype=torch.bool)
        for lo, hi in c.crab_hsv_ranges:
            mask |= (
                (h >= lo[0]) & (h <= hi[0]) & (s >= lo[1]) & (s <= hi[1]) & (v >= lo[2]) & (v <= hi[2])
            )
        k = int(c.crab_morph_kernel)
        if k > 1:
            m = mask.float().unsqueeze(1)
            m = F.max_pool2d(m, k, 1, k // 2)          # dilate
            m = -F.max_pool2d(-m, k, 1, k // 2)        # erode  (= close)
            mask = m.squeeze(1) > 0.5

        mf = mask.float()
        area = mf.sum(dim=(1, 2))
        cx = (mf * self._px).sum(dim=(1, 2)) / area.clamp(min=1.0)
        cy = (mf * self._py).sum(dim=(1, 2)) / area.clamp(min=1.0)
        area_frac = area / float(IMG_H * IMG_W)
        visible = area_frac >= c.crab_min_area_frac
        self.crab_mask = mask
        return visible, cx, cy, area_frac

    def crab_stats(self) -> dict:
        """Diagnostics for env 0: is the crab walking, standing, and seen? (printed by test_env.py)"""
        out = {}
        if self._walker is not None:
            out.update(self._walker.stats())
        out["in_frame"] = bool(self.crab_visible_buf[0])
        out["centeredness"] = float(self.crab_centeredness[0])
        # what is being measured: tip->target decides success, body->target is only for comparison
        d = self._robot.data
        tip = self._tip_pos()[:1]
        tip_b = quat_apply(quat_conjugate(d.root_quat_w[:1]), tip - d.root_pos_w[:1])[0]
        out["tip_to_target"] = float(torch.linalg.norm(self._target_w[0] - tip[0]))
        out["body_to_target"] = float(torch.linalg.norm(self._target_w[0] - d.root_pos_w[0]))
        out["tip_forward"] = float(tip_b[0])          # tip position in the drone body frame (x forward ...
        out["tip_below_body"] = float(-tip_b[2])      # ... and how far below the body it hangs)
        return out

    def _apply_action(self):
        """Velocity command -> tilt command -> thrust + torques. Runs at every physics step (100 Hz)."""
        c = self.cfg
        d = self._robot.data
        roll, pitch, yaw = self._euler()
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        # velocity in the heading (yaw-aligned) frame
        v_w = d.root_lin_vel_w
        vx = cy * v_w[:, 0] + sy * v_w[:, 1]
        vy = -sy * v_w[:, 0] + cy * v_w[:, 1]
        vz = v_w[:, 2]

        a = self._actions
        cmd_vx = a[:, 0] * c.max_vel_xy
        cmd_vy = a[:, 1] * c.max_vel_xy
        cmd_vz = a[:, 2] * c.max_vel_z
        cmd_wz = a[:, 3] * c.max_yaw_rate

        g = self._gravity
        acc_x = c.kv_xy * (cmd_vx - vx)
        acc_y = c.kv_xy * (cmd_vy - vy)
        dt = self.cfg.sim.dt
        e_vz = cmd_vz - vz
        self._int_vz = (self._int_vz + e_vz * dt).clamp(-c.int_limit_z, c.int_limit_z)
        acc_z = c.kv_z * e_vz + c.ki_z * self._int_vz     # ki_z = 0 -> plain P control

        # ZYX Euler: thrust direction in heading frame = (cos(r) sin(p), -sin(r), cos(r) cos(p))
        pitch_des = torch.atan2(acc_x, torch.full_like(acc_x, g)).clamp(-c.max_tilt, c.max_tilt)
        roll_des = (-torch.atan2(acc_y, torch.full_like(acc_y, g))).clamp(-c.max_tilt, c.max_tilt)

        cos_tilt = (torch.cos(roll) * torch.cos(pitch)).clamp(min=0.5)
        thrust = (self._mass * (g + acc_z) / cos_tilt).clamp(min=0.0, max=c.thrust_to_weight * self._mass * g)

        w = d.root_ang_vel_b
        self._int_roll = (self._int_roll + (roll_des - roll) * dt).clamp(-c.int_limit_att, c.int_limit_att)
        self._int_pitch = (self._int_pitch + (pitch_des - pitch) * dt).clamp(-c.int_limit_att, c.int_limit_att)
        tau_x = self._inertia[0] * (c.kp_att * (roll_des - roll) + c.ki_att * self._int_roll - c.kd_att * w[:, 0])
        tau_y = self._inertia[1] * (c.kp_att * (pitch_des - pitch) + c.ki_att * self._int_pitch - c.kd_att * w[:, 1])
        tau_z = self._inertia[2] * (c.kd_yaw * (cmd_wz - w[:, 2]))

        self._thrust[:, 0, 2] = thrust
        self._moment[:, 0, 0] = tau_x
        self._moment[:, 0, 1] = tau_y
        self._moment[:, 0, 2] = tau_z
        self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)
        # rotors and arm/finger joints are held at their default pose (GraspEnv overrides this to drive the gripper)
        self._robot.set_joint_position_target(d.default_joint_pos.clone())

        if self._walker is not None:
            self._walker.apply()

    # ------------------------------------------------------------------ observations
    def _get_observations(self) -> dict:
        self._update_target()
        d = self._robot.data
        roll, pitch, yaw = self._euler()

        state = torch.cat(
            [
                self._actions,                       # previous input (stick command last applied)
                d.root_lin_vel_b / 2.0,
                d.root_ang_vel_b / 3.0,
                roll.unsqueeze(-1),
                pitch.unsqueeze(-1),
                torch.sin(yaw).unsqueeze(-1),
                torch.cos(yaw).unsqueeze(-1),
            ],
            dim=-1,
        )

        rgb = self._camera.data.output["rgb"][..., :3]
        rgb = rgb.float() / 255.0 if rgb.dtype == torch.uint8 else rgb.float()
        img = rgb.permute(0, 3, 1, 2).reshape(self.num_envs, -1)      # CHW, flattened

        rel = self._target_w - self._tip_pos()      # from the END OF THE MANIPULATOR, not the drone base
        c, s = torch.cos(yaw), torch.sin(yaw)
        rel_h = torch.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1], rel[:, 2]], dim=-1)
        height = (d.root_pos_w[:, 2] - self._terrain.env_origins[:, 2]).unsqueeze(-1)
        dist = torch.linalg.norm(rel, dim=1, keepdim=True)
        priv = torch.cat([rel_h / 5.0, height / 5.0, dist / 5.0], dim=-1)

        return {"policy": torch.cat([state, img], dim=-1), "critic": priv}

    # ------------------------------------------------------------------ rewards / dones
    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        d = self._robot.data
        dist = torch.linalg.norm(self._target_w - self._tip_pos(), dim=1)       # manipulator tip -> target
        progress = torch.where(self._prev_dist < 0, torch.zeros_like(dist), self._prev_dist - dist)   # none on the 1st step
        self._prev_dist = dist.clone()

        action_rate = torch.sum(torch.square(self._actions - self._prev_actions), dim=1)
        ang_vel = torch.sum(torch.square(d.root_ang_vel_b), dim=1)

        # ---- crab in frame? (same logic as CrabFollowEnv._compute_reward) ---------------------------------
        # visible + near the image centre -> positive; not detected in the image -> flat penalty.
        # The centre offset is converted to real metres with the pinhole model (offset_m = distance * px / focal_px),
        # so climbing higher cannot make the crab look "more centred" for free.
        visible, cx, cy, _ = self._detect_crab()
        roll, pitch, _ = self._euler()
        tilt = roll.abs() + pitch.abs()
        tilt_discount = (1.0 - (tilt - c.tilt_discount_start) / (c.tilt_discount_zero - c.tilt_discount_start)).clamp(0.0, 1.0)
        pix = torch.sqrt((cx - IMG_W / 2.0) ** 2 + (cy - IMG_H / 2.0) ** 2)
        # the pinhole model needs the distance from the CAMERA (it sits on the drone body), not from the manipulator tip
        cam_dist = torch.linalg.norm(self._target_w - d.root_pos_w, dim=1)
        offset_m = cam_dist * pix / self._focal_px
        centered = (1.0 - offset_m / c.tracking_offset_norm_m).clamp(0.0, 1.0) * tilt_discount
        tracking = torch.where(visible, c.tracking_scale * centered, torch.full_like(centered, -c.invisible_penalty))
        self.crab_visible_buf = visible
        self.crab_centeredness = torch.where(visible, centered, torch.zeros_like(centered))
        self._invisible_steps = torch.where(visible, torch.zeros_like(self._invisible_steps), self._invisible_steps + 1)

        return (
            c.progress_scale * progress
            + tracking
            - c.time_penalty
            - c.action_rate_scale * action_rate
            - c.ang_vel_scale * ang_vel
            + c.success_bonus * self.success_buf.float()
            - c.crash_penalty * self.crash_buf.float()
            - c.lost_penalty * self.lost_buf.float()
        )

    def _get_dones(self):
        self._update_target()
        c = self.cfg
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        pos = self._robot.data.root_pos_w
        dist = torch.linalg.norm(self._target_w - self._tip_pos(), dim=1)       # manipulator tip -> target
        dist_body = torch.linalg.norm(self._target_w - pos, dim=1)              # drone body -> target (out-of-bounds check)
        height = pos[:, 2] - self._terrain.env_origins[:, 2]
        roll, pitch, _ = self._euler()

        success = dist < c.success_radius
        crash = (
            (height < c.min_height)
            | (roll.abs() > c.max_tilt_terminate)
            | (pitch.abs() > c.max_tilt_terminate)
            | (dist_body > c.max_distance)
        ) & ~success

        lost = torch.zeros_like(success)
        if c.crab_lost_terminate:
            lost = (self._invisible_steps >= c.crab_lost_steps) & ~success & ~crash

        self.success_buf = success
        self.crash_buf = crash
        self.lost_buf = lost
        return success | crash | lost, time_out

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._all_ids
        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        if self.cfg.stagger_resets and len(env_ids) == self.num_envs:
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))

        n = len(env_ids)
        dev = self.device
        c = self.cfg
        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._invisible_steps[env_ids] = 0
        self._int_roll[env_ids] = 0.0
        self._int_pitch[env_ids] = 0.0
        self._int_vz[env_ids] = 0.0

        state = self._robot.data.default_root_state[env_ids].clone()
        origins = self._terrain.env_origins[env_ids]
        xy = (torch.rand(n, 2, device=dev) * 2.0 - 1.0) * c.spawn_xy_range
        z = c.spawn_z_range[0] + torch.rand(n, device=dev) * (c.spawn_z_range[1] - c.spawn_z_range[0])
        yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi

        state[:, 0:2] = origins[:, 0:2] + xy
        state[:, 2] = origins[:, 2] + z
        state[:, 3:7] = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), yaw)
        state[:, 7:] = 0.0

        self._robot.write_root_pose_to_sim(state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(state[:, 7:], env_ids)
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # crab back to the env origin with a random heading, joints at their default pose
        if self._crab is not None:
            crab_state = self._crab.data.default_root_state[env_ids].clone()
            crab_state[:, 0:3] += origins
            # IMPORTANT: keep CRAB_CFG's default orientation (it may stand the model upright, e.g. for a Y-up USD) and
            # only add a random WORLD yaw on top of it. Replacing it with a pure yaw laid the crab on its side.
            crab_yaw = (torch.rand(n, device=dev) * 2.0 - 1.0) * math.pi
            yaw_q = quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), crab_yaw)
            crab_state[:, 3:7] = quat_mul(yaw_q, crab_state[:, 3:7])
            crab_state[:, 7:] = 0.0
            self._crab.write_root_pose_to_sim(crab_state[:, :7], env_ids)
            self._crab.write_root_velocity_to_sim(crab_state[:, 7:], env_ids)
            self._crab.write_joint_state_to_sim(
                self._crab.data.default_joint_pos[env_ids], self._crab.data.default_joint_vel[env_ids], None, env_ids
            )
            self._walker.reset(env_ids)
            self._target_w[env_ids, :2] = crab_state[:, 0:2]
            if c.target_on_crab:
                self._target_w[env_ids, 2] = crab_state[:, 2]
            else:
                self._target_w[env_ids, 2] = origins[:, 2] + c.target_height
        else:
            self._target_w[env_ids, :2] = origins[:, 0:2]
            self._target_w[env_ids, 2] = origins[:, 2] + (c.crab_size[2] / 2.0 if c.target_on_crab else c.target_height)

        # The finger link poses are not valid until the first step after this reset, so there is no tip distance yet:
        # -1 = skip the progress reward on the first step.
        self._prev_dist[env_ids] = -1.0


def set_viewport_camera(prim_path: str) -> bool:
    """Make the GUI viewport look through the given camera prim (e.g. the drone's bottom camera)."""
    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
        if viewport is None:
            return False
        viewport.camera_path = prim_path
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] could not switch the viewport camera: {exc}")
        return False