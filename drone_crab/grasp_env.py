"""Grasp task: a drone with a three-finger arm (iris_with_arm.usd) flies to the crab, grabs it and lifts it.

This is the flight environment (env.py) with a different vehicle and extra gripper control:

Action  (5, in [-1, 1])   [vx, vy, vz, yaw_rate, grip]; the first four are the SAME stick commands as before,
                          grip: -1 = open ... +1 = fully closed (PS5: R2 squeezes, L2 forces open).
Policy obs (flat vector)  [ state (16) | bottom-camera RGB ]  with  state = the 14 flight values, then
                          [ previous grip command, measured gripper closure (0 open ... 1 closed) ]
Critic obs (privileged)   the 5 flight values + [ crab position relative to the gripper (3), crab lift height (1),
                          grasped flag (1) ]

Arm joints are discovered at runtime (the USD is binary, its joint names are not known in advance):
  * rotor joints  = names matching cfg.rotor_joint_regex ("rotor|prop"); held still at their default position
  * arm/finger joints = every other joint, or those matching DRONE_ARM_JOINTS
  * "open" = the default joint position, "closed" = the joint limit farthest from it (DRONE_GRIPPER_INVERT=1 swaps this)
Run scripts/inspect_drone_usd.py once to see all joint/body names, then set DRONE_ARM_JOINTS /
DRONE_GRIPPER_BODIES if the automatic choice is wrong.

IMPORTANT: import this only AFTER AppLauncher has started the app.
"""
from __future__ import annotations

import os
import re

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.utils import configclass

from drone_crab.consts import GRASP_ACT_DIM, GRASP_OBS_DIM, IMG_H, IMG_W, STATE_DIM
from drone_crab.env import _DECIMATION, _PKG_DIR, _SIM_DT, DroneCrabEnv, DroneCrabEnvCfg, _quat_look_down

# bottom camera of the arm drone (a NEW prim, so it cannot clash with the "camera" prim already in the USD)
GRASP_FPV_CAMERA_PRIM = "/World/envs/env_0/Robot/body/bottom_cam"

_ARM_USD = os.environ.get("DRONE_ARM_USD", os.path.join(_PKG_DIR, "iris_with_arm_free.usd"))
# camera position in the body frame (x forward, y left, z up). Default = your DroneCamera offset, looking straight down.
_CAM_POS = tuple(float(v) for v in os.environ.get("DRONE_CAM_POS", "0.1,0.0,-0.05").split(","))


def _root_props() -> sim_utils.ArticulationRootPropertiesCfg:
    kwargs = dict(
        enabled_self_collisions=False,
        solver_position_iteration_count=16,     # grasping needs more solver iterations than free flight
        solver_velocity_iteration_count=4,
    )
    if "fix_root_link" in getattr(sim_utils.ArticulationRootPropertiesCfg, "__dataclass_fields__", {}):
        kwargs["fix_root_link"] = False         # the drone must float even if the USD has a root joint to the world
    return sim_utils.ArticulationRootPropertiesCfg(**kwargs)


@configclass
class GraspEnvCfg(DroneCrabEnvCfg):
    # ---- env / spaces
    # Time limit in POLICY STEPS (so stuck drones are reset instead of wallowing on the ground). The -0.5 keeps
    # ceil(episode_length_s / step_dt) at exactly max_episode_steps despite float rounding.
    max_episode_steps: int = 500
    episode_length_s = (max_episode_steps - 0.5) * _SIM_DT * _DECIMATION
    action_space = GRASP_ACT_DIM
    observation_space = GRASP_OBS_DIM

    # ---- the vehicle: your Iris with the three-finger arm. One PD actuator group for all joints: rotors are held at
    # their default pose, the arm joints are driven by the grip command (joint names are not needed up front).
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

    # ---- camera: straight down, mounted on the body
    tiled_camera: TiledCameraCfg = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/body/bottom_cam",
        offset=TiledCameraCfg.OffsetCfg(pos=_CAM_POS, rot=_quat_look_down(), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 60.0)
        ),
        width=IMG_W,
        height=IMG_H,
    )

    # ---- controller: integral terms for the off-centre arm mass and the lifted crab; more thrust headroom
    thrust_to_weight: float = 2.2
    ki_att: float = 40.0
    ki_z: float = 5.0
    min_height: float = 0.19
    # Termination limits (all count as a crash: episode ends with crash_penalty)
    max_height: float = 3.0           # metres above the ground: flying higher than this ends the episode
    arm_min_height: float = 0.0      # any link origin (arm, fingers, rotors, body) or the manipulator tip below this
                                      # height above the ground = the vehicle hit / clipped into the ground

    # ---- crab: stationary for now (it holds its standing pose); set crab_walk=True later for the dynamic crab
    crab_walk: bool = True
    crab_hold_pose: bool = False

    # ---- start: almost straight above the crab
    spawn_xy_range: float = 0.075
    spawn_z_range: tuple = (0.5, 0.5)
    max_distance: float = 12.0

    # ---- arm / gripper discovery
    rotor_joint_regex: str = os.environ.get("DRONE_ROTOR_JOINTS", "rotor|prop")
    arm_joint_regex: str = os.environ.get("DRONE_ARM_JOINTS", "")           # "" = every non-rotor joint
    # (the gripper / manipulator tip is defined in the base env: tip_body_regex + tip_offset, env vars
    #  DRONE_GRIPPER_BODIES and DRONE_TIP_OFFSET)
    gripper_invert: bool = os.environ.get("DRONE_GRIPPER_INVERT", "0") == "1"

    # ---- grasp geometry
    # TUNE THESE: in --practice mode put the crab between the open fingers and read "gripper->crab"; close_dist should be
    # about that value + 0.05, grasp_dist a bit larger. (env vars DRONE_CLOSE_DIST / DRONE_GRASP_DIST)
    # NOTE: grasp_dist must be LARGER than the "gripper->crab" reading you get with the crab held in the CLOSED fingers,
    # otherwise grasp_buf never fires and none of the grasp / lift rewards can ever pay.
    close_dist: float = float(os.environ.get("DRONE_CLOSE_DIST", "0.015"))   # closing is rewarded when closer than this
    grasp_dist: float = float(os.environ.get("DRONE_GRASP_DIST", "0.03"))   # crab this close to the gripper counts as "in the gripper"
    carry_min_lift: float = 0.03    # the crab must be lifted at least this far (m) to count as CARRIED (hover-closing does not)
    grasp_closure: float = 0.5      # closure fraction that counts as "closed"
    lift_target: float = 0.30       # the crab must be lifted this far (m) above where it stood ...
    hold_time_s: float = 0.5        # ... and held there for this long: that is the success condition

    # ---- rewards (the base flight rewards still apply: progress is measured gripper -> crab)
    # Success ENDS the episode, so its bonus must be worth more than everything the policy could keep collecting per step
    # by NOT finishing (discounted sum of the per-step carry rewards below is at most ~0.5 / (1 - gamma) = 50).
    success_bonus: float = 100.0
    # Discount factor used by the potential-based shaping terms below. Set this to the gamma of your PPO config.
    shaping_gamma: float = 0.99
    # Gripper shaping is POTENTIAL-BASED: phi = closure * (2 * zone - 1), where zone goes 0 -> 1 as the crab gets from
    # close_dist to grasp_dist of the gripper. phi is +1 fully closed on the crab, -1 fully closed far away, 0 when open.
    # The reward is the (discounted) CHANGE in phi, so closing near the crab pays, closing far away costs, opening is free
    # and any open/close or in/out cycle nets zero. It cannot be farmed by bobbing, so it can be large enough to matter.
    grip_close_scale: float = 4.0
    # Tracking (keep the crab in view) is an approach aid only. It pays MORE the farther away the drone is (it fades out
    # near the crab), so it must stay small or hovering high above the crab becomes a profitable way to wait.
    tracking_scale: float = 0.02
    invisible_penalty: float = 0.02
    # Dense reward for raising the crab, from the first millimetre (reward per metre of NEW crab height while it is held;
    # losing height is always penalised, so dropping and re-grabbing cannot be farmed). Lifting the full lift_target
    # pays about lift_progress_scale * lift_target = 9.
    lift_progress_scale: float = 30.0
    # Larger than the base env's 5: with only small per-step costs and no reward in sight, ending the episode early by
    # crashing must never look better than surviving (a 500-step episode of small costs adds up to about -10).
    crash_penalty: float = 25.0
    # ---- running out of time
    # One-off penalty on the step the max_episode_steps window ends without success. It is reduced in proportion to how
    # far the crab is lifted while held, so "almost made it" costs less than hovering. Keep it BELOW crash_penalty, or
    # crashing early would look better than timing out. (With gamma = 0.99 a penalty at step 500 is discounted to ~0.7%
    # at step 0, so the urgency ramp below is what makes the policy feel the clock during the whole episode.)
    timeout_penalty: float = 10.0
    # The per-step time_penalty (base env) grows linearly over the episode: it is time_penalty * (1 + time_ramp * t / T),
    # i.e. 1x at the start and (1 + time_ramp)x at the last step.
    time_ramp: float = 3.0
    grasp_hold_reward: float = 0.2  # per step while the crab is CARRIED (in a closed gripper AND lifted carry_min_lift)
    lift_scale: float = 0.3         # per step, x fraction of the lift target reached, while carrying


class GraspEnv(DroneCrabEnv):
    cfg: GraspEnvCfg

    def __init__(self, cfg: GraspEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device

        if getattr(self._robot, "is_fixed_base", False):
            raise RuntimeError(
                "The drone articulation is FIXED to the world (is_fixed_base=True), so it cannot fly. "
                "Run scripts/inspect_drone_usd.py; the USD probably has a fixed root joint to the world."
            )
        self._setup_arm()

        self._grip_cmd = -torch.ones(n, 1, device=dev)        # last applied grip command (-1 open ... +1 closed)
        self._prev_grip = -torch.ones(n, 1, device=dev)
        self._hold_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.ground_hit_buf = torch.zeros(n, dtype=torch.bool, device=dev)   # last crash: arm/rotor/body hit the ground
        self.too_high_buf = torch.zeros(n, dtype=torch.bool, device=dev)     # last crash: above max_height
        self.timeout_buf = torch.zeros(n, dtype=torch.bool, device=dev)      # last episode ended by the time limit (no success)
        self._hold_steps = max(1, int(round(cfg.hold_time_s / self.step_dt)))
        self._crab_rest_z = torch.full((n,), float("inf"), device=dev)
        self._grip_pos = torch.zeros(n, 3, device=dev)
        self._crab_p = torch.zeros(n, 3, device=dev)
        self._grip_dist = torch.ones(n, device=dev)
        self._closure_v = torch.zeros(n, device=dev)
        self._prev_grip_phi = torch.zeros(n, device=dev)     # gripper potential on the previous step (potential-based shaping)
        self._prev_lift = torch.zeros(n, device=dev)         # crab lift on the previous step (for the lift-progress reward)
        self.crab_lift = torch.zeros(n, device=dev)
        self.grasp_buf = torch.zeros(n, dtype=torch.bool, device=dev)

        # can the drone carry the crab at all?
        try:
            crab_mass = float(self._crab.data.default_mass[0].sum())
            capacity = (cfg.thrust_to_weight - 1.0) * self._mass
            print(f"[GraspEnv] crab mass {crab_mass:.3f} kg | drone mass {self._mass:.3f} kg | "
                  f"payload capacity at full thrust ~{capacity:.3f} kg")
            if crab_mass > 0.8 * capacity:
                print("[GraspEnv] WARNING: the crab is too heavy for the drone at this thrust_to_weight; lifting "
                      "will not work. Raise thrust_to_weight, or use a lighter crab.")
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ arm discovery
    def _setup_arm(self):
        robot, dev, c = self._robot, self.device, self.cfg
        joint_names = list(robot.joint_names)
        body_names = list(robot.body_names)
        rotor_re = re.compile(c.rotor_joint_regex, re.IGNORECASE)

        if c.arm_joint_regex:
            arm_re = re.compile(c.arm_joint_regex)
            ids = [i for i, nm in enumerate(joint_names) if arm_re.search(nm)]
        else:
            ids = [i for i, nm in enumerate(joint_names) if not rotor_re.search(nm)]
        if not ids:
            raise RuntimeError(
                f"No arm joints found. All joints: {joint_names}. Set DRONE_ARM_JOINTS to a regex that matches the "
                "arm/finger joints (run scripts/inspect_drone_usd.py to list them)."
            )
        self._arm_ids = torch.tensor(ids, dtype=torch.long, device=dev)

        limits = robot.data.soft_joint_pos_limits[0, ids].to(dev)
        default = robot.data.default_joint_pos[0, ids].to(dev)
        lower, upper = limits[:, 0], limits[:, 1]
        far = torch.where((lower - default).abs() > (upper - default).abs(), lower, upper)
        span = far - default
        bad = (~torch.isfinite(span)) | (span.abs() < 1e-6) | (span.abs() > 6.3)
        if bool(bad.any()):
            print("[GraspEnv] WARNING: no usable limit for joints "
                  f"{[joint_names[i] for i, b in zip(ids, bad.tolist()) if b]}; they will not move.")
            far = torch.where(bad, default, far)
        if c.gripper_invert:
            self._open_pos, self._close_pos = far, default
        else:
            self._open_pos, self._close_pos = default, far

        print(f"[GraspEnv] joints: {joint_names}")
        print(f"[GraspEnv] arm joints driven by the grip command: {[joint_names[i] for i in ids]}")
        print(f"[GraspEnv]   open  = {[round(v, 3) for v in self._open_pos.tolist()]}")
        print(f"[GraspEnv]   close = {[round(v, 3) for v in self._close_pos.tolist()]}  (invert={c.gripper_invert})")
        print(f"[GraspEnv] bodies: {body_names}")
        print(f"[GraspEnv] gripper tip bodies: {[body_names[i] for i in self._tip_body_ids.tolist()]} "
              f"+ offset {tuple(c.tip_offset)}")

    # ------------------------------------------------------------------ helpers
    def _closure(self) -> torch.Tensor:
        """Mean closure of the driven joints: 0 = open ... 1 = closed."""
        pos = self._robot.data.joint_pos[:, self._arm_ids]
        span = self._close_pos - self._open_pos
        moving = span.abs() > 1e-6
        safe = torch.where(moving, span, torch.ones_like(span))
        frac = ((pos - self._open_pos) / safe).clamp(0.0, 1.0) * moving.float()
        return frac.sum(dim=1) / moving.float().sum().clamp(min=1.0)

    def _gripper_pos(self) -> torch.Tensor:
        """End of the manipulator (finger bodies + tip_offset), defined in the base env."""
        return self._tip_pos()

    def _crab_pos(self) -> torch.Tensor:
        if self._crab is not None:
            return self._crab.data.root_pos_w
        origins = self._terrain.env_origins.clone()
        origins[:, 2] += self.cfg.crab_size[2] / 2.0
        return origins

    def _update_grasp_state(self):
        c = self.cfg
        self._grip_pos = self._gripper_pos()
        self._crab_p = self._crab_pos()
        self._grip_dist = torch.linalg.norm(self._crab_p - self._grip_pos, dim=1)
        self._closure_v = self._closure()
        self._crab_rest_z = torch.minimum(self._crab_rest_z, self._crab_p[:, 2])
        self.crab_lift = self._crab_p[:, 2] - self._crab_rest_z

        near = self._grip_dist < c.grasp_dist
        self.grasp_buf = near & (self._closure_v > c.grasp_closure)
        holding = (self.crab_lift > c.lift_target) & near & (self._closure_v > 0.3)
        self._hold_count = torch.where(holding, self._hold_count + 1, torch.zeros_like(self._hold_count))

    def crab_stats(self) -> dict:
        out = super().crab_stats()
        out.update(
            gripper_to_crab=float(self._grip_dist[0]),
            closure=float(self._closure_v[0]),
            crab_lift=float(self.crab_lift[0]),
            grasped=bool(self.grasp_buf[0]),
            hold_steps=int(self._hold_count[0]),
        )
        return out

    # ------------------------------------------------------------------ control
    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev_grip = self._grip_cmd.clone()
        self._grip_cmd = actions[:, 4:5].clamp(-1.0, 1.0)
        super()._pre_physics_step(actions[:, :4])          # the flight part is unchanged

    def _apply_action(self):
        super()._apply_action()                            # flight controller + crab
        g = (self._grip_cmd + 1.0) * 0.5                   # 0 = open ... 1 = closed
        target = self._robot.data.default_joint_pos.clone()    # rotors (and anything else) stay at their default
        target[:, self._arm_ids] = self._open_pos + g * (self._close_pos - self._open_pos)
        self._robot.set_joint_position_target(target)

    # ------------------------------------------------------------------ observations
    def _get_observations(self) -> dict:
        obs = super()._get_observations()
        pol = obs["policy"]
        state, img = pol[:, :STATE_DIM], pol[:, STATE_DIM:]
        extra = torch.cat([self._grip_cmd, self._closure().unsqueeze(-1)], dim=-1)
        obs["policy"] = torch.cat([state, extra, img], dim=-1)

        # privileged extras for the critic
        _, _, yaw = self._euler()
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        rel = self._crab_pos() - self._gripper_pos()
        rel_h = torch.stack([cy * rel[:, 0] + sy * rel[:, 1], -sy * rel[:, 0] + cy * rel[:, 1], rel[:, 2]], dim=-1)
        lift = (self._crab_pos()[:, 2] - torch.minimum(self._crab_rest_z, self._crab_pos()[:, 2])).unsqueeze(-1)
        obs["critic"] = torch.cat(
            [obs["critic"], rel_h / 2.0, lift / self.cfg.lift_target, self.grasp_buf.float().unsqueeze(-1)], dim=-1
        )
        return obs

    # ------------------------------------------------------------------ dones / rewards
    def _get_dones(self):
        self._update_target()
        self._update_grasp_state()
        c = self.cfg
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        pos = self._robot.data.root_pos_w
        height = pos[:, 2] - self._terrain.env_origins[:, 2]
        roll, pitch, _ = self._euler()
        dist_body = torch.linalg.norm(self._crab_p - pos, dim=1)

        # ground contact: the lowest link ORIGIN (body, rotors, arm, fingers) or the manipulator tip is at/below the
        # ground. Catches the arm digging into the floor, the drone resting on its arm, or a link clipping through.
        origin_z = self._terrain.env_origins[:, 2]
        lowest_link = (self._robot.data.body_pos_w[:, :, 2] - origin_z.unsqueeze(1)).min(dim=1).values
        tip_height = self._tip_pos()[:, 2] - origin_z
        ground_hit = (lowest_link < c.arm_min_height) | (tip_height < c.arm_min_height)
        too_high = height > c.max_height
        # physics blow-up (a joint or contact glitch): absurd velocities. End the episode instead of training on garbage.
        rd = self._robot.data
        blowup = (torch.linalg.norm(rd.root_ang_vel_b, dim=1) > 50.0) | (torch.linalg.norm(rd.root_lin_vel_w, dim=1) > 25.0) \
            | ~torch.isfinite(pos).all(dim=1)

        success = self._hold_count >= self._hold_steps
        crash = (
            (height < c.min_height)
            | ground_hit
            | too_high
            | blowup
            | (roll.abs() > c.max_tilt_terminate)
            | (pitch.abs() > c.max_tilt_terminate)
            | (dist_body > c.max_distance)
        ) & ~success

        self.ground_hit_buf = ground_hit & crash
        self.too_high_buf = too_high & crash
        self.success_buf = success
        self.crash_buf = crash
        # the 500-step window ran out without success or a crash (read by _get_rewards, which runs after _get_dones)
        self.timeout_buf = time_out & ~success & ~crash
        self.lost_buf = torch.zeros_like(success)
        return success | crash, time_out

    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        d = self._robot.data
        dist = self._grip_dist

        # progress of the GRIPPER toward the crab (first step after a reset has no previous distance)
        # Off while the crab is in the closed gripper: from then on distance-to-crab is no longer "approach", and lifting
        # off (where the crab can lag or slip for a few steps) must not be punished at progress_scale per metre.
        progress = torch.where(
            (self._prev_dist < 0) | self.grasp_buf, torch.zeros_like(dist), self._prev_dist - dist
        )
        self._prev_dist = dist.clone()

        action_rate = torch.sum(torch.square(self._actions - self._prev_actions), dim=1) \
            + torch.square(self._grip_cmd - self._prev_grip).squeeze(-1)
        ang_vel = torch.sum(torch.square(d.root_ang_vel_b), dim=1).clamp(max=100.0)   # bounded: a glitch must not wreck the critic

        # crab in frame (only matters while still approaching; fades out near the crab, where it leaves the view)
        visible, cx, cy, _ = self._detect_crab()
        roll, pitch, _ = self._euler()
        tilt = roll.abs() + pitch.abs()
        tilt_discount = (1.0 - (tilt - c.tilt_discount_start) / (c.tilt_discount_zero - c.tilt_discount_start)).clamp(0.0, 1.0)
        pix = torch.sqrt((cx - IMG_W / 2.0) ** 2 + (cy - IMG_H / 2.0) ** 2)
        offset_m = torch.linalg.norm(self._crab_p - d.root_pos_w, dim=1) * pix / self._focal_px
        centered = (1.0 - offset_m / c.tracking_offset_norm_m).clamp(0.0, 1.0) * tilt_discount
        far_w = ((dist - c.grasp_dist) / 0.7).clamp(0.0, 1.0)
        tracking = torch.where(visible, c.tracking_scale * centered, torch.full_like(centered, -c.invisible_penalty)) * far_w
        self.crab_visible_buf = visible
        self.crab_centeredness = torch.where(visible, centered, torch.zeros_like(centered))
        self._invisible_steps = torch.where(visible, torch.zeros_like(self._invisible_steps), self._invisible_steps + 1)

        # gripper: POTENTIAL-BASED shaping. phi = closure * (2 * zone - 1) is +1 when fully closed with the crab inside the
        # grasp zone, -1 when fully closed far from the crab, and 0 when open. The reward is gamma * phi' - phi, so closing
        # on the crab pays, closing far away costs, and any cycle (open/close, in/out of the zone) nets zero: there is
        # nothing to farm by bobbing or by hovering with a closed gripper. This gives the policy a real gradient toward
        # closing once the crab is between the fingers, which the old one-off "best closure" bonus (max +1 per episode)
        # did not.
        closure = self._closure_v
        zone = ((c.close_dist - dist) / max(c.close_dist - c.grasp_dist, 1e-3)).clamp(0.0, 1.0)
        phi_grip = closure * (2.0 * zone - 1.0)
        grip_r = c.grip_close_scale * (c.shaping_gamma * phi_grip - self._prev_grip_phi)
        self._prev_grip_phi = phi_grip.clone()

        # the crab only counts as grasped for reward purposes once it has really come off the ground
        carrying = (self.grasp_buf & (self.crab_lift > c.carry_min_lift)).float()
        grasp_r = c.grasp_hold_reward * carrying
        lift_r = c.lift_scale * (self.crab_lift / c.lift_target).clamp(0.0, 1.0) * carrying

        # Dense lift shaping: paid for every bit of crab height gained while it is held (closed gripper, close to it),
        # so there is a gradient from the very first millimetre of lift. Height LOST is always penalised.
        d_lift = self.crab_lift - self._prev_lift
        self._prev_lift = self.crab_lift.clone()
        lift_prog = c.lift_progress_scale * torch.where(d_lift > 0.0, d_lift * self.grasp_buf.float(), d_lift)

        # time pressure: the per-step cost ramps up over the episode, and running out of the window without success costs
        # a one-off penalty that is waived in proportion to how far the held crab was lifted. (A timeout is a truncation,
        # so the critic only sees this penalty coming if it can tell how much time is left; see the t_frac note in the
        # reply, or the ramp alone will do most of the work.)
        t_frac = self.episode_length_buf.float() / self.max_episode_length
        hold_frac = (self.crab_lift / c.lift_target).clamp(0.0, 1.0) * self.grasp_buf.float()
        timeout_r = c.timeout_penalty * (1.0 - hold_frac) * self.timeout_buf.float()

        return (
            c.progress_scale * progress
            + tracking
            + grip_r
            + grasp_r
            + lift_r
            + lift_prog
            - c.time_penalty * (1.0 + c.time_ramp * t_frac)
            - c.action_rate_scale * action_rate
            - c.ang_vel_scale * ang_vel
            + c.success_bonus * self.success_buf.float()
            - c.crash_penalty * self.crash_buf.float()
            - timeout_r
        )

    # ------------------------------------------------------------------ reset
    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        ids = self._all_ids if (env_ids is None or len(env_ids) == self.num_envs) else env_ids
        self._grip_cmd[ids] = -1.0
        self._prev_grip[ids] = -1.0
        self._hold_count[ids] = 0
        self._crab_rest_z[ids] = float("inf")
        self._prev_grip_phi[ids] = 0.0      # the gripper starts open, so its potential is 0
        self._prev_lift[ids] = 0.0
        self._prev_dist[ids] = -1.0         # sentinel: no progress reward on the first step