# Drone → Crab: vision-based RL from demonstration (Isaac Lab)

A Crazyflie spawns in the air and has to fly to a crab on the ground. The policy only sees what you listed:
the **previous input**, the drone's **velocities and angles**, and the **image from the bottom camera**.
Demonstrations are flown by you with a **PS5 controller**, then a policy is trained by
**behaviour cloning → PPO fine-tuning with a demonstration loss**.

> **Status: written without being able to run it.** Expect a few small fixes on first launch. Step 3 (`test_env.py`)
> exists to flush those out before you spend time flying demos.

Targets **Isaac Lab 2.3.x / Isaac Sim 5.x** (your `isaaclab 0.50.5`, Python 3.11, is in that line).
Isaac Lab 3.0 would need a port (quaternion order, warp arrays, renamed writers).

---

## 1. How it works

```
PS5 teleop ──► data/demos.h5 ──► train_bc.py ──► runs/bc/bc_actor.pt ──► train_rl.py ──► runs/ppo/best_actor.pt ──► play.py
 (collect_demos.py)              (supervised)                            (PPO + demo loss)
```

| | |
|---|---|
| **Action** (4, in [-1, 1]) | stick-style velocity command `[vx, vy, vz, yaw_rate]` in the drone heading frame |
| **Why not raw thrust/torque?** | A human cannot fly a quadrotor on raw thrust+moments, and the demos would be garbage. A cascaded PD controller in `env.py` turns the velocity command into thrust + body torques at 100 Hz, so the sticks behave like a normal RC drone in "velocity mode". |
| **Actor input** | previous action (4), body linear velocity (3), body angular velocity (3), roll, pitch, sin/cos yaw (4), **160×120 RGB bottom image** |
| **Critic input** (training only) | actor state + privileged crab position/height/distance (asymmetric actor-critic; the actor never sees it) |
| **Bottom camera** | looks **straight down** (`DRONE_CAM_PITCH_DEG`, default 90), 160×120, ~60° horizontal FOV (focal 18 / aperture 20.955). Image *up* = drone nose, image *right* = drone right. |
| **Task** | spawn 3–6 m up and **almost straight above the crab** (≤0.5 m off in x/y), random yaw. Success = within 0.3 m of a point 0.3 m above the crab. Crash = ground, flipped, or >12 m away. |
| **Reward** | progress toward the crab + **crab-in-frame term** (below) − time/action/angular-velocity penalties; success bonus, crash penalty. |
| **Crab** | a **walking robot**: `drone_crab/crab2.usd` as an effort-controlled articulation, driven by a pretrained Ant-style walking policy (`drone_crab/crab.py`). It walks between random targets within 4 m of its start. It is reset to each env origin and the drone is randomised around it; the drone's goal point follows the crab. |

Observation layout and sizes live in `drone_crab/consts.py`.

## 2. Setup

```bash
source ~/Desktop/env_isaaclab/bin/activate        # your Isaac Lab environment (conda activate ... if it is conda)
pip install pygame h5py                           # gamepad + demo files (Pillow is already installed)
cd <wherever you unzipped>/drone_crab_rl
```

All scripts are run with plain `python` from that environment (no `./isaaclab.sh -p` needed) and find the
`drone_crab` package by themselves.

### The walking crab

The crab is built the same way as in your own `crab_usd_cfg.py` / `crab_rl_env.py` / `rl_agent_controller.py`:

* **Model:** your `CRAB_CFG` (`isaaclab_assets.robots.crab`) is deep-copied, pointed at `drone_crab/crab2.usd`
  (override with `export DRONE_CRAB_USD=/other/crab.usd`), scaled, and spawned at each env origin. Joint init pose,
  actuators etc. come from `CRAB_CFG`. If `CRAB_CFG` cannot be imported, a static red box is used.
* **Observations and actions** reuse the Isaac Lab code the crab was trained with: `CrabEnv._compute_intermediate_values`,
  `CrabEnv._get_observations` and `CrabEnv._apply_action` are called on a small stand-in object that carries the same
  attributes your `RlAnimalController` sets (heading axis +Y, `joint_gears`, `inv_start_rot`, targets, ...). Nothing is
  re-implemented, so the layout always matches your `CrabEnvCfg`.
* **Walking policy:** `drone_crab/crab_direct.pth` (override with `export DRONE_CRAB_POLICY=/path/file.pth`). Loaded
  formats: TorchScript, or an **rl_games** checkpoint (MLP actor + observation normalisation, ELU, clip_obs 5,
  clip_actions 1 – the Isaac Lab defaults; see `crab_policy_activation`, `crab_clip_obs`, `crab_clip_actions`). At
  startup a dry run checks the observation and action sizes. If the file can't be used, the crab stays passive and the
  message says why (for an unknown format it lists the checkpoint's keys). `export DRONE_CRAB_WALK=0` also keeps it
  passive.
* **Two separate scales:**
  * `crab_scale` (default **0.01**, or `export DRONE_CRAB_SCALE=...`) is the *geometry* scale of the model only.
  * the **action scale** is `CrabEnvCfg.action_scale × crab_action_scale_multiply`, with the multiplier at **100** like
    in your `crab_rl_env.py`. The startup line `action_scale = ... x 100.0 = ...` shows the effective value.
  Changing one never changes the other.
* **Grounding:** the USD actually used is measured and the crab spawns with its lowest point just above z = 0 (printed
  at startup). Nudge with `crab_z_offset`, or turn off with `crab_auto_ground=False`. Assumes +Z is up.
* **Walking targets:** the crab walks to random points within `crab_walk_radius` (4 m) of its start, picking a new one
  when it arrives (`crab_reach_dist`) or after `crab_retarget_s`. Your single-crab controller used a 10 m circle.
* **Physics rate and friction match the crab's training env:** `dt`, `decimation` and the ground/sim friction materials
  are copied from your `CrabEnvCfg`, so the walking policy runs at the rate it was trained at (the startup line
  `physics dt=... -> policy/crab rate ... Hz` shows it). `export DRONE_MATCH_CRAB_RATE=0` falls back to 100 Hz / 2.
  The drone controller works at either rate.
* **Orientation:** on every reset the crab keeps `CRAB_CFG`'s default orientation and only gets a random world yaw on
  top. (An earlier version replaced the orientation with a pure yaw, which can lay a model on its side.)
* **Check the startup printout** (`[CrabWalker] ...`): joint count and names, mass, action scale, heading axis, and the
  policy dry-run result.

**If the crab is limp, flopped or barely moves**, fly with `python scripts/test_env.py` and read the second status line
(`crab: policy ... |action| ... upright ...`):
* `policy NONE (crab is passive/limp)` → the `.pth` was not loaded; read the `[CrabWalker] WARNING` printed at startup.
* policy active but `upright` ≈ 0 or negative → it spawned/fell on its side: check the orientation lines above and the
  `lowest point ... lifting by ...` line.
* policy active, upright, but `|action|` ≈ 0 or speed ≈ 0 → the observations do not match what it was trained on
  (check heading axis, scale, action-scale multiplier, and `crab_clip_actions`).

### Crab detection in the camera image (the "in frame" reward)

Like `CrabFollowEnv`, the crab is found in the **image**: HSV colour mask → morphological close → blob area and
centroid. It is batched on the GPU for all environments, so the "largest connected component" is replaced by "all
matching pixels" (fine as long as nothing else in the scene has the crab's colour). Per step:

* crab detected → reward `tracking_scale × centred-ness × tilt-discount`, where the offset from the image centre is
  converted to **metres** with the pinhole model (`offset_m = distance × pixel_offset / focal_px`) and
  centred-ness = `1 − offset_m / 1.2`. Climbing does not make it easier, and heavy tilting fades the reward;
* crab not detected → `−invisible_penalty` every step.
* Optional: `export DRONE_LOST_TERMINATE=1` ends an episode after `crab_lost_steps` (25) steps without a detection
  (off by default, turn it on once detection is verified, otherwise a wrong colour range ends every episode).

**Tune the colour range first.** The defaults are your `CrabFollowEnv` ranges (`crab_hsv_ranges` in `DroneCrabEnvCfg`).
Note that your primary range `(175,45,75)-(100,255,255)` matches nothing in OpenCV (lower hue > upper hue), so only
`(0,58,79)-(5,255,255)` was active; it is replaced here by the red wrap-around `(175,45,75)-(180,255,255)` alongside it.
Fly with `python scripts/test_env.py --view fpv`, hover above the crab and press **Triangle**: `debug_frame.png` and
`debug_mask.png` are written. The crab should be white in the mask and nothing else. The status line also shows
`IN FRAME: yes/NO`.

The crab model is ~0.41 m long, so in the 160×120 image it is about 9 px wide from 6 m up (the focal length of 18 gives
~7 m of ground coverage at that height). For more pixels on the crab, raise `IMG_H`/`IMG_W` in `consts.py` (then re-collect
demos) or lower `spawn_z_range`. Adjust `target_height` if the crab ends up much taller or shorter than expected.

## 3. Step-by-step

### Step 1 – check the controller
Connect the DualSense (USB or Bluetooth), then:
```bash
python drone_crab/gamepad.py --check
```
Move each stick and press Square / Options. You should see the numbers change. The default `--layout linux` expects
right stick = axes 3, 4. If the **right stick moves axes 2, 3** instead, use `--layout sdl` in step 5
(button numbers differ too). If neither matches, edit `AXIS_LAYOUTS` / `BUTTON_LAYOUTS` at the top of
`drone_crab/gamepad.py`.

### Step 2 – try the environment
**Fly it yourself (nothing is recorded):**
```bash
python scripts/test_env.py                    # third-person camera
python scripts/test_env.py --view fpv         # through the drone's bottom camera
```
Same sticks as in Step 3. **Square** respawns, **Triangle** saves the 160×120 camera frame (`debug_frame.png`) and the
crab-detection mask (`debug_mask.png`), **Options** quits. The episode also restarts when you reach the crab, crash, or
hit the time limit (`--episode_time`, default 120 s). Two status lines print about once a second: the drone's height,
distance, speed and stick commands, and the crab's health (policy active, upright, speed) plus `IN FRAME: yes/NO`.

**Scripted smoke test (no controller needed):**
```bash
python scripts/test_env.py --auto --headless
```
Look for:
* `policy obs shape` = `[4, 57614]` (14 state + 3·120·160 image).
* The printed `mass` / `inertia` lines are sane (Crazyflie ≈ 0.027 kg, inertia ≈ 1e-5).
* **hover**: height roughly constant, speed ≈ 0.
* **+vx** → body x ≈ +2, **+vy** → body y ≈ +2 (left), **+vz** → ≈ +1.5, **+yaw** → ≈ +1.5 rad/s.
* `debug_frame.png` shows a **red blob on a grey/dark background**. A black or constant image means the camera is
  not rendering (see Troubleshooting).

### Step 3 – collect demonstrations (GUI)
```bash
python scripts/collect_demos.py --num_episodes 50 --layout linux
```
The viewport shows the **drone's bottom camera** – fly with that view only, because it is all the policy will have.
Image up is the nose: if the crab is at the top of the screen, push the right stick forward.

| Input | Action |
|---|---|
| right stick up/down | forward / back |
| right stick left/right | strafe left / right |
| left stick up/down | climb / descend |
| left stick left/right | yaw |
| **Square** | discard episode and restart |
| **Options** | stop and quit |

* An episode ends automatically when you reach the crab; only **successful** episodes are saved
  (`--keep_failed` to keep all). Idle frames before your first stick movement are trimmed.
* Collect **40–100** successful episodes from varied starts. Be consistent: climb/descend a bit, line up, then fly in.
  A smooth, repeatable style is much easier to clone than a clever one.
* Data accumulates in `data/demos.h5`; you can quit and add more later.
* `--view chase` gives a third-person camera for practice (don't record demos with it).

### Step 4 – behaviour cloning
```bash
python scripts/train_bc.py
```
Takes minutes on a GPU, does not need Isaac Sim. Output: `runs/bc/bc_actor.pt`.
Then **see how it flies**:
```bash
python scripts/play.py --checkpoint runs/bc/bc_actor.pt --num_envs 8 --episodes 40
```
Validation loss is only a proxy; the success rate here is the real number. Anything above ~20–30% is a good
starting point for RL. If it is near 0, collect more/cleaner demos before moving on.

### Step 5 – RL fine-tuning with demonstrations
```bash
python scripts/train_rl.py --headless --num_envs 32
```
What happens:
1. actor starts from the BC weights, exploration noise `std = e^-1.5 ≈ 0.22`;
2. first 20 iterations: only the critic learns (protects the BC policy from a random critic);
3. then PPO updates the policy while a **demonstration loss** (weight 1.0 → 0.0 over 300 iterations) keeps it near
   the pilot's behaviour. This is the DAPG-style "RL from demonstration".

Watch the `success` column. If it **drops** after the warm-up, lower `--lr` (e.g. `3e-5`) or raise `--bc_anneal`.
If it plateaus, make the demo loss fade more slowly. Checkpoints go to `runs/ppo/` (`best_actor.pt`, `latest.pt`).

### Step 6 – evaluate
```bash
python scripts/play.py --checkpoint runs/ppo/best_actor.pt --headless --num_envs 64 --episodes 200
python scripts/play.py --checkpoint runs/ppo/best_actor.pt --fpv          # watch it, through its own camera
```

## 4. Knobs you will probably touch (`DroneCrabEnvCfg` in `drone_crab/env.py`)

| Setting | Default | Meaning |
|---|---|---|
| `max_vel_xy / max_vel_z / max_yaw_rate` | 2.0 / 1.5 / 1.5 | full-stick speeds (changing them after collecting demos changes what the demos mean – re-collect) |
| `kv_xy, kv_z` | 3.0, 4.0 | velocity-loop gains: higher = snappier |
| `kp_att, kd_att` | 150, 20 | attitude-loop gains: lower if it oscillates, raise if it is mushy |
| `spawn_xy_range`, `spawn_z_range` | 0.5, (3.0, 6.0) | drone start: almost straight above the crab, 3–6 m up; widen once the policy works |
| `success_radius` | 0.3 | how close counts as "reached" |
| `crab_size`, `target_height` | 0.6×0.4×0.15, 0.3 | placeholder crab and where the target point sits |
| `tracking_scale`, `invisible_penalty` | 0.1, 0.1 | per-step reward for a centred crab / penalty when it is not detected in the image |
| `crab_hsv_ranges`, `crab_min_area_frac` | red ranges, 0.0003 | colour detection of the crab (tune with Triangle in `test_env.py`) |
| `IMG_H`, `IMG_W` (`consts.py`) | 120, 160 | camera resolution – changing it invalidates old demos |
| `tiled_camera.spawn.focal_length` | 18 | ~60° FOV; 10 would be ~92° (wider, fewer pixels on the crab) |

## 5. Troubleshooting

* **Drone tumbles / oscillates in `test_env.py`** – the inertia printed at start is probably off for your asset.
  Lower `kp_att`/`kd_att` (try 80/12) or set `inertia_fallback` and make `_read_inertia` return it.
* **Black / constant camera image** – the camera is not rendering. Make sure the script is not started with
  anything that disables cameras; `--enable_cameras` is forced on by the scripts. First frame after reset relies on
  `rerender_on_reset=True` in the cfg.
* **`AttributeError` on `write_root_pose_to_sim` or `default_mass`** – an API rename in your exact build. Paste the
  traceback and I will adjust (`default_mass` already falls back to `root_physx_view`).
* **Viewport does not switch to the drone camera** – you will see a `[warn]` line. Use `--view chase`.
* **"Gamepad init failed"** – nothing connected, or pygame missing in *this* environment. Run `--check` first.
* **Wrong stick does the wrong thing** – layout mismatch, see Step 1.
* **GPU out of memory in RL** – lower `--num_envs` (16 is fine).
* **Pegasus**: not used anywhere here. The controller is in `env.py` (`_apply_action`).

## 6. Notes on the method

* **Copycat problem.** Feeding the previous action to a cloned policy invites it to ignore the image and just repeat
  its last command. `train_bc.py` zeroes the previous action in 25 % of training samples and adds small state noise to
  fight this. If the BC policy drifts or freezes in sim, raise `--prev_action_dropout` to 0.5.
* **Compounding errors.** BC policies drift into states the pilot never visited. The PPO stage fixes much of this.
  The classic upgrade is **DAgger**: fly the policy, let yourself take over with the sticks when it goes wrong, and
  add those corrections to the dataset. Ask me if you want that mode added to `collect_demos.py`.
* **Augmentation.** Random image shift (±2 px) is used for the BC loss only; PPO sees clean images.
* **Time-outs** are bootstrapped through; success and crashes are true terminals.

## 7. Natural extensions

* **Harder crab behaviour** – faster walking, longer paths (`crab_walk_radius`), or a walking policy that flees the drone.
* **Domain randomisation** – ground colour/texture, lighting, crab colour, camera pose jitter, sensor noise.
* **Contrib multirotor** – `isaaclab_contrib` ships a `Multirotor` asset with thruster dynamics and geometric
  controllers (SO(3)); it could replace the hand-written controller if you want motor-level realism.

## 8. Grasp task: drone with arm grabs the crab and lifts it

Everything above is the *flight* task. The grasp task fine-tunes it for `iris_with_arm.usd` (a drone with a three-finger
arm). The crab is **stationary** for now (it holds its standing pose); switch `crab_walk=True` /
`crab_hold_pose=False` later for the dynamic crab.

**Setup**
1. Put `iris_with_arm.usd` in `drone_crab/` (or `export DRONE_ARM_USD=/path/iris_with_arm.usd`).
2. Run `python scripts/inspect_drone_usd.py --headless` **once** and read the output. It lists bodies, joints and
   limits, the total mass, and whether the USD is fixed to the world. The USD is binary, so I could only see the prim
   names `vehicle`, `body`, `rotor0`, `camera`, `arm`, `arm_2` and a referenced `three_finger_arm`; the joint names are
   discovered at runtime instead of hard-coded.
3. Automatic arm detection: joints matching `rotor|prop` are held still, **every other joint is driven by the grip
   command**. "Open" is the default joint position, "closed" is the joint limit farthest from it. Override with
   `DRONE_ARM_JOINTS` (regex of the finger/gripper joints), `DRONE_GRIPPER_BODIES` (regex of the bodies whose mean
   position is the gripper centre) and `DRONE_GRIPPER_INVERT=1` (if closed turns out to be the default pose).
4. The drone's thrust body is `body` (`body_name`); the bottom camera is a new prim `body/bottom_cam` at
   `DRONE_CAM_POS` (default `0.1,0,-0.05`, like your `DroneCamera`), looking straight down.

**Practice first (records nothing)**
```bash
python scripts/collect_grasp_demos.py --practice
```
Check, in the status line printed each second: `closure` follows the command (R2 closes, L2 opens), `gripper->crab`
shrinks as you approach, `grasped YES` appears when the crab is inside the closed gripper, and `crab lift` rises when
you climb. If the gripper closes the wrong way use `DRONE_GRIPPER_INVERT=1`. If the fingers are weak or the arm
jitters, tune `DRONE_ARM_STIFFNESS` / `DRONE_ARM_DAMPING` (defaults 50 / 5). Also check the startup lines
`[GraspEnv] ...`: they print the joint open/close targets, the gripper-centre bodies, and warn if the crab is too heavy
for the drone's payload.

**Record demonstrations**
```bash
python scripts/collect_grasp_demos.py --num_episodes 40
```
Controls are the flight sticks plus **R2 = squeeze to close the gripper, L2 = force open**. An episode succeeds when the
crab is lifted 0.30 m (`lift_target`) inside the closed gripper and held for 0.5 s; only successes are saved to
`data/grasp_demos.h5`. Square discards, Options quits, Triangle saves the camera frame and detection mask.

**Rewards** (on top of the flight penalties): progress of the **gripper** (not the drone body) toward the crab;
the in-frame tracking term, faded out near the crab where it leaves the view; closing the gripper is rewarded when the
crab is within `close_dist` (0.30 m) and **penalised while still far** (keep it open on approach); a per-step reward
while the crab is inside a closed gripper (`grasp_hold_reward`); a lift reward proportional to the crab's height gain
while grasped (`lift_scale`); a big bonus (`success_bonus` 30) for lift + hold. Crashing is penalised as before.

**Fine-tune the trained flight model**
```bash
# 1) behaviour cloning on the grasp demos, starting from your trained flight actor
python scripts/train_bc.py --task grasp --init_actor runs/ppo/best_actor.pt --lr 1e-4
# 2) PPO with the demonstration loss, in the grasp environment
python scripts/train_rl.py --task grasp --headless --num_envs 16
# 3) evaluate
python scripts/play.py --task grasp
```
`expand_actor` (in `drone_crab/models.py`) widens the flight actor: the new inputs (previous grip command, gripper
closure) start with zero weights and the new output (grip) starts "open", so right after widening the policy flies
exactly like the flight policy. The grasp state/actions keep the flight layout and only **append** the new entries
(see `drone_crab/consts.py`).

**Things that changed in the shared code for this**
* The controller has optional **integral terms** (`ki_att`, `ki_z`, off for the Crazyflie, on for the arm drone) because
  the arm moves the centre of mass off the thrust axis and a lifted crab is a payload that a pure P controller would
  sag under. The vehicle inertia now uses the parallel-axis theorem about the centre of mass.
* A stationary crab (`crab_hold_pose=True`) is held in its default pose by a joint position controller instead of
  going limp.

**Known risks (not testable without your files)**
* Arm joint discovery, the open/close direction and the gripper-centre are heuristics, check them with `--practice`.
* The crab's mass vs the drone's payload capacity: the startup line warns if lifting is impossible.
* Grasp physics depends on finger size/strength vs the 0.41 m crab; stiffness, friction and `grasp_dist` may need tuning.
* Grasp demos are incompatible with flight demos (different state/action sizes); they use a separate file.

## 9. Files

```
drone_crab/consts.py     sizes + observation layout            (no Isaac imports)
drone_crab/env.py        Isaac Lab env: Crazyflie, camera, crab, controller, rewards
drone_crab/crab.py       walking-crab controller (reuses your CrabEnv obs/action code + loads the .pth policy)
drone_crab/crab2.usd     your crab model (put it here)
drone_crab/crab_direct.pth  your walking-policy checkpoint (put it here, or set DRONE_CRAB_POLICY)
drone_crab/gamepad.py    PS5 reader (separate process) + --check tool
drone_crab/data.py       HDF5 demo writer/loader, obs splitting
drone_crab/models.py     CNN+state actor, privileged critic, random-shift augmentation
scripts/test_env.py      smoke test
scripts/collect_demos.py PS5 teleoperation recorder
scripts/train_bc.py      behaviour cloning
scripts/train_rl.py      PPO + demonstration loss
scripts/play.py          evaluation / viewing (--task grasp for the arm drone)
drone_crab/grasp_env.py  grasp task: drone with arm, gripper control, grasp/lift rewards
drone_crab/iris_with_arm.usd  your drone+arm model (put it here)
scripts/inspect_drone_usd.py  lists the drone+arm USD's bodies/joints/limits/mass (run once)
scripts/collect_grasp_demos.py  PS5 teleoperation recorder for the grasp task (--practice = no recording)
```