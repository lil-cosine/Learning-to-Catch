"""Print everything the grasp environment needs to know about the drone+arm USD.

    python scripts/inspect_drone_usd.py --headless
    python scripts/inspect_drone_usd.py --headless --usd /path/to/other.usd

Run it once and keep the output. It lists the bodies and joints (with limits), the total mass, whether the USD is
fixed to the world, and suggests the DRONE_* environment variables to set if the automatic arm detection is wrong.
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Inspect the drone+arm USD.")
parser.add_argument("--usd", type=str, default=os.environ.get("DRONE_ARM_USD", os.path.join(ROOT, "drone_crab", "iris_with_arm.usd")))
parser.add_argument("--steps", type=int, default=120, help="physics steps to let the drone settle before measuring")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    root_kwargs = dict(enabled_self_collisions=False)
    if "fix_root_link" in getattr(sim_utils.ArticulationRootPropertiesCfg, "__dataclass_fields__", {}):
        root_kwargs["fix_root_link"] = False
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd, articulation_props=sim_utils.ArticulationRootPropertiesCfg(**root_kwargs)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0)},
    )
    robot = Articulation(cfg)
    sim.reset()
    for _ in range(args.steps):
        robot.write_data_to_sim()
        sim.step()
        robot.update(0.01)

    d = robot.data
    print("\n" + "=" * 78)
    print(f"USD: {args.usd}")
    print(f"fixed base (cannot fly if True): {getattr(robot, 'is_fixed_base', 'unknown')}")
    try:
        masses = d.default_mass[0]
        print(f"total mass: {float(masses.sum()):.4f} kg")
    except Exception:  # noqa: BLE001
        masses = None

    print(f"\nBODIES ({len(robot.body_names)}), position relative to the first body:")
    base = d.body_pos_w[0, 0]
    for i, name in enumerate(robot.body_names):
        rel = (d.body_pos_w[0, i] - base).tolist()
        m = f"{float(masses[i]):.4f} kg" if masses is not None else "?"
        print(f"  [{i:2d}] {name:30s} mass {m:>10s}  rel pos ({rel[0]:+.3f}, {rel[1]:+.3f}, {rel[2]:+.3f})")

    print(f"\nJOINTS ({len(robot.joint_names)}):")
    lim = d.soft_joint_pos_limits[0]
    for i, name in enumerate(robot.joint_names):
        print(f"  [{i:2d}] {name:30s} default {float(d.default_joint_pos[0, i]):+.3f}   "
              f"limits [{float(lim[i, 0]):+.3f}, {float(lim[i, 1]):+.3f}]")

    rotor_re = re.compile("rotor|prop", re.IGNORECASE)
    arm = [n for n in robot.joint_names if not rotor_re.search(n)]
    print("\nAUTOMATIC CHOICE (what the grasp env will do with no settings):")
    print(f"  rotor joints held still : {[n for n in robot.joint_names if rotor_re.search(n)]}")
    print(f"  arm/gripper joints driven by the grip command: {arm}")
    print("\nIf that is wrong, set (before running the other scripts):")
    print("  export DRONE_ARM_JOINTS='finger.*'          # regex of the joints that open/close the gripper")
    print("  export DRONE_GRIPPER_BODIES='finger.*|palm' # regex of bodies whose mean position is the gripper centre")
    print("  export DRONE_GRIPPER_INVERT=1               # if 'closed' turns out to be the default pose")
    print("=" * 78)
    simulation_app.close()


if __name__ == "__main__":
    main()
