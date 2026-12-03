from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app

import shutil
from pxr import Usd, UsdPhysics, PhysxSchema

src = "/home/baeden/Documents/testing/drone/drone_crab/iris_with_arm.usd"
dst = "/home/baeden/Documents/testing/drone/drone_crab/iris_with_arm_free.usd"
shutil.copy(src, dst)

stage = Usd.Stage.Open(dst)
old = stage.GetPrimAtPath("/vehicle")
new = stage.GetPrimAtPath("/vehicle/body")

# remember the solver settings from the old root
saved = {a.GetName(): a.Get() for a in old.GetAttributes()
         if a.GetName().startswith("physxArticulation:") and a.HasAuthoredValue()}

old.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
old.RemoveAPI(UsdPhysics.ArticulationRootAPI)

UsdPhysics.ArticulationRootAPI.Apply(new)
PhysxSchema.PhysxArticulationAPI.Apply(new)
for name, val in saved.items():
    attr = new.GetAttribute(name)
    if attr:
        attr.Set(val)

stage.GetRootLayer().Save()
print("saved", dst, "| carried over:", saved)
app.close()