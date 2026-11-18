"""Add a camera and lights to an already simulated USD animation."""
from pathlib import Path
import sys
from pxr import Gf, Usd, UsdGeom, UsdLux


def prepare_usd(path):
    stage = Usd.Stage.Open(str(Path(path).resolve()))
    camera = UsdGeom.Camera.Define(stage, "/Preview/Camera")
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(0.54, -0.32, 0.32), Gf.Vec3d(0.32, 0, 0), Gf.Vec3d(0, 0, 1)).GetInverse())
    camera.GetFocalLengthAttr().Set(35)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.001, 100))
    dome = UsdLux.DomeLight.Define(stage, "/Preview/Dome")
    dome.CreateIntensityAttr(700)
    sun = UsdLux.DistantLight.Define(stage, "/Preview/Key")
    sun.CreateIntensityAttr(2000)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-25, -35, 20))
    # Also correct files produced before the demo specified a debug-line radius.
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Capsule) and "native_tendons" in str(prim.GetPath()):
            UsdGeom.Capsule(prim).GetRadiusAttr().Set(0.00045)
    stage.SetTimeCodesPerSecond(stage.GetFramesPerSecond())
    data = dict(stage.GetRootLayer().customLayerData)
    data["simulation"] = "Newton native XPBD/VBD tendon animation; playback only, not PhysX dynamics"
    stage.GetRootLayer().customLayerData = data
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    prepare_usd(sys.argv[1])
