"""Peg-in-hole scene setup."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, UsdFileCfg, spawn_ground_plane

from isaacsimenvs.tasks.play.utils.scene_utils import (
    _bake_usd,
    _convert_urdf_to_usd,
    _log_scene_step,
    _materialize_env_prims,
    _robot_joint_drive_cfg,
    _build_object_scale_tensor,
    build_rigid_object_cfg,
    build_robot_articulation_usd_cfg,
    hide_goal_viz_for_student_camera,
    setup_student_camera,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _thread_offsets(env) -> dict:
    """Object + hole collision offsets (precise_assembly.thread_contact_offset > 0; else the global default)."""
    pa = env.cfg.precise_assembly
    if float(pa.thread_contact_offset) <= 0.0:
        return {}
    return dict(contact_offset=float(pa.thread_contact_offset), rest_offset=float(pa.thread_rest_offset))


def _asset_path(path: str | Path) -> str:
    asset_path = Path(path)
    if not asset_path.is_absolute():
        asset_path = REPO_ROOT / asset_path
    return str(asset_path)


def _pih_rigid_object_cfg(prim_path: str, usd_path: str) -> RigidObjectCfg:
    """Single-USD RigidObject spawn using `UsdFileCfg` (not `MultiUsdFileCfg`).

    Why bypass `MultiUsdFileCfg` even though our list has just one entry:
    `MultiUsdFileCfg` sets the global carb flag
    `/isaaclab/spawn/multi_assets=True`, which triggers IsaacLab's
    "varying assets" warning under `replicate_physics=True` and may take a
    slower clone path under the hood. `UsdFileCfg` keeps the regex
    prim_path (so the Articulation/RigidObject discovers all envs) but
    avoids the multi-asset carb branch.
    """
    return RigidObjectCfg(prim_path=prim_path, spawn=UsdFileCfg(usd_path=usd_path))


def _rigid_body_prim(stage, root: str):
    from pxr import Usd, UsdPhysics
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
    raise RuntimeError(f"no rigid body under {root}")


def _create_fixture_joints(env) -> None:
    """Problem.joints: one USD revolute joint per env between the fixture's body and the jointed body. The joint
    frame's z is the axis (frame 0 in the fixture, frame 1 = the same frame in the body at its reset pose, so the
    angle is 0 there); damping / stiffness are an angular drive (USD drive units are per degree); limits in degrees.
    Jointed bodies do not collide with the fixture (USD joint default)."""
    joints = getattr(env, "_pih_joints", ())
    if not joints:
        return
    import math
    import numpy as np
    import omni.usd
    from pxr import Gf, UsdPhysics

    def quat_z_to(axis):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        z = np.array([0.0, 0.0, 1.0])
        c = float(np.dot(z, a))
        if c > 1 - 1e-9:
            return Gf.Quatf(1.0, 0.0, 0.0, 0.0)
        if c < -1 + 1e-9:
            return Gf.Quatf(0.0, 1.0, 0.0, 0.0)
        v = np.cross(z, a); w = 1.0 + c
        n = math.sqrt(w * w + float(np.dot(v, v)))
        return Gf.Quatf(w / n, *(v / n).tolist())

    stage = omni.usd.get_context().get_stage()

    def set_local_pose(path, pos, q_wxyz):
        prim = stage.GetPrimAtPath(path)
        t, o = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
        if not (t and o):
            raise RuntimeError(f"{path} has no xformOp:translate / xformOp:orient")
        t.Set(Gf.Vec3d(*[float(v) for v in pos]))
        w, x, y, z = (float(v) for v in q_wxyz)
        o.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)) if "quatd" in str(o.GetTypeName()) else Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    # The joint's fixture end does not follow the kinematic fixture when a reset teleports it (the knob stayed at
    # the fixture's spawn pose), so jointed problems keep every env's fixture at one pose for the env's lifetime
    # (env._joint_hole_np, rel. to the env origin) and the prims start there: fixture + jointed body at their reset
    # poses before PhysX parses the joints.
    hole_np = getattr(env, "_joint_hole_np", None)
    if hole_np is not None:
        for i in range(env.num_envs):
            set_local_pose(f"/World/envs/env_{i}/Hole", hole_np[i], (1.0, 0.0, 0.0, 0.0))
            for j in joints:
                pose = env._joint_reset_pose_rel(j)
                root = "Object" if j.body == "object" else f"Distractor{int(j.body[10:])}"
                set_local_pose(f"/World/envs/env_{i}/{root}", np.asarray(pose[:3]) + hole_np[i]
                               + env._body_slot_offset_np(j.body, i),
                               (pose[6], pose[3], pose[4], pose[5]))
    for k, j in enumerate(joints):
        pose = env._joint_reset_pose_rel(j)
        p_b = Gf.Vec3d(*pose[:3]); q_b = Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6]))
        rot_b = Gf.Rotation(q_b)
        q0 = quat_z_to(j.axis)
        anchor = Gf.Vec3d(*j.anchor)
        # joint frame expressed in the body frame: inverse(body pose) * (anchor, q0)
        pos1 = rot_b.GetInverse().TransformDir(anchor - p_b)
        q1 = (q_b.GetInverse() * Gf.Quatd(q0.GetReal(), Gf.Vec3d(q0.GetImaginary())))
        body_root = "Object" if j.body == "object" else f"Distractor{int(j.body[10:])}"
        parent = getattr(j, "parent", "fixture")
        parent_root = "Hole" if parent == "fixture" else f"Distractor{int(parent[10:])}"
        pos0 = Gf.Vec3f(*j.anchor); rot0 = q0
        if parent != "fixture":
            # joint frame expressed in the parent body's frame (the parent at its reset pose)
            pp = env._pih_distractor_pose_rel[int(parent[10:])]
            p_p = Gf.Vec3d(*pp[:3]); q_p = Gf.Quatd(pp[6], Gf.Vec3d(*pp[3:6]))
            pos0 = Gf.Vec3f(Gf.Rotation(q_p).GetInverse().TransformDir(anchor - p_p))
            qq = q_p.GetInverse() * Gf.Quatd(q0.GetReal(), Gf.Vec3d(q0.GetImaginary()))
            rot0 = Gf.Quatf(qq)
        prismatic = getattr(j, "kind", "revolute") == "prismatic"
        for i in range(env.num_envs):
            b0 = _rigid_body_prim(stage, f"/World/envs/env_{i}/{parent_root}").GetPath()
            b1 = _rigid_body_prim(stage, f"/World/envs/env_{i}/{body_root}").GetPath()
            pos0_i = pos0
            if parent == "fixture":
                pos0_i = Gf.Vec3f(*(np.asarray(j.anchor, float) + env._body_slot_offset_np(j.body, i)).tolist())
            if prismatic:
                # key switch: slides along the axis, end stops lower_m / upper_m (m), linear spring + preload
                jp = UsdPhysics.PrismaticJoint.Define(stage, f"/World/envs/env_{i}/FixtureJoint{k}")
                jp.CreateBody0Rel().SetTargets([b0]); jp.CreateBody1Rel().SetTargets([b1])
                jp.CreateAxisAttr("Z")
                jp.CreateLocalPos0Attr(pos0_i); jp.CreateLocalRot0Attr(rot0)
                jp.CreateLocalPos1Attr(Gf.Vec3f(*pos1)); jp.CreateLocalRot1Attr(Gf.Quatf(q1))
                if j.lower_m is not None:
                    jp.CreateLowerLimitAttr(float(j.lower_m))
                if j.upper_m is not None:
                    jp.CreateUpperLimitAttr(float(j.upper_m))
                kk = float(j.stiffness) * float(getattr(env, "_button_k_scale", 1.0))
                pre = float(j.preload) * float(getattr(env, "_button_k_scale", 1.0))
                if kk or j.damping:
                    drive = UsdPhysics.DriveAPI.Apply(jp.GetPrim(), "linear")
                    drive.CreateTypeAttr("force")
                    # spring F = -k (x - x_t) with x_t = lower - preload / k: preload at the rest stop
                    tgt = float(j.lower_m or 0.0) - (pre / kk if kk else 0.0)
                    drive.CreateTargetPositionAttr(tgt); drive.CreateTargetVelocityAttr(0.0)
                    drive.CreateDampingAttr(float(j.damping)); drive.CreateStiffnessAttr(kk)
                continue
            jp = UsdPhysics.RevoluteJoint.Define(stage, f"/World/envs/env_{i}/FixtureJoint{k}")
            jp.CreateBody0Rel().SetTargets([b0]); jp.CreateBody1Rel().SetTargets([b1])
            jp.CreateAxisAttr("Z")
            jp.CreateLocalPos0Attr(pos0_i); jp.CreateLocalRot0Attr(rot0)
            jp.CreateLocalPos1Attr(Gf.Vec3f(*pos1)); jp.CreateLocalRot1Attr(Gf.Quatf(q1))
            if j.lower_deg is not None:
                jp.CreateLowerLimitAttr(float(j.lower_deg))
            unlock = getattr(env, "_unlock_deg_np", None)
            cbf = getattr(env, "_cbf", None)
            stiff, target = float(j.stiffness), 0.0
            if cbf is not None and k == int(env.cfg.precise_assembly.unlock_joint):
                # faithful door: end stop = this env's pinion stop; spring tau = tau0 + K theta toward the rest stop
                # (the lower limit) = a drive with stiffness K and its target tau0 / K beyond the rest stop
                el = bool(getattr(env.cfg.precise_assembly, "latch_cbf_elastic", False))
                # latch_cbf_elastic: the end stop is the env's implicit elastic stop; PhysX limit moved out of the way
                jp.CreateUpperLimitAttr(float(cbf["stop_deg"][i]) + (float(env.cfg.precise_assembly.latch_cbf_stop_back_deg)
                                                                     + 5.0 if el else 0.0))
                stiff = float(cbf["K"][i])
                target = -math.degrees(float(cbf["tau0"][i]) / stiff) + (float(j.lower_deg or 0.0))
            elif unlock is not None and k == int(env.cfg.precise_assembly.unlock_joint):
                # hidden unlock angle: this env's end stop = its theta + margin
                fixed = float(getattr(env.cfg.precise_assembly, "unlock_fixed_stop_deg", 0.0))
                jp.CreateUpperLimitAttr(fixed if fixed > 0.0 else
                                        float(unlock[i]) + float(env.cfg.precise_assembly.unlock_stop_margin_deg))
            elif j.upper_deg is not None:
                jp.CreateUpperLimitAttr(float(j.upper_deg))
            if j.damping or stiff:
                drive = UsdPhysics.DriveAPI.Apply(jp.GetPrim(), "angular")
                drive.CreateTypeAttr("force")
                drive.CreateTargetPositionAttr(float(target)); drive.CreateTargetVelocityAttr(0.0)
                drive.CreateDampingAttr(float(j.damping) * math.pi / 180.0)
                drive.CreateStiffnessAttr(stiff * math.pi / 180.0)
    print(f"[precise_assembly] created {len(joints)} fixture joint(s) x {env.num_envs} envs", flush=True)


def setup_scene(env) -> None:
    """Build robot, narrow table, dynamic hole fixture, object, goal, and light."""
    assets_cfg = env.cfg.assets
    setup_t0 = time.perf_counter()
    _log_scene_step(setup_t0, f"peg-in-hole setup start num_envs={env.num_envs}")

    env._tmp_asset_dir = tempfile.mkdtemp(prefix="precise_assembly_assets_")
    obj_urdfs = list(getattr(env, "_pih_object_urdf_abs_list", None) or [env._pih_object_urdf_abs])
    hole_urdfs = list(getattr(env, "_pih_receptive_urdf_abs_list", None) or [env._pih_receptive_urdf_abs])
    env._object_urdf_paths = [_asset_path(p) for p in obj_urdfs]
    env._hole_urdf_paths = [_asset_path(p) for p in hole_urdfs]
    env._table_urdf_paths = [_asset_path(assets_cfg.table_urdf)]

    usd_work_dir = Path(env._tmp_asset_dir) / "usd"
    bake_root = Path(env._tmp_asset_dir) / "baked_usd"
    usd_work_dir.mkdir(parents=True, exist_ok=True)

    multi = len(obj_urdfs) > 1
    object_usd_paths, goalviz_usd_paths, hole_usd_paths = [], [], []
    for k, (obj_urdf, hole_urdf) in enumerate(zip(obj_urdfs, hole_urdfs)):
        sfx = f"_{k}" if multi else ""
        object_raw_usd = _convert_urdf_to_usd(_asset_path(obj_urdf), usd_work_dir, fix_base=False)
        object_usd_paths.append(_bake_usd(
            object_raw_usd,
            bake_root,
            "object" + sfx,
            props=dict(
                kinematic_enabled=False,
                disable_gravity=False,
                max_depenetration_velocity=float(env.cfg.precise_assembly.object_max_depenetration_velocity),
                rb_solver_position_iterations=int(env.cfg.precise_assembly.object_position_iterations) or 4,
                rb_solver_velocity_iterations=0,
                articulation_enabled=False,
            ),
            **_thread_offsets(env),
        ))
        goalviz_usd_paths.append(_bake_usd(
            object_raw_usd,
            bake_root,
            "goalviz" + sfx,
            props=dict(
                kinematic_enabled=True,
                disable_gravity=True,
                articulation_enabled=False,
                rb_solver_position_iterations=4,
                rb_solver_velocity_iterations=0,
            ),
            collision_enabled=False,
        ))
        hole_usd_paths.append(_bake_usd(
            _convert_urdf_to_usd(_asset_path(hole_urdf), usd_work_dir / ("hole" + sfx), fix_base=False),
            bake_root,
            "hole" + sfx,
            props=dict(
                kinematic_enabled=True,
                disable_gravity=True,
                articulation_enabled=False,
                rb_solver_position_iterations=4,
                rb_solver_velocity_iterations=0,
            ),
            **_thread_offsets(env),
        ))

    distractor_usd_paths = []
    kin_d = {int(v) for v in env.cfg.precise_assembly.kinematic_distractors}
    stiff_d = {int(v) for v in env.cfg.precise_assembly.stiff_distractors}
    for k, d_urdf in enumerate(getattr(env, "_pih_distractor_urdf_abs", ()) or ()):
        distractor_usd_paths.append(_bake_usd(
            _convert_urdf_to_usd(_asset_path(d_urdf), usd_work_dir / f"distractor_{k}", fix_base=False),
            bake_root,
            f"distractor_{k}",
            props=dict(
                kinematic_enabled=k in kin_d,
                disable_gravity=k in kin_d,
                max_depenetration_velocity=1000.0,
                rb_solver_position_iterations=(int(env.cfg.precise_assembly.object_position_iterations) or 4)
                if k in stiff_d else 4,
                rb_solver_velocity_iterations=0,
                articulation_enabled=False,
            ),
        ))

    robot_usd_path = _bake_usd(
        _convert_urdf_to_usd(
            _asset_path(assets_cfg.robot_urdf),
            usd_work_dir,
            fix_base=True,
            self_collision=False,
            joint_drive=_robot_joint_drive_cfg(),
        ),
        bake_root,
        "robot",
        props=dict(
            disable_gravity=True,
            max_depenetration_velocity=1000.0,
            enabled_self_collisions=False,
            solver_position_iterations=8,
            solver_velocity_iterations=0,
        ),
        apply_physx_articulation=True,
    )
    table_usd_path = _bake_usd(
        _convert_urdf_to_usd(
            _asset_path(assets_cfg.table_urdf),
            usd_work_dir,
            fix_base=False,
        ),
        bake_root,
        "table",
        props=dict(
            kinematic_enabled=True,
            disable_gravity=True,
            articulation_enabled=False,
        ),
    )
    _log_scene_step(setup_t0, "converted object/hole/table URDFs")

    _materialize_env_prims(env)

    # Use UsdFileCfg (single USD path) instead of MultiUsdFileCfg.
    # precise_assembly is a single-geometry task (every env uses the same peg + hole +
    # table), so the multi-asset carb path is pure overhead — and it triggers
    # the noisy "Varying assets ... however replicate_physics is enabled"
    # warning under `replicate_physics=True`. The regex prim_path is kept so
    # Articulation / RigidObject discover all envs after clone.
    env.robot = Articulation(build_robot_articulation_usd_cfg(robot_usd_path))
    env.table = RigidObject(_pih_rigid_object_cfg("/World/envs/env_.*/Table", table_usd_path))
    if multi:
        # Round-robin over the env prims (same source-prim order for all three), so env i's object, hole and
        # goal viz are all asset i % K (see _build_object_scale_tensor for the per-env index).
        env.hole = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/Hole", hole_usd_paths))
        env.object = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/Object", object_usd_paths))
        env.goal_viz = RigidObject(build_rigid_object_cfg("/World/envs/env_.*/GoalViz", goalviz_usd_paths))
    else:
        env.hole = RigidObject(_pih_rigid_object_cfg("/World/envs/env_.*/Hole", hole_usd_paths[0]))
        env.object = RigidObject(_pih_rigid_object_cfg("/World/envs/env_.*/Object", object_usd_paths[0]))
        env.goal_viz = RigidObject(_pih_rigid_object_cfg("/World/envs/env_.*/GoalViz", goalviz_usd_paths[0]))
    env.distractors = tuple(
        RigidObject(_pih_rigid_object_cfg(f"/World/envs/env_.*/Distractor{k}", usd))
        for k, usd in enumerate(distractor_usd_paths)
    )
    _log_scene_step(setup_t0, f"spawned robot/table/hole/object/goalviz + {len(env.distractors)} distractors")

    spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    if multi:
        _build_object_scale_tensor(env, list(env._pih_object_scale_list), len(object_usd_paths))
        counts = torch.bincount(env._object_asset_index_per_env, minlength=len(object_usd_paths)).tolist()
        print(f"[precise_assembly] multi-problem: {list(env._pih_problem_names)} envs per asset {counts}",
              flush=True)
    else:
        env._object_scale_per_env = torch.tensor(
            env._pih_object_scale,
            device=env.device,
            dtype=torch.float32,
        ).expand(env.num_envs, -1).contiguous()
        env._object_asset_index_per_env = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.long
        )

    env.scene.articulations["robot"] = env.robot
    env.scene.rigid_objects["table"] = env.table
    env.scene.rigid_objects["hole"] = env.hole
    env.scene.rigid_objects["object"] = env.object
    env.scene.rigid_objects["goal_viz"] = env.goal_viz
    for k, body in enumerate(env.distractors):
        env.scene.rigid_objects[f"distractor{k}"] = body
    hide_goal_viz_for_student_camera(env)
    _log_scene_step(setup_t0, "registered assets with scene")

    # When replicate_physics=True, InteractiveScene.__init__ leaves
    # `_default_env_origins=None` and expects `clone_environments()` to
    # populate it later. That auto-call only fires inside
    # `_add_entities_from_cfg` (config-driven scenes). Our scene is
    # manually built, so we call it ourselves here. With
    # replicate_physics=False this is a no-op for env_origins (already
    # set in __init__).
    _create_fixture_joints(env)

    if env.scene._default_env_origins is None:
        env.scene.clone_environments(copy_from_source=False)
        _log_scene_step(setup_t0, "cloned environments (replicate_physics=True path)")

    # Student camera is set up AFTER the clone so every env path exists at
    # sensor-construction time. The TiledCamera/Camera spawn-cfg regex still
    # creates per-env prims correctly post-clone, and the RayCaster branch
    # can pre-create its Xform parent on each env explicitly.
    setup_student_camera(env)


__all__ = ["setup_scene"]
