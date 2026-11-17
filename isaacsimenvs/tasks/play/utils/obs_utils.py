"""Observation assembly and step-shared geometry caches for Play."""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import convert_quat, quat_apply, quat_from_angle_axis, quat_mul


# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------


NUM_JOINTS: int = 29
NUM_FINGERTIPS: int = 5
NUM_KEYPOINTS: int = 4

# Policy was trained against the palm center, not the raw wrist body.
PALM_CENTER_OFFSET: tuple[float, float, float] = (-0.0, -0.02, 0.16)

# Shift fingertip body origins to the approximate pad centers.
FINGERTIP_OFFSET: tuple[float, float, float] = (0.02, 0.002, 0.0)

# Object-frame keypoint corners before scaling.
KEYPOINT_CORNERS: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (1, 1, -1),
    (-1, -1, 1),
    (-1, -1, -1),
)

OBS_FIELD_SIZES: dict[str, int] = {
    "joint_pos": NUM_JOINTS,
    "joint_vel": NUM_JOINTS,
    "prev_action_targets": NUM_JOINTS,
    "palm_pos": 3,
    "palm_rot": 4,
    "palm_vel": 6,
    "object_rot": 4,
    "object_vel": 6,
    "fingertip_pos_rel_palm": 3 * NUM_FINGERTIPS,  # 15
    "keypoints_rel_palm": 3 * NUM_KEYPOINTS,  # 12
    "keypoints_rel_goal": 3 * NUM_KEYPOINTS,  # 12
    "object_scales": 3,
    "closest_keypoint_max_dist": 1,
    "closest_fingertip_dist": NUM_FINGERTIPS,  # 5
    "lifted_object": 1,
    "progress": 1,
    "successes": 1,
    "reward": 1,
}


def compute_obs_dim(field_list) -> int:
    """Return total tensor dim for an ordered list of obs field names."""
    return sum(OBS_FIELD_SIZES[f] for f in field_list)


def _stack_obs_dict(obs_dict: dict[str, torch.Tensor], field_list) -> torch.Tensor:
    """Concatenate named tensors in config order."""
    return torch.cat(
        [obs_dict[f].reshape(obs_dict[f].shape[0], -1) for f in field_list],
        dim=-1,
    )


# ----------------------------------------------------------------------------
# Quaternion / keypoint helpers
# ----------------------------------------------------------------------------


def _perturb_quat(q_wxyz: torch.Tensor, max_deg: float) -> torch.Tensor:
    """Apply random-axis rotation noise to wxyz quaternions."""
    n = q_wxyz.shape[0]
    axis = torch.nn.functional.normalize(
        torch.randn(n, 3, device=q_wxyz.device), dim=-1
    )
    angle = torch.empty(n, device=q_wxyz.device).uniform_(
        -max_deg, max_deg
    ) * (math.pi / 180.0)
    dq = quat_from_angle_axis(angle, axis)
    return quat_mul(dq, q_wxyz)


def _apply_local_offset(
    pos_w: torch.Tensor,
    rot_wxyz: torch.Tensor,
    offset: tuple[float, float, float],
    batch_shape: tuple[int, ...],
) -> torch.Tensor:
    """Apply one local-frame offset to batched world poses."""
    offset_t = torch.as_tensor(offset, device=pos_w.device, dtype=pos_w.dtype)
    offset_t = offset_t.expand(*batch_shape, 3)
    shifted = quat_apply(
        rot_wxyz.reshape(-1, 4), offset_t.reshape(-1, 3)
    ).reshape(*batch_shape, 3)
    return pos_w + shifted


def _keypoints_world(
    center_pos: torch.Tensor,    # (N, 3)
    center_rot: torch.Tensor,    # (N, 4) wxyz
    kp_offsets: torch.Tensor,    # (N, K, 3)
) -> torch.Tensor:
    """Rotate + translate object-frame keypoints."""
    n_envs, k, _ = kp_offsets.shape
    rot_r = center_rot.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    offsets_r = kp_offsets.reshape(-1, 3)
    return center_pos.unsqueeze(1) + quat_apply(rot_r, offsets_r).reshape(n_envs, k, 3)


def _episode_start(env) -> torch.Tensor:
    return (env.episode_length_buf == 0) & (env._successes == env._start_successes)


def _sample_delay(
    queue: torch.Tensor,
    values: torch.Tensor,
    env,
    flush: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push current values into a rolling queue and sample per-env delay."""
    if flush is not None and flush.any():
        queue[flush] = values[flush].unsqueeze(1).expand(-1, queue.shape[1], -1)

    queue = torch.roll(queue, shifts=1, dims=1)
    queue[:, 0, :] = values
    idx = torch.randint(0, queue.shape[1], (env.num_envs,), device=env.device)
    delayed = queue[torch.arange(env.num_envs, device=env.device), idx]
    return queue, delayed


def _canonical_joint_obs(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return policy-order joint pos, vel, and previous targets."""
    perm = env._perm_lab_to_canon
    joint_pos_raw = env.robot.data.joint_pos[:, perm]
    joint_pos = (
        2.0 * (joint_pos_raw - env._joint_lower_canon)
        / (env._joint_upper_canon - env._joint_lower_canon)
        - 1.0
    )
    return joint_pos, env.robot.data.joint_vel[:, perm], env._prev_targets[:, perm]


# ----------------------------------------------------------------------------
# Step-shared intermediate values (feeds _get_dones + _get_rewards)
# ----------------------------------------------------------------------------


def compute_intermediate_values(env) -> None:
    """Update shared geometric state for rewards and terminations."""
    from .reward_utils import update_near_goal_steps  # local import to avoid cycle

    rew_cfg = env.cfg.reward
    term_cfg = env.cfg.termination
    env_origins = env.scene.env_origins

    obj_pos = env.object.data.root_pos_w - env_origins
    obj_rot = env.object.data.root_quat_w
    goal_pos = env.goal_viz.data.root_pos_w - env_origins
    goal_rot = env.goal_viz.data.root_quat_w

    ft_state = env.robot.data.body_state_w[:, env._fingertip_body_ids, :]
    ft_pos = ft_state[:, :, 0:3] - env_origins.unsqueeze(1)
    env._curr_fingertip_distances = torch.norm(
        ft_pos - obj_pos.unsqueeze(1), dim=-1
    )  # (N, 5)

    if rew_cfg.fixed_size_keypoint_reward:
        kp_offsets = env._keypoint_offsets_fixed
    else:
        kp_offsets = env._keypoint_offsets

    obj_kp = _keypoints_world(obj_pos, obj_rot, kp_offsets)
    goal_kp = _keypoints_world(goal_pos, goal_rot, kp_offsets)
    # Fingertip distance to the object's keypoint centroid (its geometric middle; the root can sit at one end).
    env._curr_fingertip_dist_center = torch.norm(ft_pos - obj_kp.mean(dim=1, keepdim=True), dim=-1)

    env._keypoints_max_dist = torch.norm(obj_kp - goal_kp, dim=-1).max(dim=-1).values

    # Legacy -1 sentinel: first observed value becomes closest-so-far.
    sentinel = env._closest_keypoint_max_dist < 0.0
    env._closest_keypoint_max_dist = torch.where(
        sentinel, env._keypoints_max_dist, env._closest_keypoint_max_dist
    )
    sentinel_ft = env._closest_fingertip_dist < 0.0
    env._closest_fingertip_dist = torch.where(
        sentinel_ft, env._curr_fingertip_distances, env._closest_fingertip_dist
    )

    if hasattr(env, "_keypoint_success_tolerance_m"):
        tol = env._keypoint_success_tolerance_m()
    else:
        tol = env._current_success_tolerance * rew_cfg.keypoint_scale
    env._near_goal = env._keypoints_max_dist <= tol
    _pc = getattr(env.cfg, "precise_assembly", None)
    _kr = float(getattr(_pc, "key_goal_rot_deg", 0.0)) if _pc is not None else 0.0
    if _kr > 0.0 and getattr(env, "_key", None) is not None:
        # A13: the task's own definition (orientation error and position error checked separately)
        env._near_goal = (env._key.rot_err <= _kr) & (env._key.pos_err <= float(getattr(_pc, "key_goal_pos_m", 0.015)))
    env._near_goal_steps = update_near_goal_steps(
        near_goal=env._near_goal,
        near_goal_steps=env._near_goal_steps,
        force_consecutive=term_cfg.force_consecutive_near_goal_steps,
    )
    env._is_success = env._near_goal_steps >= term_cfg.success_steps


# ----------------------------------------------------------------------------
# Observation builder (Phase D)
# ----------------------------------------------------------------------------


def _apply_object_state_dr(env, obj_pos, obj_rot, obj_linvel, obj_angvel):
    """Apply object-state delay and pose noise."""
    dr = env.cfg.domain_randomization
    state = torch.cat([obj_pos, obj_rot, obj_linvel, obj_angvel], dim=-1)
    env._object_state_queue, delayed = _sample_delay(
        env._object_state_queue, state, env, flush=_episode_start(env)
    )
    noisy_pos = delayed[:, 0:3] + torch.randn_like(delayed[:, 0:3]) * dr.object_state_xyz_noise_std
    noisy_rot = _perturb_quat(delayed[:, 3:7], dr.object_state_rotation_noise_degrees)
    noisy_vel = delayed[:, 7:13]
    return noisy_pos, noisy_rot, noisy_vel


def _apply_obs_delay(env, policy_tensor: torch.Tensor) -> torch.Tensor:
    """Apply per-env policy-observation delay."""
    env._obs_queue, delayed = _sample_delay(
        env._obs_queue, policy_tensor, env, flush=_episode_start(env)
    )
    return delayed


def build_observations(env) -> dict[str, torch.Tensor]:
    """Assemble actor-critic observations with obs-side DR."""
    dr = env.cfg.domain_randomization
    env_origins = env.scene.env_origins

    joint_pos, joint_vel, prev_targets_canon = _canonical_joint_obs(env)

    palm_state = env.robot.data.body_state_w[:, env._palm_body_id, :]  # (N, 13)
    palm_pos_w = palm_state[:, 0:3]
    palm_rot = palm_state[:, 3:7]  # wxyz (Isaac Lab convention)
    palm_vel = palm_state[:, 7:13]

    palm_center_pos_w = _apply_local_offset(
        palm_pos_w, palm_rot, PALM_CENTER_OFFSET, (env.num_envs,)
    )
    palm_pos = palm_center_pos_w - env_origins

    ft_state = env.robot.data.body_state_w[:, env._fingertip_body_ids, :]  # (N, 5, 13)
    ft_body_pos_w = ft_state[:, :, 0:3]
    ft_body_rot_w = ft_state[:, :, 3:7]  # wxyz

    ft_pos_w = _apply_local_offset(
        ft_body_pos_w,
        ft_body_rot_w,
        FINGERTIP_OFFSET,
        (env.num_envs, NUM_FINGERTIPS),
    )

    obj_pos = env.object.data.root_pos_w - env_origins
    obj_rot = env.object.data.root_quat_w  # wxyz
    obj_linvel = env.object.data.root_lin_vel_w
    obj_angvel = env.object.data.root_ang_vel_w
    obj_vel = torch.cat([obj_linvel, obj_angvel], dim=-1)

    goal_pos = env.goal_viz.data.root_pos_w - env_origins
    goal_rot = env.goal_viz.data.root_quat_w  # wxyz

    if dr.use_object_state_delay_noise:
        noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = _apply_object_state_dr(
            env, obj_pos, obj_rot, obj_linvel, obj_angvel
        )
    else:
        noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = obj_pos, obj_rot, obj_vel

    # A8 doorslip: actor sees the knob at its true position but unturned (its own turn about the spindle removed),
    # so object_rot / keypoints in the policy obs carry no knob angle; critic keeps the real pose.
    if bool(getattr(env.cfg.obs, "actor_unturned_knob", False)) and hasattr(env, "_knob_unturned_quat"):
        noisy_obj_rot = env._knob_unturned_quat()
        if bool(getattr(env.cfg.obs, "actor_unturned_pos", False)) and hasattr(env, "_knob_unturned_pos"):
            noisy_obj_pos = env._knob_unturned_pos()
    kp_offsets = env._keypoint_offsets * env._object_scale_multiplier.unsqueeze(1)
    obj_kp = _keypoints_world(obj_pos, obj_rot, kp_offsets)
    goal_kp = _keypoints_world(goal_pos, goal_rot, kp_offsets)
    noisy_obj_kp = _keypoints_world(noisy_obj_pos, noisy_obj_rot, kp_offsets)

    # Optional per-env yaw noise on the observed goal (world +Z about goal_pos).
    goal_yaw_obs_noise = getattr(env, "goal_yaw_obs_noise", None)
    if goal_yaw_obs_noise is not None and torch.any(goal_yaw_obs_noise != 0):
        z_axis = torch.tensor(
            [0.0, 0.0, 1.0], device=goal_rot.device, dtype=goal_rot.dtype
        ).unsqueeze(0).expand(env.num_envs, -1)
        yaw_q = quat_from_angle_axis(goal_yaw_obs_noise, z_axis)
        noisy_goal_rot = quat_mul(yaw_q, goal_rot)
        noisy_goal_kp = _keypoints_world(goal_pos, noisy_goal_rot, kp_offsets)
    else:
        noisy_goal_kp = goal_kp

    keypoints_rel_palm_clean = obj_kp - palm_pos.unsqueeze(1)
    keypoints_rel_palm_noisy = noisy_obj_kp - palm_pos.unsqueeze(1)
    keypoints_rel_goal_clean = obj_kp - goal_kp
    keypoints_rel_goal_noisy = noisy_obj_kp - noisy_goal_kp

    fingertip_pos_rel_palm = (
        (ft_pos_w - env_origins.unsqueeze(1)) - palm_pos.unsqueeze(1)
    )  # (N, 5, 3)

    object_scales_obs = env._object_scale_per_env * env._object_scale_multiplier

    # Policy obs use legacy Isaac Gym xyzw; internal math stays wxyz.
    palm_rot_xyzw = convert_quat(palm_rot, to="xyzw")
    obj_rot_xyzw = convert_quat(obj_rot, to="xyzw")
    noisy_obj_rot_xyzw = convert_quat(noisy_obj_rot, to="xyzw")

    obs_clean: dict[str, torch.Tensor] = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "prev_action_targets": prev_targets_canon,
        "palm_pos": palm_pos,
        "palm_rot": palm_rot_xyzw,
        "palm_vel": palm_vel,
        "object_rot": obj_rot_xyzw,
        "object_vel": obj_vel,
        "fingertip_pos_rel_palm": fingertip_pos_rel_palm,
        "keypoints_rel_palm": keypoints_rel_palm_clean,
        "keypoints_rel_goal": keypoints_rel_goal_clean,
        "object_scales": object_scales_obs,
        "closest_keypoint_max_dist": env._closest_keypoint_max_dist.unsqueeze(-1),
        "closest_fingertip_dist": env._closest_fingertip_dist,
        "lifted_object": env._lifted_object.float().unsqueeze(-1),
        "progress": torch.log(env.episode_length_buf.float() / 10.0 + 1.0).unsqueeze(-1),
        "successes": torch.log(env._successes.float() + 1.0).unsqueeze(-1),
        "reward": (env.reward_buf * 0.01).unsqueeze(-1),
    }
    if getattr(env, "_tactile", None) is not None:
        obs_clean["tactile"] = env._tactile.compute()
        env._last_tactile = obs_clean["tactile"]  # reused by the student obs this step
        if getattr(env, "_tactile_encoder", None) is not None:
            r = env._tactile_hr_res
            hr = env._tactile_hr.compute().view(-1, r, r)               # (N*5, r, r) in [0, 1]
            env._last_tactile_feat = env._tactile_encoder(hr).view(env.num_envs, -1)
        if getattr(env, "_tactile_flow", None) is not None:
            obs_clean["tactile_flow"] = env._tactile_flow.compute()
        if "tactile_slip" in OBS_FIELD_SIZES:
            # A8 11-25: gel shear proxy = sliding velocity of the object surface under each fingertip pad
            # (object point velocity at the fingertip minus fingertip velocity, fingertip frame), only while
            # that pad is in contact. Physical slip (what a marker-based gel sensor sees); /5 cm/s, clip +-3.
            from isaaclab.utils.math import quat_apply_inverse as _qai_s
            o = env.object.data
            fs = env.robot.data.body_state_w[:, env._fingertip_body_ids, :]          # (N, 5, 13)
            tp, tq, tv = fs[..., 0:3], fs[..., 3:7], fs[..., 7:10]
            ov = o.root_lin_vel_w[:, None] + torch.cross(o.root_ang_vel_w[:, None].expand_as(tp),
                                                         tp - o.root_pos_w[:, None], dim=-1)
            on = (obs_clean["tactile"].view(env.num_envs, 5, -1).amax(-1) > 0).float()[..., None]
            rel = _qai_s(tq.reshape(-1, 4), (ov - tv).reshape(-1, 3)).reshape(env.num_envs, 5, 3)
            obs_clean["tactile_slip"] = ((rel * on) / 0.05).clamp(-3.0, 3.0).reshape(env.num_envs, 15)
        if getattr(env, "_hand_skin", None) is not None:
            obs_clean["tactile_hand"] = env._hand_skin.compute()
            env._last_tactile_hand = obs_clean["tactile_hand"]
        from .sensing import add_sensing_obs

        add_sensing_obs(env, obs_clean)  # A4: optional force fields + student-facing touch buffers
        override = str(getattr(env.cfg.tactile, "policy_override", "none")).lower()
        # clean touch fields before any override (probes of what a zero-touch twin COULD have sensed)
        env._clean_touch = {k: obs_clean[k] for k in ("tactile", "tactile_hand", "tactile_flow", "tactile_slip") if k in obs_clean}
        for k in ("tactile", "tactile_hand", "tactile_flow", "tactile_slip", "tactile_wrench", "tactile_hand_wrench", "wrist_ft", "tip_ft"):
            if k not in obs_clean:
                continue
            if override == "zero":
                obs_clean[k] = torch.zeros_like(obs_clean[k])
            elif override == "random":
                obs_clean[k] = torch.rand_like(obs_clean[k])
            elif override != "none":
                raise ValueError(f"tactile.policy_override must be none|zero|random, got {override!r}")

    if "distractor_obs" in OBS_FIELD_SIZES and getattr(env, "distractors", ()):
        idx = getattr(env, "_obs_distractor_idx", None)
        bodies = env.distractors if idx is None else [env.distractors[i] for i in idx]
        d = torch.stack([b.data.root_pos_w for b in bodies], dim=1) - env_origins.unsqueeze(1)  # (N, K, 3)
        obs_clean["distractor_obs"] = torch.cat([d - palm_pos.unsqueeze(1), d - obj_pos.unsqueeze(1)], dim=-1)

    if "latch_hint" in OBS_FIELD_SIZES:
        n = env.num_envs
        if getattr(env, "unlock_angle", None) is not None and hasattr(env, "latch_hint_on"):
            m = env.latch_hint_on.float()
            th = env.unlock_angle / math.radians(90.0)
            if not bool(getattr(env.cfg.precise_assembly, "latch_hint_theta", True)):
                th = torch.zeros_like(th)
            obs_clean["latch_hint"] = torch.stack([th * m, m], dim=-1)
        else:
            obs_clean["latch_hint"] = torch.zeros(n, 2, device=env.device)

    if "latch_cue" in OBS_FIELD_SIZES:
        n = env.num_envs
        if hasattr(env, "latch_hint_on") and hasattr(env, "latch_open") and hasattr(env, "latch_in_window"):
            m = env.latch_hint_on.float()
            obs_clean["latch_cue"] = torch.stack([env.latch_in_window.float() * m, env.latch_open.float() * m, m], dim=-1)
        else:
            obs_clean["latch_cue"] = torch.zeros(n, 3, device=env.device)

    if "latch_state" in OBS_FIELD_SIZES and getattr(env, "_pih_joints", ()):
        n = env.num_envs
        if getattr(env, "unlock_angle", None) is not None and hasattr(env, "latch_open") and hasattr(env, "cb_joint_angle"):
            c = env.cfg.precise_assembly
            obs_clean["latch_state"] = torch.stack([
                env.unlock_angle / math.radians(90.0),
                env.latch_in_window.float(),
                env.latch_dwell.float() / max(1, int(c.latch_dwell_steps)),
                env.latch_open.float(),
                env.cb_joint_angle[int(c.latch_door_joint)] / math.radians(10.0)], dim=-1)
        else:
            obs_clean["latch_state"] = torch.zeros(n, 5, device=env.device)

    obs_noisy = dict(obs_clean)
    obs_noisy["object_rot"] = noisy_obj_rot_xyzw
    obs_noisy["object_vel"] = noisy_obj_vel
    obs_noisy["keypoints_rel_palm"] = keypoints_rel_palm_noisy
    obs_noisy["keypoints_rel_goal"] = keypoints_rel_goal_noisy
    if dr.joint_velocity_obs_noise_std > 0:
        obs_noisy["joint_vel"] = (
            joint_vel + torch.randn_like(joint_vel) * dr.joint_velocity_obs_noise_std
        )
    # A8: joint-position obs noise for the policy (critic keeps clean state): per-step Gaussian + per-episode per-joint
    # uniform bias (resampled on each env's first step), so the PD error (target - measured q) is a noisy force readout.
    jp_std = float(getattr(dr, "joint_position_obs_noise_std", 0.0))
    jp_bias = float(getattr(dr, "joint_position_obs_bias", 0.0))
    if jp_std > 0 or jp_bias > 0:
        jp = obs_clean["joint_pos"]
        if getattr(env, "_jp_bias", None) is None or env._jp_bias.shape != jp.shape:
            env._jp_bias = (torch.rand_like(jp) * 2.0 - 1.0) * jp_bias
        new_ep = env.episode_length_buf <= 1
        if bool(new_ep.any()):
            env._jp_bias[new_ep] = (torch.rand_like(env._jp_bias[new_ep]) * 2.0 - 1.0) * jp_bias
        obs_noisy["joint_pos"] = jp + env._jp_bias + torch.randn_like(jp) * jp_std

    # A8 real-robot joint sensing: fixed delay of the measured joint positions, then noise in degrees per joint.
    jd = int(getattr(dr, "joint_position_obs_delay_steps", 0))
    jdeg = float(getattr(dr, "joint_position_obs_noise_deg", 0.0))
    if jd > 0 or jdeg > 0:
        jp = obs_noisy["joint_pos"]
        if jd > 0:
            q = getattr(env, "_jp_delay_queue", None)
            if q is None or q.shape != (jp.shape[0], jd + 1, jp.shape[1]):
                q = jp.unsqueeze(1).repeat(1, jd + 1, 1)
            new_ep = env.episode_length_buf <= 1
            if bool(new_ep.any()):
                q[new_ep] = jp[new_ep].unsqueeze(1).expand(-1, jd + 1, -1)
            q = torch.roll(q, shifts=1, dims=1); q[:, 0] = jp
            env._jp_delay_queue = q
            jp = q[:, jd]
        if jdeg > 0:
            half = 0.5 * (env._joint_upper_canon - env._joint_lower_canon)   # rad -> normalized obs: divide by half range
            sd = torch.full_like(half, jdeg)
            adeg = float(getattr(dr, "joint_position_obs_noise_deg_arm", -1.0))
            if adeg >= 0.0:   # separate (finer) arm encoder noise: arm joints = canonical names without "left_"
                if getattr(env, "_canon_is_arm", None) is None:
                    from .reset_utils import JOINT_NAMES_CANONICAL as _JN
                    env._canon_is_arm = torch.tensor([not n.startswith("left_") for n in _JN], device=jp.device)
                sd = torch.where(env._canon_is_arm, torch.full_like(sd, adeg), sd)
            jp = jp + torch.randn_like(jp) * (sd * 3.141592653589793 / 180.0) / half.clamp(min=1e-6)
        obs_noisy["joint_pos"] = jp

    # A8 (A27 leak): palm / fingertip poses in the actor obs come from the sim exactly, so joint-sensing noise never
    # reached them. pose_obs_from_noisy_joints: push the same joint error (noisy, delayed reading - true q) through the
    # body Jacobians (first-order FK; ~exact at degree-scale errors) and rebuild palm_pos / palm_rot /
    # fingertip_pos_rel_palm / keypoints_rel_palm from it, like a real robot that only knows its joint encoders.
    if bool(getattr(dr, "pose_obs_from_noisy_joints", False)):
        half = 0.5 * (env._joint_upper_canon - env._joint_lower_canon)
        dq_c = (obs_noisy["joint_pos"] - obs_clean["joint_pos"]) * half
        dq = torch.zeros_like(dq_c)
        dq[:, env._perm_lab_to_canon] = dq_c
        J = env.robot.root_physx_view.get_jacobians()
        off = 1 if env.robot.is_fixed_base else 0

        def _dpose(bid, p_body, p_pt):
            d = torch.einsum("nij,nj->ni", J[:, int(bid) - off], dq)
            dw = d[:, 3:6]
            return d[:, 0:3] + torch.cross(dw, p_pt - p_body, dim=-1), dw

        dpalm, dw_palm = _dpose(env._palm_body_id, palm_pos_w, palm_center_pos_w)
        dft = torch.stack([_dpose(b, ft_body_pos_w[:, i], ft_pos_w[:, i])[0]
                           for i, b in enumerate(list(env._fingertip_body_ids))], dim=1)   # (N, 5, 3)
        ang = dw_palm.norm(dim=-1)
        axis = dw_palm / ang.clamp(min=1e-9).unsqueeze(-1)
        palm_rot_n = quat_mul(quat_from_angle_axis(ang, axis), palm_rot)
        obs_noisy["palm_pos"] = obs_noisy["palm_pos"] + dpalm
        obs_noisy["palm_rot"] = convert_quat(palm_rot_n, to="xyzw")
        obs_noisy["fingertip_pos_rel_palm"] = (obs_noisy["fingertip_pos_rel_palm"].reshape(dft.shape)
                                               + dft - dpalm.unsqueeze(1)).reshape(obs_noisy["fingertip_pos_rel_palm"].shape)
        obs_noisy["keypoints_rel_palm"] = (obs_noisy["keypoints_rel_palm"].reshape(dpalm.shape[0], -1, 3)
                                           - dpalm.unsqueeze(1)).reshape(obs_noisy["keypoints_rel_palm"].shape)
        env._pose_obs_err = dict(palm_mm=1000 * dpalm.norm(dim=-1), tip_mm=1000 * (dft - dpalm.unsqueeze(1)).norm(dim=-1),
                                 palm_deg=torch.rad2deg(ang))

    # A8 doorslip: actor-only blind fields (zeroed in the policy obs, critic keeps them; layout unchanged so a
    # checkpoint that saw them still loads), e.g. object_rot / keypoints_rel_* = the knob pose hidden from the actor.
    for f in tuple(getattr(env.cfg.obs, "actor_zero_fields", ()) or ()):
        if f in obs_noisy:
            obs_noisy[f] = torch.zeros_like(obs_noisy[f])
    state_tensor = _stack_obs_dict(obs_clean, env.cfg.obs.state_list)
    policy_tensor = _stack_obs_dict(obs_noisy, env.cfg.obs.obs_list)

    if dr.use_obs_delay:
        policy_tensor = _apply_obs_delay(env, policy_tensor)

    clip = env.cfg.obs.clamp_abs_observations
    policy_tensor = policy_tensor.clamp(-clip, clip)
    state_tensor = state_tensor.clamp(-clip, clip)

    return {"policy": policy_tensor, "critic": state_tensor}


def _student_proprio_dict(env) -> dict[str, torch.Tensor]:
    joint_pos, joint_vel, prev_targets_canon = _canonical_joint_obs(env)
    out = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "prev_action_targets": prev_targets_canon,
    }
    if getattr(env, "_tactile", None) is not None:
        # Computed once per step in build_observations; zeros before the first step.
        last = getattr(env, "_student_tactile", None)  # = _last_tactile unless an A4 sensing option is on
        last = last if last is not None else getattr(env, "_last_tactile", None)
        out["tactile"] = last if last is not None else torch.zeros(
            env.num_envs, OBS_FIELD_SIZES["tactile"], device=env.device
        )
    for f in ("tactile_hand", "tactile_wrench", "tactile_hand_wrench", "wrist_ft", "tip_ft"):
        v = getattr(env, f"_student_{f}", None)  # A4 sensing fields (present once the env has stepped)
        if v is not None:
            out[f] = v
    if getattr(env, "_tactile_encoder", None) is not None:
        last = getattr(env, "_last_tactile_feat", None)
        out["tactile_feat"] = last if last is not None else env._tactile_encoder._zero_feat_or_none(env.num_envs)
    return out


def _apply_student_tensor_delay(
    env,
    values: torch.Tensor,
    *,
    queue_attr: str,
    delay_max: int,
    enabled: bool,
) -> torch.Tensor:
    if not enabled or delay_max <= 0:
        return values

    flat_values = values.reshape(env.num_envs, -1)
    queue_len = max(1, int(delay_max))
    queue = getattr(env, queue_attr, None)
    expected_shape = (env.num_envs, queue_len, flat_values.shape[-1])
    if (
        queue is None
        or tuple(queue.shape) != expected_shape
        or queue.device != flat_values.device
        or queue.dtype != flat_values.dtype
    ):
        queue = flat_values.unsqueeze(1).expand(-1, queue_len, -1).clone()

    queue, delayed = _sample_delay(
        queue,
        flat_values,
        env,
        flush=_episode_start(env),
    )
    setattr(env, queue_attr, queue)
    return delayed.reshape_as(values)


def _apply_student_bundle_delay(
    env,
    student_obs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    cfg = env.cfg.student_obs
    if not cfg.use_student_obs_delay or cfg.student_obs_delay_max <= 0:
        return student_obs

    keys = [key for key in ("image", "proprio") if key in student_obs]
    flat_parts = [student_obs[key].reshape(env.num_envs, -1) for key in keys]
    sizes = [part.shape[-1] for part in flat_parts]
    packed = torch.cat(flat_parts, dim=-1)
    delayed = _apply_student_tensor_delay(
        env,
        packed,
        queue_attr="_student_obs_queue",
        delay_max=int(cfg.student_obs_delay_max),
        enabled=True,
    )

    out = dict(student_obs)
    offset = 0
    for key, size in zip(keys, sizes):
        tensor = student_obs[key]
        out[key] = delayed[:, offset : offset + size].reshape_as(tensor)
        offset += size
    return out


def build_student_observations(env) -> dict[str, torch.Tensor]:
    """Assemble optional image/proprio observations for distillation students."""
    cfg = env.cfg.student_obs
    if not cfg.enabled:
        raise RuntimeError(
            "cfg.student_obs.enabled is false; student observations are disabled."
        )

    proprio_fields = tuple(cfg.proprio_list)
    proprio_dict = _student_proprio_dict(env)
    unsupported = [field for field in proprio_fields if field not in proprio_dict]
    if unsupported:
        raise ValueError(
            f"Unsupported cfg.student_obs.proprio_list fields: {unsupported}. "
            f"Supported fields: {sorted(proprio_dict)}."
        )

    if proprio_fields:
        proprio = torch.cat(
            [proprio_dict[field].reshape(env.num_envs, -1) for field in proprio_fields],
            dim=-1,
        )
    else:
        proprio = torch.empty(env.num_envs, 0, device=env.device)

    student_obs = {"proprio": proprio}
    if cfg.image_enabled:
        from .scene_utils import read_student_camera_image

        image = read_student_camera_image(env)
        student_obs["image"] = _apply_student_tensor_delay(
            env,
            image,
            queue_attr="_student_camera_queue",
            delay_max=int(cfg.camera_delay_max),
            enabled=bool(cfg.use_camera_delay),
        )
    return _apply_student_bundle_delay(env, student_obs)


__all__ = [
    "NUM_JOINTS",
    "NUM_FINGERTIPS",
    "NUM_KEYPOINTS",
    "KEYPOINT_CORNERS",
    "OBS_FIELD_SIZES",
    "compute_obs_dim",
    "compute_intermediate_values",
    "build_observations",
    "build_student_observations",
]
