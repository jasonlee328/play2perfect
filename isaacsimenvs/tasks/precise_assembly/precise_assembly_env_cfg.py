"""Config for the peg-in-hole Play variant."""

from __future__ import annotations

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaacsimenvs.tasks.play.play_env_cfg import (
    AssetsCfg,
    PlayEnvCfg,
    _default_sim_cfg,
)


VALID_GOAL_MODES = (
    "preInsertAndFinal",
    "finalGoalOnly",
    "transportPreInsertFinal",
    # Fixtured-env-only mode: trajectory waypoints come from scenes.npz
    # (per-scene precomputed dense paths). Validation happens via the
    # fixtured env's _configure_problem override.
    "dense",
)


@configclass
class PreciseAssemblyAssetsCfg(AssetsCfg):
    object_name: str = "peg"
    object_urdf: str = "assets/urdf/peg_in_hole/peg/peg.urdf"
    receptive_urdf: str = "assets/urdf/peg_in_hole/holes/hole_tol0p5mm/hole_tol0p5mm.urdf"
    table_urdf: str = "assets/urdf/table_narrow.urdf"
    object_scale: tuple[float, float, float] = (6.25, 0.75, 0.5)
    num_assets_per_type: int = 1


@configclass
class PreciseAssemblyCfg:
    problem: str = "tight_insertion"
    # Multi-problem training/eval: env i gets multi_problems[i % K] (object, hole and goal-viz assets spawned
    # round-robin with MultiUsdFileCfg). All problems must share the insertion waypoints and hole_z_offset (true
    # for the fmb_* problems). Overrides `problem` when non-empty. Empty = single problem (legacy).
    multi_problems: tuple[str, ...] = ()
    goal_mode: str = "preInsertAndFinal"

    hole_x_range: tuple[float, float] = (-0.1875, 0.1875)
    hole_y_range: tuple[float, float] = (-0.1, 0.1)
    # Per-episode yaw randomization about +Z applied to the hole and to the
    # derived insertion goals. Range is symmetric: yaw ~ U(-range, +range).
    # Default 0.0 keeps legacy behavior (identity hole quat).
    hole_yaw_range_deg: float = 0.0

    goal_xy_obs_noise: float = 0.002
    # Per-episode yaw obs noise about world +Z applied to the observed goal
    # (insertion targets only). Range is symmetric: yaw_noise ~ U(-deg, +deg).
    # Default 0.0 keeps legacy behavior.
    goal_yaw_obs_noise_deg: float = 0.0
    random_goal_fraction: float = 0.0
    random_goal_max_successes: int = 5
    random_goal_curriculum_success_threshold: float = 2.0
    lift_bonus_fade_threshold: float = 2.0

    insertion_success_tolerance: float = 0.01
    # Eval scoring: reaching any later insertion waypoint (held success_steps steps)
    # counts it and every waypoint before it, instead of requiring them in order.
    # Leave off for training: it changes which goal the teacher sees.
    allow_goal_skip: bool = False
    # A skipped-to waypoint must also match its depth along the hole axis within
    # this (m). The keypoint tolerance alone barely sees depth (2.3 mm per quarter
    # turn), so without it pushing straight down would skip the turns.
    goal_skip_axial_tol: float = 0.003

    enable_retract: bool = True
    retract_reward_scale: float = 1.0
    retract_distance_threshold: float = 0.1
    retract_success_bonus: float = 1000.0
    retract_success_tolerance: float = 0.005
    # Eval: end the episode the first time the hand has retracted after the last goal, success or not. Success = the peg is
    # still within retract_success_tolerance of the final pose at that moment. Without it the episode runs on
    # and the hand can come back and knock the peg (or a later re-retract can count a tilted peg as success).
    end_on_retract: bool = False
    # With end_on_retract: the hand counts as retracted only when every fingertip is more than this far from the
    # peg's keypoint centroid AND no tactile pad has touched anything for retract_clear_steps steps.
    retract_min_fingertip_dist: float = 0.0
    retract_clear_steps: int = 10
    # How "still seated" is judged when the hand retracts. "keypoint": every peg keypoint within
    # retract_success_tolerance * keypoint_scale of the final waypoint (also checks rotation about the axis, ~±28° at
    # 1.5 cm). "depth": the peg root is at most retract_seated_axial_tol above the final waypoint along the hole axis,
    # within retract_seated_lateral_tol of it sideways, and tilted at most retract_seated_tilt_deg; rotation about
    # the hole axis is ignored (a seated peg that turns back rises with the thread, which the depth check catches).
    retract_seated_mode: str = "keypoint"
    retract_seated_axial_tol: float = 0.003
    retract_seated_lateral_tol: float = 0.003
    retract_seated_tilt_deg: float = 10.0

    # When True, the lift_rew / lift_bonus terms apply to insertion-only envs
    # (not only random-goal envs). Used by dense-trajectory experiments where
    # the policy needs explicit Z-progress shaping during the lift-in-place
    # prelude stage.
    force_lift_reward_active: bool = False

    # Terminate when the peg has slipped out of the gripper and is sitting on
    # the table. The check fires when (1) object z is within
    # ``dropped_on_table_z_margin`` of the table top AND (2) the mean
    # fingertip-to-object distance exceeds ``dropped_on_table_ft_distance``,
    # AND (3) the env is not in retract_phase (the deliberate finger-pull-away
    # would otherwise false-trigger this). Off by default — opt in per .sub.
    enable_dropped_on_table_term: bool = False
    dropped_on_table_z_margin: float = 0.05
    dropped_on_table_ft_distance: float = 0.15

    # Start episodes mid-task from a bank of recorded teacher states (npz from
    # dagger/record_start_states.py): robot joint state + targets, peg pose in
    # the hole frame, and the goal index reached. Each reset samples one entry;
    # the episode then continues from that goal. "" keeps the normal reset.
    start_state_file: str = ""
    # Clutter problems (Problem.distractors): per-step reward -= distractor_penalty_scale * the largest distractor
    # displacement from its reset pose (m); with terminate_on_disturb the episode ends once it exceeds
    # distractor_disturb_tol. Both off by default (and no effect on problems without distractors).
    distractor_penalty_scale: float = 0.0
    distractor_disturb_tol: float = 0.01
    terminate_on_disturb: bool = False
    # Clutter "stay in the box" mode: (xmin, xmax, ymin, ymax, zmax) in m, receptive frame. When set, the penalty and
    # termination above use how far the furthest distractor's root is outside this box (0 while inside) instead of
    # its displacement, so neighbours may be pushed around inside the bin but not lifted or dragged out of it.
    distractor_box: tuple[float, ...] = ()
    # Start-pose variation for clutter problems: (dx, dy, dz) half-widths in m, receptive frame. At every reset the
    # object and each distractor are shifted independently by U(-d, d) per axis from their receptive-frame poses
    # (sticks along their length: (0.02, 0, 0)); the object's goal poses move with it. () = off (old behaviour).
    start_shift_m: tuple[float, ...] = ()
    # Same as start_shift_m but ONE offset per env shared by the object and every distractor (moves the whole row,
    # e.g. sideways in the tray: (0, 0.006, 0)); added to the independent start_shift_m offsets.
    start_shift_group_m: tuple[float, ...] = ()
    # "Any one of identical objects" tasks (blind chopstick search): > 0 = once a distractor has risen this far (m)
    # above its reset pose while the object is still within 5 mm of its own, the two swap states (pose, velocity and
    # reset pose; the goals move to the new object), so lifting any one stick is lifting "the object". Identical
    # bodies only (same asset), so the swap is invisible to physics, cameras and touch.
    swap_lifted_distractor: float = 0.0
    # Privileged-free teacher obs: field "fixture_pose_rel_palm" (fixture position relative to the palm + its
    # quaternion wxyz, 7), added to obs_list and state_list.
    obs_fixture: bool = False
    # Blind teacher: actor-obs fields zeroed (critic unchanged), e.g. [object_rot,keypoints_rel_palm,
    # keypoints_rel_goal,object_scales,distractor_obs]; ramped in over blind_ramp_steps env steps (share of envs).
    blind_fields: tuple[str, ...] = ()
    blind_ramp_steps: int = 0
    # Dense "don't lift the neighbours" shaping: per-step reward -= distractor_lift_penalty_scale * the largest
    # distractor rise above its reset height beyond distractor_lift_slack (m). Sliding / rolling inside the bin is free.
    distractor_lift_penalty_scale: float = 0.0
    distractor_lift_slack: float = 0.005
    # Privileged teacher obs: each distractor's position relative to the palm and to the object (6 per distractor,
    # field "distractor_obs", added to obs_list and state_list). A checkpoint trained without it warm-starts with
    # the new inputs zero-initialized when P2P_NEW_OBS_FIELD=distractor_obs (train.py).
    obs_distractors: bool = False
    # > 0: feed only the obs_distractors_k distractors whose reset pose is nearest the object's start (kept in
    # problem order), so a policy trained with k neighbours can run on a layout with more. 0 = all of them.
    obs_distractors_k: int = 0
    # Curriculum over env steps (common_step_counter): the disturb tolerance shrinks linearly from
    # distractor_disturb_tol_start to distractor_disturb_tol, and the distractor penalties ramp from 0 to their
    # scales, over distractor_curriculum_steps. 0 = off (the final values from the start).
    distractor_curriculum_steps: int = 0
    distractor_disturb_tol_start: float = 0.10
    distractor_curriculum_offset_steps: int = 0  # added to common_step_counter (set on resume)
    # One-time reward subtracted when an episode ends because a distractor left the box / moved too far.
    distractor_disturb_terminal_penalty: float = 0.0
    # A1 hand force (physical, PhysX contact report on the object filtered to the robot's links): hand_force = sum over
    # robot links of |contact force on the object| (N; a two-finger pinch at N each reads 2N), every policy step, last
    # substep. Logged as extras hand_force_{mean,max}; per-episode max in self.hand_force_ep_max (evals). Upper-bound
    # rule: hand_force > crush_force (N, 0 = off) for crush_steps steps in a row = termination "crushed" (- crush_penalty).
    hand_force_sense: bool = False
    hand_force_scale: float = 0.5   # calibration of the PhysX force matrix (reads 2x on a flat contact)
    crush_force: float = 0.0
    crush_steps: int = 3
    crush_penalty: float = 200.0
    # Eval: pick bank entry (start_state_offset + env_id) % bank size instead of a random one, so trial i always
    # starts from the same state.
    start_state_sequential: bool = False
    start_state_offset: int = 0

    # Object / distractor rigid bodies: PhysX position iterations (4 = unchanged) and, when not None, the collision
    # rest offset (m, may be negative) of the object, distractor and receptive shapes (None: play scene_utils
    # _REST_OFFSET = 0). A pair rests at the sum of its two shapes' rest offsets.
    object_solver_position_iterations: int = 4
    object_rest_offset: float = 0.0   # 0.0 = the play default _REST_OFFSET (a None default rejects float overrides)

    # Official-style ("strict") success for the last goal, from the ContactBench sim's retrieve_top_cup_from_stack
    # verdict (force_bench appendix_tasks): the object upright (tilt < strict_max_tilt_deg) and every distractor
    # still where it was reset ("stack_remains_neat": reference point strict_ref_local (object frame, m; the cup's
    # base centre) within strict_neat_axis_tol sideways and strict_neat_step_tol vertically of its reset position,
    # tilt < strict_max_tilt_deg). "off" = old rule; "report" = old rule, but the checks at the moment the last goal
    # is credited are recorded (env._strict_at_success, for evals); "gate" = the last goal only counts while they hold.
    strict_success: str = "off"
    strict_max_tilt_deg: float = 3.0
    strict_neat_axis_tol: float = 0.002
    strict_neat_step_tol: float = 0.0015
    strict_ref_local: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Bin / fixture yaw centre (deg): yaw ~ hole_yaw_center_deg + U(-hole_yaw_range_deg, +hole_yaw_range_deg).
    hole_yaw_center_deg: float = 0.0
    # Table URDF override ("" = assets/urdf/table_narrow.urdf, 475 x 400 mm). collect uses table_collect.urdf (650 x 500).
    table_urdf: str = ""

    # A18 collect utensils (ContactBench task 7; tools/contactbench/collect_tasks.py, isaacsimenvs/tasks/precise_assembly
    # /collect.py). Slot 0 = the object, slots 1.. = distractors (problem.collect_json gives types / bin / rest poses).
    # Each reset: N ~ U{lo..hi} active utensils (slot 0 always), placed flat (rest pose) at random non-overlapping poses
    # in collect_region (table frame, m, centre xy), yaw ~ center +- range; the rest parked under the table. Success
    # (official task-2 rules): every active utensil's lowest point inside the bin's inner footprint and <= 10 mm above
    # the rim, all at rest (< 5 mm/s), no hand contact (pads + whole-hand skin) and palm slower than collect_palm_speed
    # for collect_clear_steps consecutive steps.
    collect: bool = False
    collect_n_range: tuple[int, ...] = ()            # () = the problem's n_range
    collect_n_curriculum_steps: int = 0             # > 0: max N ramps from collect_n_start_max to hi over these steps
    collect_n_curriculum_offset_steps: int = 0
    collect_n_start_max: int = 1
    collect_region: tuple[float, float, float, float] = (-0.27, 0.0, -0.10, 0.18)
    collect_yaw_center_deg: float = 90.0
    collect_yaw_range_deg: float = 45.0
    collect_yaw_rel_bin: bool = False               # True: start yaw centre = the bin's yaw (else collect_yaw_center_deg)
    collect_yaw_start_range_deg: float = -1.0       # >= 0: start half-range, ramps to collect_yaw_range_deg
    collect_yaw_ramp_steps: int = 0
    collect_yaw_offset_steps: int = 0
    collect_gap_m: float = 0.006
    collect_grid: list = None                       # [nx, ny]: utensils start in a random subset of an nx x ny grid of
                                                    # cells over collect_region (centres at the cell centres; A18 11-21:
                                                    # random sequential placement could not fit 10 knives)
    collect_grid_fallback: bool = False             # A18: a blocked active knife tries the other free cells before parking
    collect_grid_fallback_relax: bool = False       # A18: fallback 2nd pass with hand clearance 0 (keeps >= 6 knives)
    collect_grid_contiguous: bool = False           # A18: active knives in one run of adjacent cells, random start
    collect_time_penalty: float = 0.0               # A18: per-step cost once the episode is older than collect_time_penalty_after
    collect_time_penalty_after: int = 300
    collect_grid_jitter: list = (0.006, 0.008, 3.0)  # per-cell jitter: x m, y m, yaw deg (yaw around collect_yaw_center_deg)
    collect_hand_clear_m: float = 0.0               # > 0: no utensil footprint within this of a hand link (start pose, < 10 cm up)
    collect_pile_from_bin: bool = False             # A18 12-03: shift + rotate the whole pile by the bin's offset from collect_pile_bin_ref
    collect_pile_bin_ref: list = (0.55, 0.1, 90.0)  # reference bin pose (x m, y m, yaw deg) = zero pile offset
    collect_bin_margin_m: float = 0.03
    collect_drop_m: float = 0.0005
    collect_obs_slots: int = 8                      # collect_obs is padded to this many slots (same obs for all problems)
    collect_obs_last: bool = False                  # True: obs order ... tactile, tactile_hand, collect_obs (warm start
                                                    # from a tactile checkpoint); False (c1 / c3 runs): collect_obs first
    collect_clear_steps: int = 10
    collect_palm_speed: float = 0.05
    collect_contact_thresh: float = 0.0
    collect_rew_in: float = 100.0                   # potential per utensil in the bin
    collect_rew_lift: float = 20.0                  # potential for raising an out-of-bin utensil (up to collect_lift_h)
    collect_rew_carry: float = 40.0                 # potential for bringing a lifted (> 2 cm) utensil over the bin
    collect_rew_reach: float = 20.0                 # potential for a fingertip near the nearest out-of-bin utensil
    collect_rew_release: float = 50.0               # potential for fingertips away from the utensils once all are in
    collect_rew_place: float = 0.0                  # potential per held utensil lined up over the slot (align x along x across x low)
    collect_place_mode: str = "product"             # product | sum (sum of the 4 factors x near-bin gate: each pulls on its own)
    collect_place_align_pow: float = 8.0            # |cos yaw error| ** pow (10 deg 0.89, 25 deg 0.46, 45 deg 0.06)
    collect_place_along_d: float = 0.10             # COM offset along the bin axis where the term reaches 0
    collect_place_across_d: float = 0.04            # COM offset across the bin where the term reaches 0
    collect_place_h: float = 0.12                   # lowest point height above the rim where the term reaches 0
    collect_lift_h: float = 0.08
    collect_carry_d: float = 0.4
    collect_carry_align_pow: float = 0.0            # > 0: carry potential x (floor + (1-floor) |cos yaw err to slot|^pow)
    collect_carry_align_floor: float = 0.3
    collect_reach_d: float = 0.3
    collect_release_d: float = 0.08
    collect_success_bonus: float = 500.0
    collect_fall_penalty: float = 200.0
    collect_rew_pinch: float = 0.0                  # potential while thumb + another pad touch the same out-of-bin utensil
    collect_pinch_d: float = 0.025                  # fingertip (DP origin) to nearest utensil surface point, pinch test (m)
    collect_pinch_bonus: float = 0.0                # one-time per episode, first pinch
    # scooping (user 11-20: several utensils per carry, never one at a time)
    collect_fell_terminal: bool = True              # False: a utensil off the table leaves play (penalty), no end
    collect_scoop_mode: bool = False                # True: success = >= collect_success_min_in utensils held >= collect_scoop_h
                                                    # up (hand touching) for collect_clear_steps steps; no bin needed
    collect_scoop_h: float = 0.10
    collect_scoop_h_start: float = -1.0             # >= 0: curriculum start height, ramps to collect_scoop_h
    collect_scoop_min_start: int = 0                # > 0: curriculum start count, ramps to collect_success_min_in
    collect_scoop_ramp_steps: int = 0
    collect_scoop_clear_start: int = 0              # > 0: curriculum start for the consecutive held steps (-> clear_steps)
    collect_phi_ratchet: bool = False               # A18: shaping pays only new episode highs of the potential (drops free)
    collect_rew_hold: float = 0.0                   # scoop: potential x (consecutive held steps / steps needed), max 1
    collect_scoop_ramp_offset_steps: int = 0
    collect_scoop_hand_d: float = 0.04              # > 0: held = a surface point within this of a hand link origin
    collect_scoop_max_v: float = 0.5                #   and COM slower than this (m/s), instead of the tactile contact test
    collect_scoop_contact_mem: int = 10             # hand counts as touching if it touched utensils within this many steps
    collect_rew_scoop: float = 0.0                  # potential per utensil held >= collect_scoop_h up (hand touching)
    collect_success_min_in: int = 0                 # > 0: success = this many in the bin (at rest) + release, not all
    collect_deposit_bonus: float = 0.0              # k-th utensil into the bin in one visit earns (k-1) x this
    collect_scoop_target: bool = False              # object obs fields = centroid of the out-of-bin utensils (pile)
    collect_per_trip: int = 0                       # > 0: trip budget ceil(N / per_trip); more deposit trips = fail
    collect_trip_near_m: float = 0.15               # palm within this xy distance of the bin centre = one bin visit
    collect_rew_multi: float = 0.0                  # potential per utensil carried beyond the first, at the same time
    collect_multi_bonus: float = 0.0                # one-time bonus per new simultaneous-carry maximum above 1
    collect_trip_penalty: float = 200.0             # terminal penalty for going over the trip budget
    collect_lift_bonus: float = 0.0                 # one-time per utensil and episode, first lift > 2 cm out of the bin
    collect_bank_file: str = ""                     # start-state bank (record_collect_bank.py); "" = off
    collect_bank_frac: float = 0.0                  # share of resets that start from the bank
    collect_prefill_frac: float = 0.0               # share of (non-bank) resets with utensils already in the bin
    collect_prefill_max: int = 0                    # up to this many prefilled (ramps to 0)
    collect_prefill_ramp_steps: int = 0
    collect_prefill_offset_steps: int = 0
    collect_base_reward_scale: float = 0.0          # > 0: also add the play reward terms for slot 0 (fingertip approach,
                                                    # lift, keypoint toward its in-bin goal) times this scale


def _default_precise_assembly_sim_cfg() -> SimulationCfg:
    """Return a render-overlay-compatible sim cfg for teacher and student tasks."""
    sim_cfg = _default_sim_cfg()
    # UWLab partial-assembly defaults for tight insertion/contact-rich problems.
    # Keep this task's 60 Hz policy control cadence; these are only PhysX
    # solver/contact/buffer settings.
    sim_cfg.physx.solver_type = 1
    sim_cfg.physx.min_position_iteration_count = 1
    sim_cfg.physx.max_position_iteration_count = 192
    sim_cfg.physx.min_velocity_iteration_count = 0
    sim_cfg.physx.max_velocity_iteration_count = 1
    sim_cfg.physx.bounce_threshold_velocity = 0.02
    sim_cfg.physx.friction_offset_threshold = 0.01
    sim_cfg.physx.friction_correlation_distance = 0.0005
    sim_cfg.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
    sim_cfg.physx.gpu_total_aggregate_pairs_capacity = 2**23
    sim_cfg.physx.gpu_max_rigid_contact_count = 2**23
    sim_cfg.physx.gpu_max_rigid_patch_count = 2**23
    sim_cfg.physx.gpu_collision_stack_size = 2**31
    sim_cfg.render.rendering_mode = "performance"
    sim_cfg.render.antialiasing_mode = "Off"
    return sim_cfg


@configclass
class PreciseAssemblyEnvCfg(PlayEnvCfg):
    sim: SimulationCfg = _default_precise_assembly_sim_cfg()
    assets: PreciseAssemblyAssetsCfg = PreciseAssemblyAssetsCfg()
    precise_assembly: PreciseAssemblyCfg = PreciseAssemblyCfg()


__all__ = [
    "PreciseAssemblyEnvCfg",
    "PreciseAssemblyAssetsCfg",
    "PreciseAssemblyCfg",
    "VALID_GOAL_MODES",
]
