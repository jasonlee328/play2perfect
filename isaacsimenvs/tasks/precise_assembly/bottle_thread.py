"""ContactBench task 19 "put bottle cap onto bottle" on the REAL printed thread (A39, 2026-12-04).

No joint and no software stop: the cap is a free rigid body on the bottle's SDF thread (assets from FoundationTouch
tools/contactbench/bottle_thread_tasks.py, problems cb_bthread2_r<rr>). This module only MEASURES the official
success criterion (ContactBench sim ``_kit_thread.py``, task 19) and pays the rewards; nothing pushes or holds the cap.

Success (official, adapted):
  1. seated: cap COM within ``bthread_seat_tol_m`` (0.3 mm, official SEAT_GAP_MAX) of its own seated height and its
     axis within ``bthread_tilt_max_deg`` (2 deg, official TILT_MAX_DEG) of the bottle axis;
  2. released: every fingertip farther than ``bthread_clear_dist`` from the cap centre with no fingertip touch for
     ``bthread_clear_steps`` policy steps (official: hand opened and retreated 70 mm);
  3. holding probe (official PROBE_TAU 10 mN m, T_PROBE 1 s each way, STATIONARY_DEG 1): an external torque on the
     cap about the bottle axis, loosen-way then tighten-way; the cap must turn < ``bthread_probe_max_deg`` in each half
     and still be seated at the end. Only a preloaded cap passes (a seated but loose cap spins away: probe checked).
  If the hand comes back (a fingertip within the clear distance or any touch) the probe is aborted and restarts once
  the hand is clear again. Probe failed = termination ``loose`` (the cap was not tight); probe passed = success.
  The official tightening torque (150 mN m) and stall are not measured separately: they are what puts the preload
  in that the probe then finds (the official verdict re-measures the preload the same way after release).
The actor never sees the cap's spin about the bottle axis (``bthread_hide_spin``): a round cap's rotation is not
visible to a camera; its height and tilt stay observable (with the usual object-pose noise / delay).
"""

from __future__ import annotations

import json
import math

import torch
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul


def _twist_angle(q_rel: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Signed rotation angle (rad) of the relative quaternion q_rel (wxyz) about the unit axis (twist part)."""
    w = q_rel[:, 0]
    v = (q_rel[:, 1:] * axis).sum(-1)
    s = torch.sign(w + 1e-12)
    return 2.0 * torch.atan2(v * s, (w * s).clamp(min=0.0))


def swing_only(q: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """q (wxyz) with its twist about the world axis removed (swing-twist decomposition: q = swing * twist)."""
    v = (q[:, 1:] * axis).sum(-1, keepdim=True) * axis
    tw = torch.cat([q[:, :1], v], dim=-1)
    tw = tw / tw.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    return quat_mul(q, quat_conjugate(tw))


class BottleThread:
    def __init__(self, env):
        self.env = env
        c = env.cfg.precise_assembly
        self.c = c
        n, dev = env.num_envs, env.device
        from .scene_utils import _asset_path  # noqa: F401  (import check)
        from evaluation.problems.contactbench.objects import ASSETS_DIR
        meta = json.loads((ASSETS_DIR / "meta.json").read_text())
        names = env._pih_problem_names
        seat = torch.tensor([meta["problems"][nm]["layout"]["seated_pose_own"][:3] for nm in names], device=dev)
        revs = torch.tensor([float(meta["problems"][nm]["layout"]["revs"]) for nm in names], device=dev)
        idx = getattr(env, "_object_asset_index_per_env", None)
        idx = torch.zeros(n, dtype=torch.long, device=dev) if idx is None else idx.to(dev).long()
        self.seat_rel = seat[idx]                               # (n, 3) cap COM when seated, fixture frame
        self.revs = revs[idx]
        z = torch.zeros(n, device=dev)
        self.clear_cnt = torch.zeros(n, dtype=torch.long, device=dev)
        self.probe_t = torch.zeros(n, dtype=torch.long, device=dev)       # 0 = not probing, k = k-th probe step
        self.q_probe0 = torch.zeros(n, 4, device=dev); self.q_probe0[:, 0] = 1.0
        self.rot_loosen = z.clone()
        self.seated = torch.zeros(n, dtype=torch.bool, device=dev)
        self.seated_ep = torch.zeros(n, dtype=torch.bool, device=dev)
        self.success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.loose = torch.zeros(n, dtype=torch.bool, device=dev)
        self.just_seated = torch.zeros(n, dtype=torch.bool, device=dev)
        self.gap = z.clone(); self.tilt = z.clone()
        self.phi_prev = None
        self.probe_starts = z.clone()                           # per episode, for logging
        print(f"[bthread] {len(names)} variant(s) {list(names)}; revs per env sample {self.revs[:8].tolist()}; "
              f"seat tol {c.bthread_seat_tol_m * 1e3:.2f} mm, tilt {c.bthread_tilt_max_deg} deg, probe "
              f"{c.bthread_probe_Nm * 1e3:.1f} mN m x {c.bthread_probe_steps} steps each way, hide spin "
              f"{c.bthread_hide_spin}", flush=True)

    # ----------------------------------------------------------------------------------------------------------------
    def axis_w(self) -> torch.Tensor:
        hq = self.env.hole_quat_wxyz
        z = torch.zeros_like(hq[:, 1:]); z[:, 2] = 1.0
        return quat_apply(hq, z)

    def reset(self, env_ids: torch.Tensor) -> None:
        for t in (self.clear_cnt, self.probe_t):
            t[env_ids] = 0
        for t in (self.seated, self.seated_ep, self.success, self.loose, self.just_seated):
            t[env_ids] = False
        self.rot_loosen[env_ids] = 0.0
        self.probe_starts[env_ids] = 0.0
        # The new episode's pose is written AFTER this (start pose / start-state bank later in _reset_idx), so the
        # potential is re-anchored on the first rewards() call instead of from the old episode's final pose.
        if not hasattr(self, "_phi_stale"):
            self._phi_stale = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        self._phi_stale[env_ids] = True

    # ----------------------------------------------------------------------------------------------------------------
    def _rel_pose(self):
        env = self.env
        hq = env.hole_quat_wxyz
        p_w = env.object.data.root_pos_w - env.scene.env_origins
        p_rel = quat_apply(quat_conjugate(hq), p_w - env.hole_pos)
        q = env.object.data.root_quat_w
        return p_rel, q

    def _phi(self) -> torch.Tensor:
        """Descent potential in [0, 1]: 1 = seated height (or below)."""
        p_rel, _ = self._rel_pose()
        h = (p_rel[:, 2] - self.seat_rel[:, 2]).clamp(min=0.0)
        return 1.0 - (h / float(self.c.bthread_phi_height_m)).clamp(max=1.0)

    def apply_probe_torque(self) -> None:
        """Pre-physics: probe torque on probing envs (constant over the decimation), zero elsewhere."""
        env, c = self.env, self.c
        k = int(c.bthread_probe_steps)
        s = torch.where(self.probe_t == 0, torch.zeros_like(self.probe_t, dtype=torch.float32),
                        torch.where(self.probe_t <= k, torch.ones_like(self.probe_t, dtype=torch.float32),
                                    -torch.ones_like(self.probe_t, dtype=torch.float32)))
        # loosen = unscrew = +yaw about the bottle axis (right-hand thread tightens clockwise from above)
        tq = (s * float(c.bthread_probe_Nm)).unsqueeze(-1) * self.axis_w()
        env.object.set_external_force_and_torque(torch.zeros_like(tq).unsqueeze(1), tq.unsqueeze(1), is_global=True)

    def update(self) -> None:
        """After compute_intermediate_values (in _get_dones): seated / clear / probe state and the outcome flags."""
        env, c = self.env, self.c
        p_rel, q = self._rel_pose()
        a = self.axis_w()
        self.gap = p_rel[:, 2] - self.seat_rel[:, 2]
        body_z = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(q.shape[0], 3))
        self.tilt = torch.rad2deg(torch.acos((body_z * a).sum(-1).clamp(-1.0, 1.0)))
        lat = (p_rel[:, :2] - self.seat_rel[:, :2]).norm(dim=-1)
        self.seated = (self.gap.abs() <= float(c.bthread_seat_tol_m)) & (self.tilt <= float(c.bthread_tilt_max_deg)) \
            & (lat <= 0.002)
        self.just_seated = self.seated & ~self.seated_ep
        self.seated_ep |= self.seated
        far = env._curr_fingertip_dist_center.min(dim=-1).values > float(c.bthread_clear_dist)
        tac = getattr(env, "_last_tactile", None)
        no_touch = torch.ones_like(far) if tac is None else tac.reshape(tac.shape[0], -1).sum(-1) <= 0.0
        clear = far & no_touch
        self.clear_cnt = torch.where(clear, self.clear_cnt + 1, torch.zeros_like(self.clear_cnt))
        k = int(c.bthread_probe_steps)
        # abort a running probe when the hand comes back
        abort = (self.probe_t > 0) & ~clear
        self.probe_t = torch.where(abort, torch.zeros_like(self.probe_t), self.probe_t)
        start = (self.probe_t == 0) & self.seated & (self.clear_cnt >= int(c.bthread_clear_steps)) \
            & ~self.success & ~self.loose
        self.q_probe0 = torch.where(start.unsqueeze(-1), q, self.q_probe0)
        self.probe_starts += start.float()
        running = self.probe_t > 0
        self.probe_t = torch.where(start, torch.ones_like(self.probe_t),
                                   torch.where(running, self.probe_t + 1, self.probe_t))
        rot = torch.rad2deg(_twist_angle(quat_mul(q, quat_conjugate(self.q_probe0)), a))
        half = self.probe_t == k + 1                    # first step of the tighten half: loosen half done
        self.rot_loosen = torch.where(half, rot, self.rot_loosen)
        self.q_probe0 = torch.where(half.unsqueeze(-1), q, self.q_probe0)
        done = self.probe_t == 2 * k + 1
        ok = (self.rot_loosen.abs() < float(c.bthread_probe_max_deg)) & (rot.abs() < float(c.bthread_probe_max_deg)) \
            & self.seated
        self.success = self.success | (done & ok)
        self.loose = self.loose | (done & ~ok)
        self.probe_t = torch.where(done, torch.zeros_like(self.probe_t), self.probe_t)
        x = env.extras
        x["bthread/seated_frac"] = self.seated.float().mean()
        x["bthread/seated_ep_frac"] = self.seated_ep.float().mean()
        x["bthread/probing_frac"] = (self.probe_t > 0).float().mean()
        x["bthread/gap_mm_mean"] = (self.gap * 1e3).mean()
        x["bthread/tilt_deg_mean"] = self.tilt.mean()

    def rewards(self) -> torch.Tensor:
        c = self.c
        phi = self._phi()
        if self.phi_prev is None:
            self.phi_prev = phi.clone()
        if hasattr(self, "_phi_stale") and self._phi_stale.any():
            self.phi_prev = torch.where(self._phi_stale, phi, self.phi_prev)
            self._phi_stale[:] = False
        r = float(c.bthread_descent_rew_scale) * (phi - self.phi_prev)
        self.phi_prev = phi.clone()
        r = r + float(c.bthread_seat_bonus) * self.just_seated.float()
        # released while seated: potential on the clear counter (pays the move away, not hovering)
        # paid ONCE per episode (re-touching and letting go again was farmed: tap-release cycles, probe never ran)
        if not hasattr(self, "_rel_paid"):
            self._rel_paid = torch.zeros_like(self.seated)
        rel_new = self.seated & (self.clear_cnt == 1) & ~self._rel_paid
        self._rel_paid |= rel_new
        r = r + float(c.bthread_release_rew) * rel_new.float()
        # retract potential while the cap is seated: pays moving the fingertips away (up to the clear distance)
        if float(c.bthread_retract_rew_scale) > 0:
            dmin = self.env._curr_fingertip_dist_center.min(dim=-1).values
            psi = (dmin / float(c.bthread_clear_dist)).clamp(max=1.0) * self.seated.float()
            if not hasattr(self, "_psi_prev"):
                self._psi_prev = psi.clone()
            r = r + float(c.bthread_retract_rew_scale) * (psi - self._psi_prev)
            self._psi_prev = psi.clone()
        r = r + float(c.bthread_success_bonus) * self._new_success()
        r = r - float(c.bthread_loose_penalty) * self._new_loose()
        return r

    def _new_success(self) -> torch.Tensor:
        if not hasattr(self, "_succ_prev"):
            self._succ_prev = torch.zeros_like(self.success)
        new = self.success & ~self._succ_prev
        self._succ_prev = self.success.clone()
        return new.float()

    def _new_loose(self) -> torch.Tensor:
        if not hasattr(self, "_loose_prev"):
            self._loose_prev = torch.zeros_like(self.loose)
        new = self.loose & ~self._loose_prev
        self._loose_prev = self.loose.clone()
        return new.float()

    def on_reset_flags(self, env_ids: torch.Tensor) -> None:
        if hasattr(self, "_succ_prev"):
            self._succ_prev[env_ids] = False
        if hasattr(self, "_loose_prev"):
            self._loose_prev[env_ids] = False
        if hasattr(self, "_psi_prev"):
            self._psi_prev[env_ids] = 0.0
        if hasattr(self, "_rel_paid"):
            self._rel_paid[env_ids] = False
