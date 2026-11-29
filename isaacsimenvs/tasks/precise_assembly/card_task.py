"""A10: ContactBench "Place card into holder" official checks (force_bench appendix_tasks/place_card_into_holder.py
verdict, docstring lines 46-63), computed every policy step for cfg.precise_assembly.card_task != "off".

Frames: the receptive (hole) frame is the official kit frame (FoundationTouch tools/contactbench/card_tasks.py).
Our card body: local x = length (85 mm), y = height (55), z = face normal (1.2). "Bottom" = local -y edge.
The object is the held card; distractors 0..N-1 are the pre-loaded deck (N-1 = front card).

Checks (official thresholds are the cfg defaults):
  held_in_hand_at_start   over the first card_hold_steps (0.6 s): card moves < 0.5 mm in the link7 frame (max over
                          its 8 corners), pinch loaded (thumb pad + >= 1 other fingertip link > card_pad_force N) on
                          every step, nothing else touches it (card <-> deck/holder < card_clear_force N)
  held_through_transport  from the end of the hold to the release: < 1 mm slip in the link7 frame, pinch loaded on
                          >= 98 % of the steps
  released_inside_slot    at the release (first of card_release_steps steps with no robot contact on the card) the
                          card's 4 bottom corners are inside the slot walls and below their tops (z 17 mm)
  card_in_holder          4 bottom corners inside the slot (x +-7, y +-43.25 mm), lowest point within 0.5 mm of the
                          floor (z 2), lean within 3 deg of the front card's, face gap < 0.6 mm, speed < 2 mm/s
  existing_cards_remain   every deck card moved < 3 mm and < 3 deg from its reset pose, bottom corners inside the
                          slot, lowest point within 0.5 mm of the floor
  released_and_clear      released, robot <-> card / deck / holder contact < 0.05 N, link7 >= 50 mm from its position
                          at the release
  robot_stopped           arm links (iiwa14_link_*) < 5 mm/s
Success = the held / release flags hold and the four end checks hold for card_final_steps consecutive steps (official
final window T_STILL 1.2 s = 72 steps at 60 Hz).
Fragile variant: card_break_force > 0: card <-> deck + holder contact force sum > card_break_force for
card_break_steps steps in a row = termination "broken".
"""
from __future__ import annotations

import re

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, quat_conjugate

HALF = (0.0425, 0.0275, 0.0006)
SLOT_X, SLOT_Y, FLOOR_Z, WALL_TOP_Z = 0.007, 0.04325, 0.002, 0.017


def _glob(p: str) -> str:
    return re.sub(r"env_\d+", "env_*", p)


class CardTask:
    def __init__(self, env):
        self.env = env
        self.c = env.cfg.precise_assembly
        d = env.device
        N = env.num_envs
        h = torch.tensor(HALF, device=d)
        s = torch.tensor([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], device=d, dtype=torch.float32)
        self.corners = s * h                                   # (8, 3)
        self.bottom = self.corners[self.corners[:, 1] < 0]     # (4, 3)
        self._views = False
        z = lambda dt=torch.float32: torch.zeros(N, device=d, dtype=dt)
        self.step = z(torch.long)
        self.hold_ok = z(torch.bool)
        self.slip_hold = z(); self.slip_tr = z()
        self.tr_steps = z(); self.tr_loaded = z()
        self.released = z(torch.bool); self.rel_inside = z(torch.bool); self.nocontact = z(torch.long)
        self.rel_palm = torch.zeros(N, 3, device=d)
        self.final_count = z(torch.long)
        self.break_count = z(torch.long)
        self.f_env = z(); self.f_env_ep_max = z(); self.f_rob = z()
        self.ref_p = torch.zeros(N, 3, device=d); self.ref_q = torch.zeros(N, 4, device=d); self.ref_q[:, 0] = 1
        self.tr_p = self.ref_p.clone(); self.tr_q = self.ref_q.clone()
        self.success = z(torch.bool)
        self.just_rel_inside = z(torch.bool)
        self.pos_hist = torch.zeros(12, N, 3, device=d)   # card centre (receptive frame), last 12 policy steps
        self.fail = {k: z(torch.bool) for k in ("dropped_at_start", "slipped", "released_outside", "deck_disturbed", "broken", "missed_slot")}
        self.checks = {}
        bi, _ = env.robot.find_bodies("iiwa14_link_7")
        self.i7 = int(bi[0])
        self.arm_ids = env.robot.find_bodies("iiwa14_link_.*")[0]
        self.deck_ref_p = None
        # cb_card_platform state
        self.plat = bool(getattr(self.c, "card_platform", False))
        self.picked = z(torch.bool); self.rest_ok = z(torch.bool); self.board_after = z(torch.bool); self.lift_max = z()

    # ------------------------------------------------------------------ views
    def _make_views(self):
        env = self.env
        links = [_glob(p) for p in env.robot.root_physx_view.link_paths[0]]
        names = list(env.robot.root_physx_view.shared_metatype.link_names)
        self.tip_ids = [names.index(n) for n in ("left_thumb_DP", "left_index_DP", "left_middle_DP", "left_ring_DP", "left_pinky_DP")]
        sim = env.object._physics_sim_view
        obj = _glob(env.object.root_physx_view.prim_paths[0])
        self.v_rob_card = sim.create_rigid_contact_view(obj, filter_patterns=links)
        others = [_glob(b.root_physx_view.prim_paths[0]) for b in env.distractors] + [_glob(env.hole.root_physx_view.prim_paths[0])]
        self.v_card_env = sim.create_rigid_contact_view(obj, filter_patterns=others)
        self.v_rob_deck = [sim.create_rigid_contact_view(_glob(b.root_physx_view.prim_paths[0]), filter_patterns=links)
                           for b in env.distractors]
        self._views = True

    # ------------------------------------------------------------------ helpers
    def _rel_hole(self, pos_w, quat_w):
        env = self.env
        hp = env.hole_pos + env.scene.env_origins
        hq = env.hole_quat_wxyz
        return quat_apply_inverse(hq, pos_w - hp), quat_mul(quat_conjugate(hq), quat_w)

    def _pts(self, p, q, local):
        """(N, K, 3) points `local` (K, 3) of a body at (p, q)."""
        K = local.shape[0]
        return p.unsqueeze(1) + quat_apply(q.unsqueeze(1).expand(-1, K, -1).reshape(-1, 4),
                                           local.unsqueeze(0).expand(p.shape[0], -1, -1).reshape(-1, 3)).reshape(-1, K, 3)

    def _in_slot(self, pts):
        """(N,) all points inside the slot walls / end walls."""
        return ((pts[..., 0].abs() <= SLOT_X) & (pts[..., 1].abs() <= SLOT_Y)).all(-1)

    @staticmethod
    def _lean_deg(q):
        up = quat_apply(q, torch.tensor([0.0, 1.0, 0.0], device=q.device).expand(q.shape[0], 3))
        return torch.rad2deg(torch.acos(up[:, 2].clamp(-1, 1)))

    @staticmethod
    def _ang_deg(qa, qb):
        dq = quat_mul(quat_conjugate(qa), qb)
        return torch.rad2deg(2 * torch.acos(dq[:, 0].abs().clamp(max=1.0)))

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids):
        for t in (self.step, self.slip_hold, self.slip_tr, self.tr_steps, self.tr_loaded, self.nocontact,
                  self.final_count, self.break_count, self.f_env_ep_max):
            t[env_ids] = 0
        self.pos_hist[:, env_ids] = float('nan')
        for t in (self.released, self.rel_inside, self.success, self.picked, self.board_after):
            t[env_ids] = False
        self.hold_ok[env_ids] = True
        if hasattr(self, 'deck_over'):
            self.deck_over[env_ids] = 0
        if hasattr(self, 'path_phi'):
            self.path_phi[env_ids] = float('nan')
        self.rest_ok[env_ids] = False
        self.lift_max[env_ids] = 0.0
        for t in self.fail.values():
            t[env_ids] = False
        env = self.env
        self.settle_tgt = env._cur_targets.clone() if not hasattr(self, "settle_tgt") else self.settle_tgt
        self.settle_tgt[env_ids] = env._cur_targets[env_ids]
        if self.deck_ref_p is None:
            K = len(env.distractors)
            self.deck_ref_p = torch.zeros(K, env.num_envs, 3, device=env.device)
            self.deck_ref_q = torch.zeros(K, env.num_envs, 4, device=env.device)
        # deck reset poses (receptive frame) straight from the problem
        for k, pose in enumerate(env._pih_distractor_pose_rel):
            self.deck_ref_p[k, env_ids] = torch.tensor(pose[:3], device=env.device)
            self.deck_ref_q[k, env_ids] = torch.tensor([pose[6], pose[3], pose[4], pose[5]], device=env.device)
        rng = tuple(self.c.card_deck_lean_range_deg)
        if rng:
            self._relayout_deck(env_ids, rng)

    def _relayout_deck(self, env_ids, rng):
        """Fragile variant: hidden per-episode deck lean (deg, uniform in rng), the official closed-form layout
        (_card_place.py deck_layout) re-solved per env; goals stay at the problem's nominal lean (not observed)."""
        from isaaclab.utils.math import quat_from_matrix
        env, d = self.env, self.env.device
        n, K = env_ids.numel(), len(env.distractors)
        th = torch.deg2rad(torch.empty(n, device=d).uniform_(float(rng[0]), float(rng[1])))
        self.deck_lean = getattr(self, "deck_lean", torch.zeros(env.num_envs, device=d))
        self.deck_lean[env_ids] = torch.rad2deg(th)
        T, H, POST, FLOOR = 0.0012, 0.055, 0.037, 0.002
        z = FLOOR + 2e-5 + 0.5 * T * torch.sin(th) + 0.5 * H * torch.cos(th)
        x0 = -0.007 + (POST - z) * torch.tan(th) + (0.5 * T + 2e-5) / torch.cos(th)
        pitch = (T + 1e-5) / torch.cos(th)
        P = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=d)
        c, s_ = torch.cos(-th), torch.sin(-th)
        R = torch.zeros(n, 3, 3, device=d)
        R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s_, 1.0, -s_, c
        q = quat_from_matrix(R @ P)
        hp = env.hole_pos[env_ids] + env.scene.env_origins[env_ids]
        hq = env.hole_quat_wxyz[env_ids]
        ref = torch.tensor(self.c.strict_ref_local, device=d).expand(n, 3)
        for k, body in enumerate(env.distractors):
            p_rel = torch.stack([x0 + k * pitch, torch.zeros_like(z), z], -1)
            pw = hp + quat_apply(hq, p_rel)
            qw = quat_mul(hq, q)
            body.write_root_pose_to_sim(torch.cat([pw, qw], -1), env_ids=env_ids)
            body.write_root_velocity_to_sim(torch.zeros(n, 6, device=d), env_ids=env_ids)
            self.deck_ref_p[k, env_ids] = p_rel
            self.deck_ref_q[k, env_ids] = q
            if hasattr(env, "_distractor_reset_pos"):
                env._distractor_reset_pos[k, env_ids] = pw
                env._distractor_reset_ref[k, env_ids] = pw + quat_apply(qw, ref)

    # ------------------------------------------------------------------ step
    def update(self):
        env, c = self.env, self.c
        if not self._views:
            self._make_views()
        dt = float(env.physics_dt)
        F_rc = self.v_rob_card.get_contact_force_matrix(dt).to(env.device).norm(dim=-1)      # (N, links)
        F_ce = self.v_card_env.get_contact_force_matrix(dt).to(env.device).norm(dim=-1)      # (N, K+1)
        F_rd = torch.stack([v.get_contact_force_matrix(dt).to(env.device).norm(dim=-1).sum(-1) for v in self.v_rob_deck], -1) \
            if self.v_rob_deck else torch.zeros(env.num_envs, 1, device=env.device)
        tips = F_rc[:, self.tip_ids] > c.card_pad_force
        pinch_f = tips[:, 0] & (tips[:, 1:].sum(-1) >= 1)
        f_robot_card = F_rc.sum(-1)
        # the force view reads one substep and flickers on a held card (A10 11-17: 0 N for 15+ steps while the card
        # stayed in the pinch), so pad contact also comes from the TacMap ray-cast (FINGERS: thumb, index, middle, ...)
        # "both pads loaded" for a 5-finger hand: >= 2 robot contacts on the card (force on >= 2 links, or >= 2 TacMap
        # pads, or 1 pad + measured force), debounced over 3 steps (single-substep force reads flicker)
        n_links = (F_rc > c.card_pad_force).sum(-1)
        tac_on = None
        if getattr(env, "_tactile", None) is not None:
            T = env._tactile.compute().view(env.num_envs, 5, -1)
            tac_on = T.amax(-1) > 0.0
            raw = pinch_f | (n_links >= 2) | (tac_on.sum(-1) >= 2) | ((tac_on.sum(-1) >= 1) & (f_robot_card > c.card_pad_force))
        else:
            raw = pinch_f | (n_links >= 2)
        # fingertip-vs-rest contact (A10, user 11-18: hold the card with the sensing fingertips, not the palm)
        nontip = [i for i in range(F_rc.shape[1]) if i not in self.tip_ids]
        self.f_nontip = F_rc[:, nontip].sum(-1) if nontip else torch.zeros_like(f_robot_card)
        self.n_pads = tac_on.sum(-1).float() if tac_on is not None else tips.sum(-1).float()
        if not hasattr(self, "pinch_hist"):
            self.pinch_hist = torch.zeros(3, env.num_envs, dtype=torch.bool, device=env.device)
        self.pinch_hist = torch.roll(self.pinch_hist, 1, 0); self.pinch_hist[0] = raw
        pinch = self.pinch_hist.any(0)
        self.f_env = F_ce.sum(-1)
        self.f_env_ep_max = torch.maximum(self.f_env_ep_max, self.f_env)
        f_rob_scene = f_robot_card + F_rd.sum(-1)
        self.f_rob_deck = F_rd.sum(-1)
        self.f_rob = f_rob_scene

        # card in the link7 frame
        b = env.robot.data.body_pos_w[:, self.i7]
        bq = env.robot.data.body_quat_w[:, self.i7]
        op, oq = env.object.data.root_pos_w, env.object.data.root_quat_w
        p7 = quat_apply_inverse(bq, op - b)
        q7 = quat_mul(quat_conjugate(bq), oq)
        cur = self._pts(p7, q7, self.corners)
        # card_settle_steps: after a start-state reset the restored pinch settles (PhysX starts its contacts cold:
        # ~1.5 mm / 2.5 deg over 0.6 s) while the env holds the bank's joint targets; the official checks start
        # after it (official t = 0 is after its scripted grasp, i.e. a settled pinch)
        st = self.step - int(getattr(c, "card_settle_steps", 0))
        first = st == 0
        pc, qc = self._rel_hole(op, oq)
        bot = self._pts(pc, qc, self.bottom)
        if self.plat:
            # picked_up_from_platform: the card starts resting on the board; the pick = first step its lowest point is
            # > 2 mm above the board with the pinch loaded; transport (slip, loaded share) runs from the pick
            zl_all = self._pts(pc, qc, self.corners)[..., 2].min(-1).values
            top = c.card_platform_top_z
            self.rest_ok = torch.where(first, (zl_all - top).abs() < 0.001, self.rest_ok)
            just_pick = (~self.picked) & (st >= 0) & pinch & (zl_all > top + 0.002)
            self.tr_p[just_pick], self.tr_q[just_pick] = p7[just_pick], q7[just_pick]
            self.picked |= just_pick
            self.lift_max = torch.where(self.picked & ~self.released, torch.maximum(self.lift_max, zl_all - top), self.lift_max)
            over_board = pc[:, 0] > c.card_platform_x_min
            self.board_after |= self.picked & over_board & (F_ce[:, -1] > 0.01)
            transport = self.picked & ~self.released
            hold_window = self.picked
        else:
            self.ref_p[first], self.ref_q[first] = p7[first], q7[first]
            in_hold = (st >= 0) & (st < c.card_hold_steps)
            slip0 = (cur - self._pts(self.ref_p, self.ref_q, self.corners)).norm(dim=-1).max(-1).values
            self.slip_hold = torch.where(in_hold, torch.maximum(self.slip_hold, slip0), self.slip_hold)
            self.hold_ok &= ~in_hold | (pinch & (self.f_env < c.card_clear_force))
            end_hold = st == c.card_hold_steps
            self.tr_p[end_hold], self.tr_q[end_hold] = p7[end_hold], q7[end_hold]
            transport = (st >= c.card_hold_steps) & ~self.released
            hold_window = st >= c.card_hold_steps
        if getattr(c, "card_transport_end_at_lock", False) and float(getattr(c, "card_hand_lock_z", 0.0)) > 0.0:
            # A10 hand adaptation: transport ends where the release may begin (card bottom below card_hand_lock_z); the
            # official parallel gripper opens instantly, this hand's fingers drag the card while they open
            transport = transport & (bot[..., 2].min(-1).values > c.card_hand_lock_z)
        slip1 = (cur - self._pts(self.tr_p, self.tr_q, self.corners)).norm(dim=-1).max(-1).values
        # official: slip up to the release = the first contact-free step. Our release flag lags (it needs
        # card_release_steps contact-free steps + 2 mm of motion), and a dropped card falls tens of mm in that lag
        # (sweep19: 16-23 mm "slip" that all happened after the pads let go), so slip only accumulates on steps
        # with robot contact on the card
        f_rc_now = F_rc.sum(-1)
        touching = (f_rc_now >= c.card_clear_force) if tac_on is None else (f_rc_now >= c.card_clear_force) | tac_on.any(-1)
        self.slip_tr = torch.where(transport & touching, torch.maximum(self.slip_tr, slip1), self.slip_tr)
        self.tr_steps += transport.float()
        self.tr_loaded += (transport & pinch).float()

        # card + deck in the receptive frame (pc, qc, bot computed above)
        free = (f_robot_card < c.card_clear_force) if tac_on is None else (f_robot_card < c.card_clear_force) & ~tac_on.any(-1)
        self.nocontact = torch.where(free, self.nocontact + 1, torch.zeros_like(self.nocontact))
        # corners at the first contact-free step (the official release instant), used by released_inside_slot
        if not hasattr(self, "bot_free"):
            self.bot_free = bot.clone()
        f1 = self.nocontact == 1
        self.bot_free[f1] = bot[f1]
        # release = pads off the card for card_release_steps AND the card moved > 2 mm in the hand frame (a real
        # release: it slides / drops), or no contact at all for 15 steps; a few contact-free substep reads while the
        # card stays put in the pinch (PhysX patch flicker) are not a release
        moved_in_hand = slip1 > 0.002
        just_rel = (~self.released) & hold_window & (
            ((self.nocontact >= c.card_release_steps) & moved_in_hand) | (self.nocontact >= 15))
        if just_rel.any():
            # the release step = the first contact-free step; its corners are kept in bot_free
            rel_top = float(getattr(c, "card_release_top_z", WALL_TOP_Z))
            bf = self.bot_free
            self.rel_inside[just_rel] = (self._in_slot(bf) & (bf[..., 2] <= rel_top).all(-1))[just_rel]
            self.rel_palm[just_rel] = b[just_rel]
            self.released |= just_rel
        self.just_rel_inside = just_rel & self.rel_inside

        dists = env.distractors
        deck_ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        deck_moved = torch.zeros(env.num_envs, device=env.device)
        deck_rot = torch.zeros(env.num_envs, device=env.device)
        for k, body in enumerate(dists):
            pk, qk = self._rel_hole(body.data.root_pos_w, body.data.root_quat_w)
            mv = (pk - self.deck_ref_p[k]).norm(dim=-1)
            rt = self._ang_deg(qk, self.deck_ref_q[k])
            bk = self._pts(pk, qk, self.bottom)
            deck_ok &= (mv < c.card_deck_move_tol) & (rt < c.card_deck_rot_tol) & self._in_slot(bk) \
                & ((bk[..., 2].min(-1).values - FLOOR_Z).abs() <= c.card_floor_tol)
            deck_moved = torch.maximum(deck_moved, mv)
            deck_rot = torch.maximum(deck_rot, rt)
            if k == len(dists) - 1:
                front_p, front_q = pk, qk
        zlow = bot[..., 2].min(-1).values
        self.zlow = zlow
        n_front = quat_apply(front_q, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(env.num_envs, 3))
        gap = ((pc - front_p) * n_front).sum(-1) - 2 * HALF[2]
        lean_d = (self._lean_deg(qc) - self._lean_deg(front_q)).abs()
        # "at rest over the final window" from the card's DISPLACEMENT over the last 12 policy steps (0.2 s): PhysX
        # reports a few mm/s of contact-correction velocity on a resting card whose position does not change
        self.pos_hist = torch.roll(self.pos_hist, 1, 0)
        self.pos_hist[0] = pc
        # potential for card_path_rew_scale (A10): 3 x lateral distance to the slot centre + bottom height above the floor
        lat = torch.sqrt((pc[:, 0] - getattr(c, "card_missed_slot_x", 0.0035)) ** 2 + pc[:, 1] ** 2)
        # card_path_floor_z: the height term stops this far above the floor, so pushing the held card further down
        # (fingers into the deck) earns nothing; the official expert releases with the tips just above the deck top
        phi = -(3.0 * lat + (zlow - FLOOR_Z - float(getattr(c, "card_path_floor_z", 0.0))).clamp(min=0.0))
        self.deck_moved_now, self.deck_rot_now = deck_moved, deck_rot
        lw = float(getattr(c, "card_path_lean_w", 0.0))
        if lw > 0.0:
            # over the slot (lateral < 2 cm): match the front deck card's lean before the release (m per deg).
            # card_lean_ref_rest: vs the front card's REST lean (else pushing the deck upright also matches)
            lean_p = (self._lean_deg(qc) - self._lean_deg(self.deck_ref_q[len(dists) - 1].expand_as(qc))).abs() \
                if getattr(c, "card_lean_ref_rest", False) else lean_d
            phi = phi - lw * lean_p * (lat < 0.02).float()
        if not hasattr(self, "path_phi"):
            self.path_phi = torch.full_like(phi, float('nan'))
        held = (~self.released) & (self.step >= int(getattr(c, "card_settle_steps", 0)))
        dphi = (phi - self.path_phi).nan_to_num(0.0) * held.float()
        self.path_dphi = dphi
        self.path_phi = torch.where(held, phi, self.path_phi)
        pdt = float(env.physics_dt) * int(env.cfg.decimation)
        speed = ((self.pos_hist[0] - self.pos_hist[-1]).norm(dim=-1) / (pdt * (self.pos_hist.shape[0] - 1))).nan_to_num(1.0)
        in_holder = self._in_slot(bot) & ((zlow - FLOOR_Z).abs() <= c.card_floor_tol) & (lean_d < c.card_lean_tol) \
            & (gap < c.card_gap_tol) & (gap > -c.card_gap_tol) & (speed < c.card_rest_speed)
        clear = self.released & (f_rob_scene < c.card_clear_force) & ((b - self.rel_palm).norm(dim=-1) >= c.card_clear_dist)
        stopped = env.robot.data.body_lin_vel_w[:, self.arm_ids].norm(dim=-1).max(-1).values < c.card_stop_speed
        tr_ok = (self.slip_tr < c.card_transport_slip) & (self.tr_loaded >= c.card_loaded_frac * self.tr_steps)
        if self.plat:
            start_ok = self.rest_ok & self.picked & (self.lift_max >= c.card_platform_lift) & ~self.board_after \
                & (self.tr_loaded >= c.card_loaded_frac * self.tr_steps)
        else:
            start_ok = self.hold_ok & (self.slip_hold < c.card_hold_slip)
        held = start_ok & tr_ok
        if getattr(c, "card_success_outcome", False):
            # outcome success (A10, user 11-18): the card ends seated in the holder leaning on the deck, the deck
            # undisturbed, the hand released and clear; HOW it got there (slip in the pinch, release height,
            # arm speed) is not judged -- those official checks are QA for the scripted gripper demo
            end_ok = in_holder & deck_ok & clear
        else:
            end_ok = in_holder & deck_ok & clear & stopped & self.rel_inside & held
        self.final_count = torch.where(end_ok, self.final_count + 1, torch.zeros_like(self.final_count))
        # CARD_SUBLOG=<file.npz> (A10 diag, logging only): per-step success sub-checks of every env
        _sl = __import__("os").environ.get("CARD_SUBLOG")
        if _sl:
            if not hasattr(self, "_sublog"):
                self._sublog = {}
            _r = dict(step=st, zlow_floor_mm=(zlow - FLOOR_Z) * 1000, in_slot=self._in_slot(bot), lean_d=lean_d,
                      gap_mm=gap * 1000, speed=speed, released=self.released, f_rob_scene=f_rob_scene,
                      clear_dist=(b - self.rel_palm).norm(dim=-1), clear=clear, stopped=stopped, deck_ok=deck_ok,
                      deck_moved_mm=deck_moved * 1000, deck_rot=deck_rot, in_holder=in_holder, held=held,
                      rel_inside=self.rel_inside, end_ok=end_ok, final_count=self.final_count)
            for _k, _v in _r.items():
                self._sublog.setdefault(_k, []).append(_v.detach().float().cpu().numpy().copy())
            if len(self._sublog["step"]) % 200 == 0:
                import numpy as _np
                _np.savez_compressed(_sl, **{_k: _np.stack(_v) for _k, _v in self._sublog.items()})
        self.success = self.final_count >= c.card_final_steps

        # early-fail conditions (used for termination when card_terminate_on_fail)
        hold_done = st >= c.card_hold_steps
        self.fail["dropped_at_start"] = hold_done & ~(self.hold_ok & (self.slip_hold < c.card_hold_slip)) if (c.card_fail_hold and not self.plat) else torch.zeros_like(deck_ok)
        slip_tol = c.card_transport_slip
        if c.card_fail_slip and getattr(c, "card_slip_fail_curriculum_steps", 0) > 0:
            a_s = min(1.0, float(env.common_step_counter + c.card_slip_fail_curriculum_offset) / float(c.card_slip_fail_curriculum_steps))
            slip_tol = c.card_slip_fail_start + a_s * (c.card_transport_slip - c.card_slip_fail_start)
        self.slip_fail_tol = slip_tol
        self.fail["slipped"] = transport & (self.slip_tr >= slip_tol) if c.card_fail_slip else torch.zeros_like(deck_ok)
        self.fail["released_outside"] = (self.released & ~self.rel_inside) if getattr(c, "card_fail_released_outside", True) else torch.zeros_like(deck_ok)
        mz = float(getattr(c, "card_missed_slot_z", 0.0))
        if mz > 0.0:   # card pushed low while not over the slot (lands beside the holder / on the walls)
            off = ((pc[:, 0] - c.card_missed_slot_x).abs() > c.card_missed_slot_xy_tol) | (pc[:, 1].abs() > c.card_missed_slot_xy_tol)
            self.fail["missed_slot"] = (~self.released) & (zlow < mz) & off
        else:
            self.fail["missed_slot"] = torch.zeros_like(self.released)
        # early-termination tolerance: curriculum from (card_deck_fail_move_start, _rot_start) to the official values
        # over card_deck_fail_curriculum_steps env steps; the success check always uses the official 3 mm / 3 deg
        a = 1.0
        if c.card_deck_fail_curriculum_steps > 0:
            a = min(1.0, float(env.common_step_counter + c.card_deck_fail_curriculum_offset) / float(c.card_deck_fail_curriculum_steps))
        mv_tol = c.card_deck_fail_move_start + a * (c.card_deck_move_tol - c.card_deck_fail_move_start)
        rt_tol = c.card_deck_fail_rot_start + a * (c.card_deck_rot_tol - c.card_deck_fail_rot_start)
        over = (deck_moved >= mv_tol) | (deck_rot >= rt_tol)
        nh = int(getattr(c, "card_deck_fail_hold_steps", 0))
        if nh > 0:
            # the official existing_cards_remain is an END check; a deck card rocked while the card slides in and that
            # falls back onto its posts is not a failure, so terminate only when it stays displaced for nh steps
            if not hasattr(self, "deck_over"):
                self.deck_over = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            self.deck_over = torch.where(over, self.deck_over + 1, torch.zeros_like(self.deck_over))
            over = self.deck_over >= nh
        self.fail["deck_disturbed"] = over
        env.extras["card/deck_fail_move_tol_mm"] = mv_tol * 1e3
        if c.card_break_force > 0.0:
            over = self.f_env > c.card_break_force
            self.break_count = torch.where(over, self.break_count + 1, torch.zeros_like(self.break_count))
            self.fail["broken"] = self.break_count >= c.card_break_steps
        first_check = "picked_up_from_platform" if self.plat else "held_in_hand_at_start"
        self.checks = {first_check: start_ok}
        self.checks.update(dict(
                           held_through_transport=(self.slip_tr < c.card_transport_slip) & (self.tr_loaded >= c.card_loaded_frac * self.tr_steps),
                           released_inside_slot=self.released & self.rel_inside, card_in_holder=in_holder,
                           existing_cards_remain=deck_ok, released_and_clear=clear, robot_stopped=stopped))
        self.meas = dict(gap_mm=gap * 1e3, lean_diff_deg=lean_d, zlow_mm=(zlow - FLOOR_Z) * 1e3, deck_moved_mm=deck_moved * 1e3,
                         deck_rot_deg=deck_rot, slip_hold_mm=self.slip_hold * 1e3, slip_tr_mm=self.slip_tr * 1e3,
                         f_env=self.f_env, f_env_ep_max=self.f_env_ep_max, f_robot_scene=f_rob_scene,
                         pinch=pinch.float(), card_speed=speed, palm_from_release=(b - self.rel_palm).norm(dim=-1))
        self.step += 1
        ex = env.extras
        for k, v in self.checks.items():
            ex[f"card/{k}"] = v.float().mean()
        ex["card/f_env_mean"] = self.f_env.mean()
        ex["card/f_env_ep_max_mean"] = self.f_env_ep_max.mean()
        ex["card/released"] = self.released.float().mean()
        ex["card/pinch"] = pinch.float().mean()
        ex["card/success"] = self.success.float().mean()
