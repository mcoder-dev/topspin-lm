"""Topspin Court — tiny 3D table-tennis simulator, vectorised with numpy.

Coordinates (metres):
  x : along the table, 0 = far baseline (opponent), 2.74 = near baseline (us)
  y : across the table, -0.7625 .. +0.7625
  z : height above the TABLE SURFACE (floor is z = -0.76)

The agent controls a racket at x = X_RACKET (just behind our end).
Actions (Discrete 5): 0 stay, 1 left (-y), 2 right (+y), 3 up (+z), 4 down (-z)
"""
from __future__ import annotations

import math
import numpy as np

# ------------------------------------------------------------------ constants
TABLE_L = 2.74
TABLE_W = 1.525
HALF_W = TABLE_W / 2.0
NET_X = TABLE_L / 2.0
NET_H = 0.1525
TABLE_H = 0.76
FLOOR_Z = -TABLE_H

BALL_R = 0.020
BALL_M = 0.0027

G = 9.81
RHO = 1.225
CD = 0.45
K_DRAG = 0.5 * RHO * CD * (math.pi * BALL_R ** 2) / BALL_M   # ~0.128 (1/m)
K_MAGNUS = 0.004                                             # accel = K * (w x v)

E_TABLE = 0.88
MU_TABLE = 0.25
E_RACKET = 0.80
K_RACKET_T = 0.35
K_SPIN_Z = 0.45
K_SPIN_Y = 0.40
V_BASE = 2.8          # base forward speed of a return (m/s)
V_LIFT = 2.1          # base upward speed of a return (m/s)

X_RACKET = TABLE_L + 0.14
RACKET_R = 0.085
RACKET_V = 2.6
Y_LIM = 1.05
Z_MIN, Z_MAX = 0.06, 1.15

DT = 1.0 / 240.0
SUBSTEPS = 4
CTRL_DT = DT * SUBSTEPS
MAX_T = 6.0

N_FEAT = 17
HIST = 1          # one frame is enough: the state vector already contains velocities
OBS_DIM = N_FEAT * HIST

N_ACTIONS = 5
ACTIONS = ["stay", "left", "right", "up", "down"]


# ------------------------------------------------------------------ scalar serve builder
def _bounce_scalar(vx, vy, vz, wx, wy, wz):
    vz_new = -E_TABLE * vz
    ux = vx - BALL_R * wy
    uy = vy + BALL_R * wx
    un = math.hypot(ux, uy)
    if un > 1e-9:
        jt = min(un, MU_TABLE * (1.0 + E_TABLE) * abs(vz) * (4.0 / 7.0))
        dx = ux / un * jt
        dy = uy / un * jt
        vx -= dx
        vy -= dy
        wy += (5.0 / (2.0 * BALL_R)) * dx
        wz += 0.0
        wx -= (5.0 / (2.0 * BALL_R)) * dy
    return vx, vy, vz_new, wx, wy, wz


def _serve_candidate(rng, spin_scale):
    """Draw a serve and verify it with scalar physics. Returns the initial state dict or None."""
    y0 = rng.uniform(-0.40, 0.40)
    z0 = 0.34 + rng.uniform(-0.04, 0.04)
    x0 = 0.05
    xl = rng.uniform(1.50, 2.45)      # where the serve bounces on our half
    yl = rng.uniform(-0.55, 0.55)
    T = rng.uniform(0.52, 0.85)       # flight time to that bounce
    vx0 = (xl - x0) / T
    vy0 = (yl - y0) / T
    vz0 = (0.0 - z0 + 0.5 * G * T * T) / T
    wx0 = rng.uniform(-0.4, 0.4) * 60.0 * spin_scale
    wy0 = rng.uniform(-0.3, 1.0) * 260.0 * spin_scale
    wz0 = rng.uniform(-1.0, 1.0) * 120.0 * spin_scale

    vx, vy, vz = vx0, vy0, vz0
    wx, wy, wz = wx0, wy0, wz0
    x, y, z = x0, y0, z0
    bounces = 0
    ok_first = False
    t = 0.0
    while t < 2.5:
        sp = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax = -K_DRAG * sp * vx + K_MAGNUS * (wy * vz - wz * vy)
        ay = -K_DRAG * sp * vy + K_MAGNUS * (wz * vx - wx * vz)
        az = -K_DRAG * sp * vz + K_MAGNUS * (wx * vy - wy * vx) - G
        xo, yo, zo = x, y, z
        vx += ax * DT; vy += ay * DT; vz += az * DT
        x += vx * DT; y += vy * DT; z += vz * DT
        t += DT

        if (xo - NET_X) * (x - NET_X) <= 0 and xo != x:
            zn = zo + (z - zo) * (NET_X - xo) / (x - xo)
            if zn < NET_H + BALL_R:
                return None

        if zo > BALL_R >= z and vz < 0:
            if 0 <= x <= TABLE_L and abs(y) <= HALF_W:
                bounces += 1
                vx, vy, vz, wx, wy, wz = _bounce_scalar(vx, vy, vz, wx, wy, wz)
                z = BALL_R
                if bounces == 1:
                    if not (1.42 <= x <= 2.60 and abs(y) <= 0.70):
                        return None
                    ok_first = True
                elif bounces >= 2:
                    return None    # double bounce before reaching us: uncatchable serve

        if xo < X_RACKET <= x and vx > 0:
            if not ok_first:
                return None
            f = (X_RACKET - xo) / (x - xo)
            yc = yo + (y - yo) * f
            zc = zo + (z - zo) * f
            if abs(yc) > 0.80 or not (0.12 <= zc <= 1.00) or t > 1.5 or vx < 0.5:
                return None
            return dict(x=x0, y=y0, z=z0, vx=vx0, vy=vy0, vz=vz0, wx=wx0, wy=wy0, wz=wz0)
    return None


def build_serve_library(n, spin_scale, seed=0, max_tries=None):
    rng = np.random.default_rng(seed)
    out = []
    tries = 0
    max_tries = max_tries or n * 500
    while len(out) < n and tries < max_tries:
        tries += 1
        c = _serve_candidate(rng, spin_scale)
        if c is not None:
            out.append(c)
    if len(out) < n:
        raise RuntimeError(f"only built {len(out)}/{n} serves (spin_scale={spin_scale})")
    return out


# ------------------------------------------------------------------ vectorised court
class VecCourt:
    """N independent table-tennis courts stepped in parallel (numpy)."""

    def __init__(self, n=16, difficulty=0.0, seed=0, serve_lib=None):
        self.n = n
        self.difficulty = float(difficulty)     # 0 easy .. 1 hard
        self.rng = np.random.default_rng(seed)
        if serve_lib is None:
            serve_lib = build_serve_library(256, spin_scale=self.difficulty, seed=seed + 991)
        self.serve_lib = serve_lib
        self.serve_arr = {k: np.array([s[k] for s in serve_lib], dtype=np.float32)
                          for k in ("x", "y", "z", "vx", "vy", "vz", "wx", "wy", "wz")}

        z = lambda: np.zeros(n, dtype=np.float32)
        self.x, self.y, self.z = z(), z(), z()
        self.vx, self.vy, self.vz = z(), z(), z()
        self.wx, self.wy, self.wz = z(), z(), z()
        self.ry, self.rz = z(), z()
        self.rvy, self.rvz = z(), z()
        self.phase = np.zeros(n, dtype=np.int8)   # 0 serve incoming, 1 our return flying
        self.done = np.zeros(n, dtype=bool)
        self.t = z()
        self.nbounce = np.zeros(n, dtype=np.int8)
        self.ep_ret = z()
        self.ep_len = np.zeros(n, dtype=np.int32)
        self.ep_hit = np.zeros(n, dtype=bool)
        self.ep_valid = np.zeros(n, dtype=bool)
        self.ep_miss = np.zeros(n, dtype=bool)
        self.ep_fault = np.zeros(n, dtype=bool)

        self.hist = np.zeros((n, HIST, N_FEAT), dtype=np.float32)
        self._reset_idx(np.arange(n))

    # ------------------------------------------------------------ reset
    def _sample_serve(self, idx):
        pick = self.rng.integers(0, len(self.serve_lib), size=len(idx))
        for k, arr in (("x", self.x), ("y", self.y), ("z", self.z), ("vx", self.vx),
                       ("vy", self.vy), ("vz", self.vz), ("wx", self.wx),
                       ("wy", self.wy), ("wz", self.wz)):
            arr[idx] = self.serve_arr[k][pick]

    def _reset_idx(self, idx):
        self._sample_serve(idx)
        self.ry[idx] = 0.0
        self.rz[idx] = 0.45
        self.rvy[idx] = 0.0
        self.rvz[idx] = 0.0
        self.phase[idx] = 0
        self.done[idx] = False
        self.t[idx] = 0.0
        self.nbounce[idx] = 0
        self.ep_ret[idx] = 0.0
        self.ep_len[idx] = 0
        self.ep_hit[idx] = False
        self.ep_valid[idx] = False
        self.ep_miss[idx] = False
        self.ep_fault[idx] = False
        f = self._feat()[idx]
        self.hist[idx] = np.repeat(f[:, None, :], HIST, axis=1)

    # ------------------------------------------------------------ obs
    def _feat(self):
        # cheap ballistic "coach" features: where will the ball cross the racket plane?
        vxp = np.clip(self.vx, 0.3, None)
        tc = np.clip((X_RACKET - self.x) / vxp, 0.0, 2.0)
        ys = self.y + self.vy * tc
        zs = self.z + self.vz * tc - 0.5 * G * tc * tc
        f = np.stack([
            (self.x - NET_X) / 1.5,
            self.y / 0.8,
            self.z / 0.5,
            self.vx / 9.0,
            self.vy / 9.0,
            self.vz / 9.0,
            self.wx / 150.0,
            self.wy / 250.0,
            self.wz / 150.0,
            self.ry / 1.0,
            self.rz / 0.8,
            self.rvy / RACKET_V,
            self.rvz / RACKET_V,
            self.nbounce.astype(np.float32) / 2.0,
            (ys - self.ry) / 1.0,
            (zs - self.rz) / 0.8,
            tc / 1.5,
        ], axis=-1)
        return f.astype(np.float32)

    def obs(self):
        f = self._feat()
        self.hist = np.concatenate([self.hist[:, 1:], f[:, None, :]], axis=1)
        return self.hist.reshape(self.n, OBS_DIM).copy()

    # ------------------------------------------------------------ physics helpers
    def _bounce_vec(self, m):
        """Apply table bounce on mask m (vectorised)."""
        R = BALL_R
        vx, vy, vz = self.vx[m], self.vy[m], self.vz[m]
        wx, wy, wz = self.wx[m], self.wy[m], self.wz[m]
        vz_n = -E_TABLE * vz
        ux = vx - R * wy
        uy = vy + R * wx
        un = np.sqrt(ux * ux + uy * uy)
        jt = np.minimum(un, MU_TABLE * (1.0 + E_TABLE) * np.abs(vz) * (4.0 / 7.0))
        ratio = np.where(un > 1e-9, jt / np.maximum(un, 1e-9), 0.0)
        dx = ux * ratio
        dy = uy * ratio
        self.vx[m] = vx - dx
        self.vy[m] = vy - dy
        self.vz[m] = vz_n
        self.wy[m] = wy + (5.0 / (2.0 * R)) * dx
        self.wx[m] = wx - (5.0 / (2.0 * R)) * dy
        self.z[m] = R

    # ------------------------------------------------------------ step
    def step(self, actions):
        """actions: (N,) ints. Returns obs, reward, term, trunc, info."""
        n = self.n
        a = np.asarray(actions, dtype=np.int64)
        self.rvy[:] = 0.0
        self.rvz[:] = 0.0
        self.rvy[a == 1] = -RACKET_V
        self.rvy[a == 2] = +RACKET_V
        self.rvz[a == 3] = +RACKET_V
        self.rvz[a == 4] = -RACKET_V

        rew = np.zeros(n, dtype=np.float32)
        term = np.zeros(n, dtype=bool)
        ev = {k: np.zeros(n, dtype=bool) for k in ("hit", "valid", "miss", "fault", "net")}

        for _ in range(SUBSTEPS):
            self._substep(rew, term, ev)

        # time limit
        self.t += CTRL_DT
        trunc = (~term) & (self.t > MAX_T)
        term = term | trunc

        # bookkeeping
        self.ep_ret += rew
        self.ep_len += 1

        info = {"ev": ev, "episode": None}
        if term.any():
            idx = np.nonzero(term)[0]
            eps = [{"ret": float(self.ep_ret[i]), "len": int(self.ep_len[i]),
                    "valid": bool(self.ep_valid[i]), "hit": bool(self.ep_hit[i]),
                    "miss": bool(self.ep_miss[i]), "fault": bool(self.ep_fault[i])} for i in idx]
            info["episode"] = (idx, eps)
            self._reset_idx(idx)

        obs = self.obs()
        return obs, rew, term, trunc, info

    def _substep(self, rew, term, ev):
        alive = ~self.done
        # --- move racket
        self.ry = np.clip(self.ry + self.rvy * DT, -Y_LIM, Y_LIM)
        self.rz = np.clip(self.rz + self.rvz * DT, Z_MIN, Z_MAX)

        x0, y0, z0 = self.x.copy(), self.y.copy(), self.z.copy()
        vx, vy, vz = self.vx, self.vy, self.vz

        # --- integrate (gravity + drag + magnus)
        sp = np.sqrt(vx * vx + vy * vy + vz * vz)
        ax = -K_DRAG * sp * vx + K_MAGNUS * (self.wy * vz - self.wz * vy)
        ay = -K_DRAG * sp * vy + K_MAGNUS * (self.wz * vx - self.wx * vz)
        az = -K_DRAG * sp * vz + K_MAGNUS * (self.wx * vy - self.wy * vx) - G
        self.vx = vx + ax * DT
        self.vy = vy + ay * DT
        self.vz = vz + az * DT
        self.x = x0 + self.vx * DT
        self.y = y0 + self.vy * DT
        self.z = z0 + self.vz * DT

        x, y, z = self.x, self.y, self.z

        # --- net plane
        cross_net = alive & ((x0 - NET_X) * (x - NET_X) <= 0) & (x0 != x)
        denom = np.where(np.abs(x - x0) > 1e-9, x - x0, 1.0)
        zn = z0 + (z - z0) * (NET_X - x0) / denom
        hit_net = cross_net & (zn < NET_H + BALL_R)
        if hit_net.any():
            ev["net"] |= hit_net
            # phase 1 → fault ; phase 0 → (should not happen) miss-ish
            p1 = hit_net & (self.phase == 1)
            p0 = hit_net & (self.phase == 0)
            rew[p1] += -0.25
            rew[p0] += -1.0
            ev["fault"][p1] = True
            ev["miss"][p0] |= True
            self.vx[hit_net] = 0.0
            self.vy[hit_net] = 0.0
            self.vz[hit_net] = -1.0
            term |= hit_net
            self.done |= hit_net

        # --- table bounce
        alive = ~self.done
        down = alive & (z0 > BALL_R) & (z <= BALL_R) & (self.vz < 0)
        inside = (x >= 0.0) & (x <= TABLE_L) & (np.abs(y) <= HALF_W)
        bounce = down & inside
        if bounce.any():
            self._bounce_vec(bounce)
            # phase logic
            b1 = bounce & (self.phase == 1)
            valid = b1 & (x < NET_X)
            f_own = b1 & (x >= NET_X)
            rew[valid] += 1.0
            deep = valid & (x < 0.75)
            rew[deep] += 0.2
            ev["valid"] |= valid
            rew[f_own] += -0.25
            ev["fault"] |= f_own
            term |= b1
            self.done |= b1

            b0 = bounce & (self.phase == 0)
            self.nbounce[b0] += 1
            double = b0 & (self.nbounce >= 2)
            if double.any():
                rew[double] += -1.0
                ev["miss"] |= double
                term |= double
                self.done |= double

        # --- racket plane
        alive = ~self.done
        cross_r = alive & (x0 < X_RACKET) & (x >= X_RACKET) & (self.vx > 0)
        if cross_r.any():
            f = (X_RACKET - x0) / np.where(np.abs(x - x0) > 1e-9, x - x0, 1.0)
            yc = y0 + (y - y0) * f
            zc = z0 + (z - z0) * f
            d2 = (yc - self.ry) ** 2 + (zc - self.rz) ** 2
            hit = cross_r & (d2 <= RACKET_R ** 2)
            miss = cross_r & ~hit
            if hit.any():
                # bounce the ball back toward the opponent
                vx_h = self.vx[hit]
                vy_h = self.vy[hit]
                vz_h = self.vz[hit]
                self.vx[hit] = -(E_RACKET * vx_h + V_BASE)
                self.vy[hit] = 0.45 * vy_h + K_RACKET_T * self.rvy[hit]
                self.vz[hit] = 0.45 * vz_h + K_RACKET_T * self.rvz[hit] + V_LIFT
                self.wy[hit] = self.wy[hit] - K_SPIN_Z * self.rvz[hit]
                self.wz[hit] = self.wz[hit] + K_SPIN_Y * self.rvy[hit]
                self.x[hit] = X_RACKET + BALL_R
                self.phase[hit] = 1
                self.nbounce[hit] = 0
                rew[hit] += 0.15
                ev["hit"] |= hit
            if miss.any():
                rew[miss] += -1.0
                ev["miss"] |= miss
                term |= miss
                self.done |= miss

        # --- floor / out of bounds
        alive = ~self.done
        floor = alive & (z < FLOOR_Z + BALL_R)
        out = alive & ((np.abs(y) > 1.35) | (x < -0.6))
        dead = floor | out
        if dead.any():
            p0 = dead & (self.phase == 0)
            p1 = dead & (self.phase == 1)
            rew[p0] += -1.0
            ev["miss"] |= p0
            rew[p1] += -0.25
            ev["fault"] |= p1
            term |= dead
            self.done |= dead

        # --- small time penalty
        rew[alive] += -0.001

        # --- remember episode-level facts
        self.ep_hit |= ev["hit"]
        self.ep_valid |= ev["valid"]
        self.ep_miss |= ev["miss"]
        self.ep_fault |= ev["fault"]


if __name__ == "__main__":
    # smoke test
    env = VecCourt(n=8, difficulty=0.5, seed=0)
    obs = env.obs()
    print("obs", obs.shape, obs.dtype, "min/max", obs.min(), obs.max())
    rng = np.random.default_rng(0)
    for i in range(600):
        obs, r, te, tr, info = env.step(rng.integers(0, 5, size=8))
    print("random actions: 600 steps OK")
