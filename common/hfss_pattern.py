"""Load an HFSS far-field table and register it as a Sionna RT antenna pattern ("hfss").

Expected table (CSV), in the **Sionna antenna frame** (see 01_antenna/HFSS_GUIDE.md):
    boresight = +x (theta = 90 deg, phi = 0 deg), z = up (vertical).
Columns (names matched case-insensitively, HFSS-style headers accepted):
    theta [deg], phi [deg], re(rETheta), im(rETheta), re(rEPhi), im(rEPhi)
on a regular theta x phi grid. theta in [0, 180], phi covering 360 deg (either -180..180 or 0..360).

The table is normalised so that integral(|c_theta|^2 + |c_phi|^2) dOmega = 4*pi*efficiency,
i.e. |c|^2 is the (realised, if efficiency includes mismatch) gain, as Sionna expects.
"""
from __future__ import annotations

import re
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import pandas as pd

def _norm(name: str) -> str:
    """'re(rETheta) [mV]' -> 're(retheta)', 'Theta[deg]' -> 'theta'."""
    s = re.sub(r"\[.*?\]", "", name).strip().lower().replace(" ", "")
    return s.strip('"')


def _match(key: str, n: str) -> bool:
    if key == "theta":
        return n == "theta"
    if key == "phi":
        return n == "phi"
    part, comp = key.split("_")
    if not n.startswith(part + "("):
        return False
    inner = n[len(part) + 1:]
    return inner.rstrip(")").endswith("theta" if comp == "t" else "phi")


def read_far_field(csv_path: str | Path):
    """Return theta_deg (Nt), phi_deg (Np, ascending, wraps 360), Et, Ep (Nt x Np complex)."""
    df = pd.read_csv(csv_path)
    mapping = {}
    for key in ("theta", "phi", "re_t", "im_t", "re_p", "im_p"):
        hits = [c for c in df.columns if _match(key, _norm(c))]
        if not hits:
            raise ValueError(f"Column for '{key}' not found in {list(df.columns)}")
        mapping[key] = hits[0]
    th = np.round(df[mapping["theta"]].to_numpy(float), 6)
    ph = np.round(df[mapping["phi"]].to_numpy(float), 6)
    ph = (ph + 180.0) % 360.0 - 180.0           # wrap to [-180, 180)
    thetas = np.unique(th)
    phis = np.unique(ph)
    nt, npp = len(thetas), len(phis)
    it = np.searchsorted(thetas, th)
    ip = np.searchsorted(phis, ph)
    et = np.zeros((nt, npp), complex)
    ep = np.zeros((nt, npp), complex)
    filled = np.zeros((nt, npp), bool)
    et[it, ip] = df[mapping["re_t"]].to_numpy(float) + 1j * df[mapping["im_t"]].to_numpy(float)
    ep[it, ip] = df[mapping["re_p"]].to_numpy(float) + 1j * df[mapping["im_p"]].to_numpy(float)
    filled[it, ip] = True
    if not filled.all():
        raise ValueError(f"Far-field grid incomplete: {filled.sum()} of {filled.size} points present")
    dth = np.diff(thetas)
    dph = np.diff(phis)
    if not (np.allclose(dth, dth[0]) and np.allclose(dph, dph[0])):
        raise ValueError("Far-field grid must be uniform in theta and phi")
    if abs(thetas[0]) > 1e-6 or abs(thetas[-1] - 180) > 1e-6:
        raise ValueError("theta must span 0..180 deg")
    if abs((phis[-1] - phis[0]) + dph[0] - 360.0) > 1e-3:
        raise ValueError("phi must cover 360 deg (without duplicating the wrap point)")
    return thetas, phis, et, ep


ETA0 = 376.730313668


def normalise_absolute(et, ep, input_power_w: float):
    """Gain = 4*pi*U/P with U = |rE|^2 / (2*eta0)  ->  c = rE * sqrt(2*pi / (eta0*P))."""
    s = np.sqrt(2 * np.pi / (ETA0 * input_power_w))
    return et * s, ep * s


def radiated_fraction(thetas, phis, et, ep):
    """(1/4pi) * integral |c|^2 dOmega  (= total efficiency once normalised)."""
    th = np.deg2rad(thetas)[:, None]
    dth = np.deg2rad(thetas[1] - thetas[0])
    dph = np.deg2rad(phis[1] - phis[0])
    w = np.sin(th) * np.ones_like(et.real)
    w[0, :] *= 0.5
    w[-1, :] *= 0.5
    return float(np.sum((np.abs(et) ** 2 + np.abs(ep) ** 2) * w) * dth * dph / (4 * np.pi))


def normalise(thetas, phis, et, ep, efficiency: float):
    th = np.deg2rad(thetas)[:, None]
    dth = np.deg2rad(thetas[1] - thetas[0])
    dph = np.deg2rad(phis[1] - phis[0])
    u = np.abs(et) ** 2 + np.abs(ep) ** 2
    # trapezoid in theta (sin weight), rectangle in phi (periodic)
    w = np.sin(th) * np.ones_like(u)
    w[0, :] *= 0.5
    w[-1, :] *= 0.5
    total = np.sum(u * w) * dth * dph
    s = np.sqrt(4 * np.pi * efficiency / total)
    return et * s, ep * s


def gain_db(et, ep):
    return 10 * np.log10(np.abs(et) ** 2 + np.abs(ep) ** 2 + 1e-30)


class HfssPattern:
    """Bilinear-interpolated tabulated pattern usable by Sionna RT (Dr.Jit traced)."""

    def __init__(self, csv_path: str | Path, efficiency: float = 1.0,
                 normalisation: str = "efficiency", input_power_w: float = 1.0):
        thetas, phis, et, ep = read_far_field(csv_path)
        if normalisation == "efficiency":
            et, ep = normalise(thetas, phis, et, ep, efficiency)
        elif normalisation == "absolute":
            et, ep = normalise_absolute(et, ep, input_power_w)
        else:
            raise ValueError(f"unknown normalisation '{normalisation}'")
        self.thetas, self.phis, self.et, self.ep = thetas, phis, et, ep
        self.nt, self.np_ = et.shape
        self.t0 = np.deg2rad(thetas[0])
        self.dt = np.deg2rad(thetas[1] - thetas[0])
        self.p0 = np.deg2rad(phis[0])
        self.dp = np.deg2rad(phis[1] - phis[0])
        self._tab = [mi.Float(np.ascontiguousarray(a).ravel().astype(np.float32))
                     for a in (et.real, et.imag, ep.real, ep.imag)]

    def __call__(self, theta: mi.Float, phi: mi.Float):
        t = dr.clip((theta - self.t0) / self.dt, 0.0, self.nt - 1.000001)
        ti = mi.Int32(dr.floor(t))
        wt = t - mi.Float(ti)
        u = (phi - self.p0) / self.dp
        u = u - dr.floor(u / self.np_) * self.np_      # periodic wrap in phi
        pi0 = mi.Int32(dr.floor(u))
        wp = u - mi.Float(pi0)
        pi0 = dr.minimum(pi0, self.np_ - 1)
        pi1 = dr.select(pi0 + 1 >= self.np_, 0, pi0 + 1)
        ti1 = dr.minimum(ti + 1, self.nt - 1)
        i00 = ti * self.np_ + pi0
        i01 = ti * self.np_ + pi1
        i10 = ti1 * self.np_ + pi0
        i11 = ti1 * self.np_ + pi1
        out = []
        for tab in self._tab:
            v = ((1 - wt) * (1 - wp) * dr.gather(mi.Float, tab, i00)
                 + (1 - wt) * wp * dr.gather(mi.Float, tab, i01)
                 + wt * (1 - wp) * dr.gather(mi.Float, tab, i10)
                 + wt * wp * dr.gather(mi.Float, tab, i11))
            out.append(v)
        return mi.Complex2f(out[0], out[1]), mi.Complex2f(out[2], out[3])


_REGISTERED = {}


def register_hfss_pattern(csv_path: str | Path, efficiency: float = 1.0, name: str = "hfss",
                          normalisation: str = "efficiency", input_power_w: float = 1.0) -> HfssPattern:
    """Register the table under `name` so PlanarArray(pattern=name) uses it."""
    from sionna.rt import AntennaPattern, register_antenna_pattern

    fn = HfssPattern(csv_path, efficiency, normalisation, input_power_w)

    class _Pattern(AntennaPattern):
        def __init__(self, **kwargs):  # polarization kwargs are ignored: the table carries both components
            self.patterns = [fn]

    register_antenna_pattern(name, lambda **kw: _Pattern(**kw))
    _REGISTERED[name] = fn
    return fn


def register_from_config(cfg: dict, name: str = "hfss") -> HfssPattern:
    from common.cfg import p
    a = cfg["antenna"]
    return register_hfss_pattern(p(a["hfss_far_field_csv"]), a.get("efficiency", 1.0), name,
                                 a.get("normalisation", "efficiency"), a.get("input_power_w", 1.0))
