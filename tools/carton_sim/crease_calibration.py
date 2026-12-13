#!/usr/bin/env python
"""Convert hand measurements of a flap crease into the YAML values (crease_rot_stiffness, crease_yield_moment).

No sensor needed: a flap of depth L (0.139 m for the major flaps; crease length B = 0.39 m), small known masses, a protractor/phone angle app.

Variant "vertical" (as proposed): box upright, flap held vertical (90 deg open), hang mass m from the CENTRE of the free edge, release,
read the angle phi (deg) it settles at, measured from VERTICAL.  moment M = (m g L + m_flap g L/2) sin(phi).
   Caveat: the destabilising gravity moment A*sin(phi) is balanced by the crease k*phi, so a settle angle other than 0 exists only if
   A = m g L + m_flap g L/2 exceeds k; with a stiff crease the flap just stays vertical (gives only the bound k > A). This variant therefore
   measures worn/softened creases; for a fresh crease use the next one.
Variant "horizontal": flap held horizontal (box on its side or flap folded flat outward), same mass, read the droop delta (deg) BELOW
   horizontal.  M = (m g L + m_flap g L/2) cos(delta)   -> stable for any k, the better variant for stiff creases (k ~ 8 N*m/rad needs ~1 kg).
For 2-3 masses; then repeat after opening/closing the flap three times (creases soften after the first openings) and use the worn values for the
untaped flap-opening runs. fit_crease() returns the stiffness (slope M/angle of the smallest load, per metre of crease) and the plateau (moment at
which the secant stiffness has fallen to half, per metre of crease; a lower bound if it never did).

Use:  python crease_calibration.py        (runs the examples)      from crease_calibration import fit_crease
"""
import numpy as np

G = 9.81


def moment(m_hang, angle_deg, L=0.139, m_flap=0.05, orientation="vertical"):
    """Crease moment N*m for a mass hanging at the centre of the free edge plus the flap's own weight (about L/2 from the crease)."""
    a = np.radians(angle_deg)
    lever = np.sin(a) if orientation == "vertical" else np.cos(a)
    return (m_hang * G * L + m_flap * G * L / 2.0) * lever


def fit_crease(readings, L=0.139, m_flap=0.05, B=0.39, orientation="vertical"):
    """readings: list of (hanging mass kg, settled angle deg), any order. Returns dict with crease_rot_stiffness [N*m/rad per m],
    crease_yield_moment [N*m per m], yield_is_lower_bound, and the raw moments / secant stiffnesses [N*m, N*m/rad]."""
    rd = sorted(readings)
    M = np.array([moment(m, a, L, m_flap, orientation) for m, a in rd])
    phi = np.radians([a for _, a in rd])
    sec = M / phi
    k0 = sec[0]                                          # whole crease, smallest load = elastic regime
    yielded = np.where(sec < 0.5 * k0)[0]
    my = M[yielded[0]] if len(yielded) else M[-1]
    return dict(crease_rot_stiffness=float(k0 / B), crease_yield_moment=float(my / B), yield_is_lower_bound=bool(len(yielded) == 0),
                moments_Nm=M.tolist(), secant_stiffness_Nm_per_rad=sec.tolist())


if __name__ == "__main__":
    # example numbers only
    fresh = [(0.5, 5.0), (1.0, 10.0), (2.0, 19.5)]          # horizontal variant, stiff fresh crease (~20 N*m/rad/m)
    worn = [(0.02, 4.0), (0.05, 12.0), (0.10, 45.0)]        # vertical variant, softened crease: runs away at the largest mass
    print("fresh (horizontal):", fit_crease(fresh, orientation="horizontal"))
    print("worn (vertical):", fit_crease(worn, orientation="vertical"))
