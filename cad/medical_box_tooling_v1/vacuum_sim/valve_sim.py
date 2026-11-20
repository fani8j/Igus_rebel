"""Per-pad flow isolation for the 3-pad suction tool: steady-state network model.

Network: pad i (leak from atmosphere, ISO 6358 b=0.5, choked flow Qc_i) -> series restriction i (ZP2V vacuum saving valve
open/closed, or a fixed orifice, or nothing) -> collector node -> 2 m phi6x4 trunk (Darcy-Weisbach, as suction_tool/verify.py 5c)
-> switch -> KNF N 838 (datasheet max-speed curve).
Valve data: SMC ZP2V catalogue (ES100-81): M5/phi4 class, orifice 0.3/0.5/0.7 mm; effective area closed 0.07/0.19/0.38 mm2,
open 1.64/1.76/1.95 mm2; min operating flow 3/5/8 L/min (ANR).
Run: python3 vacuum_sim/valve_sim.py   (stdlib only; writes vacuum_sim/data/valve_sim.json)

Result (2026-11-13): ZP2V-W4-07 keeps the 2 remaining pads at -65 kPa with one pad lost (no valves: all 3 at -18 kPa), and
rough-carton pads (4 L/min) stay open (closing flow 8 L/min). A fixed 0.8 mm orifice starves rough-carton pads (-24 kPa).
BUT with the valves the pump-side switch reads -49 kPa with NOTHING on the pads (all valves closed, orifice flow) vs -52.6 kPa
for a held rough carton: the -40 kPa pump-side gate no longer detects a missed grasp. Valves only together with pad-side
(on-tool) vacuum sensing. Operator decision 2026-11-13: no valves, keep the v7 plumbing and the pump-side gate.
"""
import json, math, sys

P_ATM, P_STD, T_K, MU, R_AIR = 1000.0, 1013.25, 293.15, 1.81e-5, 287.05
RHO_STD = P_STD * 100 / (R_AIR * T_K)
CURVE = sorted([(1000, 34.0), (800, 26.0), (600, 17.5), (500, 13.0), (400, 9.0), (300, 5.5), (200, 3.0), (100, 0.0)])  # common/params.py VACUUM_PUMP
TRUNK = [(2000.0, 4.0)]                      # option A, all phi6x4 (verify.py 5c)
A_TUBE = math.pi * 1.25 ** 2                 # phi2.5 pad line bore
QC_LINE = 0.55 * 11.9 * A_TUBE * 0.8         # open-line flow limit of a lost pad (verify.py 5c) = 25.7 L/min
K_S = 11.9                                   # choked std L/min per mm2 of EFFECTIVE area from 1013 mbar (SMC S is an effective area)
A_PAD_M2 = 1.16e-4

def pump_flow(p):
    if p <= CURVE[0][0]: return 0.0
    if p >= CURVE[-1][0]: return CURVE[-1][1]
    for (p0, q0), (p1, q1) in zip(CURVE, CURVE[1:]):
        if p0 <= p <= p1: return q0 + (q1 - q0) * (p - p0) / (p1 - p0)

def trunk_out(Q, p_in, n=80):
    mdot = Q / 60000 * RHO_STD; p = p_in * 100.0
    for L, dmm in TRUNK:
        d = dmm / 1000; A = math.pi * d * d / 4; dx = L / 1000 / n
        Re = 4 * mdot / (math.pi * d * MU)
        f = 0.0 if Re <= 0 else (64 / Re if Re < 2300 else 0.3164 * Re ** -0.25)
        for _ in range(n):
            rho = max(p, 1.0) / (R_AIR * T_K); u = mdot / (rho * A)
            p = max(p - f * dx / d * rho * u * u / 2, 1.0)
    return p / 100.0

def phi(r):                                   # ISO 6358 flow function, b = 0.5
    return 1.0 if r <= 0.5 else math.sqrt(max(0.0, 1 - ((r - 0.5) / 0.5) ** 2))

def leak(qc, p_pad):                          # inflow at a pad lip, pad abs pressure p_pad [mbar]
    return qc * phi(p_pad / P_STD)

def restr(S, p_up, p_dn):                     # flow through a series restriction of effective area S [mm2]
    if S is None: return float('inf')
    return K_S * S * (p_up / P_STD) * phi(p_dn / p_up)

def branch(qc, S, p_c):
    """pad pressure and branch flow for collector abs pressure p_c: leak(qc, p_pad) = restr(S, p_pad, p_c)"""
    if S is None: return p_c, leak(qc, p_c)
    lo, hi = p_c, P_STD
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if leak(qc, m) > restr(S, m, p_c): lo = m       # more inflow than the restriction passes -> the root is at a higher pad pressure
        else: hi = m
    m = 0.5 * (lo + hi)
    return m, leak(qc, m)

def solve(qcs, Ss):
    lo, hi = 100.0, P_ATM
    for _ in range(60):
        p_c = 0.5 * (lo + hi)
        Q = sum(branch(q, S, p_c)[1] for q, S in zip(qcs, Ss))
        if pump_flow(trunk_out(Q, p_c)) > Q: hi = p_c    # pump pulls more -> collector pressure falls
        else: lo = p_c
    p_c = 0.5 * (lo + hi)
    br = [branch(q, S, p_c) for q, S in zip(qcs, Ss)]
    Q = sum(b[1] for b in br)
    return p_c, br, Q, trunk_out(Q, p_c)

VALVES = {
    'none (v7)': None,
    'ZP2V-W4-05 (0.5 mm)': dict(open=1.76, closed=0.19, q2=5.0),
    'ZP2V-W4-07 (0.7 mm)': dict(open=1.95, closed=0.38, q2=8.0),
    'fixed orifice 0.8 mm (S 0.40)': dict(fixed=0.8 * math.pi * 0.4 ** 2),
    'fixed orifice 1.0 mm (S 0.63)': dict(fixed=0.8 * math.pi * 0.5 ** 2),
}

def run(qcs, v):
    """valve states by iteration: start open; a valve whose branch flow >= q2 closes (it stays closed: pressure-held)"""
    if v is None: Ss = [None] * 3; states = ['-'] * 3
    elif 'fixed' in v: Ss = [v['fixed']] * 3; states = ['fixed'] * 3
    else:
        closed = [False] * 3
        for _ in range(4):
            Ss = [v['closed'] if c else v['open'] for c in closed]
            p_c, br, Q, ps = solve(qcs, Ss)
            new = [c or br[i][1] >= v['q2'] for i, c in enumerate(closed)]
            if new == closed: break
            closed = new
        Ss = [v['closed'] if c else v['open'] for c in closed]; states = ['CLOSED' if c else 'open' for c in closed]
    p_c, br, Q, ps = solve(qcs, Ss)
    return dict(states=states, pad_vac_kpa=[round((P_ATM - b[0]) / 10, 1) for b in br], branch_lpm=[round(b[1], 2) for b in br],
                collector_vac_kpa=round((P_ATM - p_c) / 10, 1), switch_vac_kpa=round((P_ATM - ps) / 10, 1), total_lpm=round(Q, 2))

# what the pads must hold (vacuum_sim/pump_sim.py basis: m 0.15 kg, mu floor 0.5, side 0.4, a 1 m/s2, SF 2, pad row centred, floor lever h/2)
G, M, MUF, MUS, ACC, SF = 9.81, 0.15, 0.5, 0.4, 1.0, 2.0
H_PAD = 0.5 * 0.220                       # shortest carton 220 mm -> floor-friction lever 110 mm (pump_sim uses min box h / 2)
PADS_X = [-0.06, 0.0, 0.06]               # along the spine, -x = toward the shelf floor (bottom pad)
PACK = {'loose': 0.0, 'packed': 1.0, 'tight': 3.0, 'jammed': 6.0}

def need(n_side, holding):
    ff = MUF * M * G; F = ff + 2 * MUS * n_side + M * ACC
    if len(holding) == 3:                     # pump_sim.py rule (conservative): F/3 + moment carried by the outer pair
        worst = F / 3 + ff * H_PAD / 0.12
        return SF * worst / A_PAD_M2 / 1000
    a, b = [PADS_X[i] for i in holding]       # 2 pads, exact statics: resultant at xbar = -ff*H/F (floor friction at the bottom)
    xbar = -ff * H_PAD / F
    Fb = F * (xbar - a) / (b - a); Fa = F - Fb
    return SF * max(abs(Fa), abs(Fb)) / A_PAD_M2 / 1000

A1 = 11.9 * 0.8                           # L/min per geometric mm2 of leak
CASES = {
    '3 sealed (1 L/min each)': ([1.0] * 3, [0, 1, 2]),
    '3 rough carton (4 L/min each)': ([4.0] * 3, [0, 1, 2]),
    'bottom pad lost, 2 sealed': ([QC_LINE, 1.0, 1.0], [1, 2]),
    'top pad lost, 2 sealed': ([1.0, 1.0, QC_LINE], [0, 1]),
    'middle pad lost, 2 sealed': ([1.0, QC_LINE, 1.0], [0, 2]),
    'bottom pad lost, 2 rough (4 L/min)': ([QC_LINE, 4.0, 4.0], [1, 2]),
    'bottom pad 1 mm2 leak, 2 sealed': ([A1, 1.0, 1.0], [1, 2]),
    'bottom pad 0.5 mm2 leak, 2 sealed': ([0.5 * A1, 1.0, 1.0], [1, 2]),
    '2 pads lost, middle sealed': ([QC_LINE, 1.0, QC_LINE], [1]),
    'nothing attached (3 pads in free air)': ([QC_LINE] * 3, []),
}

out = dict(valves={k: v for k, v in VALVES.items()}, qc_line_lpm=round(QC_LINE, 2), results={})
for vn, v in VALVES.items():
    out['results'][vn] = {}
    for cn, (qcs, hold) in CASES.items():
        r = run(qcs, v)
        if len(hold) >= 2:
            held_vac = min(r['pad_vac_kpa'][i] for i in hold)
            r['needed_kpa'] = {k: round(need(n, hold), 1) for k, n in PACK.items()}
            r['holds'] = {k: bool(held_vac >= r['needed_kpa'][k]) for k in PACK}
        out['results'][vn][cn] = r

if __name__ == '__main__':
    for vn in VALVES:
        print('\n==', vn)
        for cn, r in out['results'][vn].items():
            h = ' '.join('%s:%s' % (k[:5], 'Y' if ok else '-') for k, ok in r.get('holds', {}).items())
            print('  %-36s pads %-20s sw %5.1f Q %5.1f %-22s %s' % (cn, r['pad_vac_kpa'], r['switch_vac_kpa'], r['total_lpm'], r['states'], h))
    print('\nneeded (kPa):', {cn: out['results']['none (v7)'][cn].get('needed_kpa') for cn in list(CASES)[:5]})
    import os
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, 'valve_sim.json'), 'w'), indent=1)
