# Pump sizing simulation: can a small pump hold the carton?

`python3 vacuum_sim/pump_sim.py` -> `data/pump_sim.json`, `renders/vacuum_vs_leak.png` (3 s, numpy + matplotlib).

Steady-state vacuum at the 3 ZP2 pads for each pump vs leakage per pad (same pump/trunk/leak model as
`suction_tool/verify.py` 5c), compared with the pad vacuum needed to pull the carton out (pull force = floor friction +
neighbour side friction + m*a; most loaded pad incl. the floor-friction moment; safety factor 2).

Largest leakage per pad each pump tolerates (L/min):

| Pump | loose 17 kPa | packed 21 kPa | tight 31 kPa | jammed 44 kPa |
|---|---|---|---|---|
| igus REBEL-EQU-SLZ-100 (ECBPMi, on the tool) | 0.50 | 0.40 | 0.25 | 0.11 |
| Schmalz ECBPi 12 (stand) | 3.98 | 3.30 | 2.37 | 1.36 |
| 1 x Thomas 1520VDP BLDC HP (stand) | 5.31 | 4.44 | 3.23 | 2.01 |
| 2 x Thomas 1520VDP BLDC HP (stand) | 9.52 | 7.97 | 5.81 | 3.60 |
| KNF N 838 KN.29DC-B (stand) | 10.43 | 8.82 | 6.63 | 4.42 |

The two unmeasured inputs decide the answer: leakage per pad on a real carton, and the neighbour side force
(pull-out force). Both are cheap bench measurements (BENCH_TEST_PLAN.md test 0 + a spring-scale pull test).
All assumptions are listed in `data/pump_sim.json`.

## Per-pad check valves: evaluated, not adopted (2026-11-13)

`python3 vacuum_sim/valve_sim.py` -> `data/valve_sim.json` (stdlib only). Same pump / trunk / leak model as above, with
a series restriction in each pad line: SMC ZP2V-W4 vacuum saving valve (catalogue ES100-81: closed effective area
0.07 / 0.19 / 0.38 mm2, open 1.64 / 1.76 / 1.95 mm2, closing flow 3 / 5 / 8 L/min for the 0.3 / 0.5 / 0.7 mm orifice), or a fixed orifice.

| Case (KNF N 838, 2 m phi6x4 trunk) | no valves (v7): pads / switch kPa | ZP2V-W4-07: pads / switch kPa |
|---|---|---|
| 3 pads sealed, 1 L/min each | -78.6 / -80.0 | -78.4 / -80.0 |
| 3 pads on rough carton, 4 L/min each | -46.6 / -52.5 | -45.2 / -52.6 |
| one pad lost, 2 sealed | **-18.3** (all 3) / -29.7 | **-65.2** (the 2 sealed) / -67.2 |
| nothing attached | -2.0 / -16.2 | -0.6 / **-49.3** |

* The 0.7 mm valve is the only useful size: the 0.5 mm one closes at 5 L/min (1 L/min above a rough-carton pad), and a
  fixed 0.8 mm orifice starves a rough-carton pad to -24 kPa.
* **The valves blind the pump-side gate:** with nothing attached all three valves close and their orifices still pull
  13 L/min, so the switch reads -49 kPa, close to a correctly held rough carton (-52.6 kPa) and past the -40 kPa gate.
  Valves therefore only make sense together with pad-side (on-tool) vacuum sensing.
* **Decision (operator, 2026-11-13): no valves.** v7 plumbing and the pump-side gate stay. A pad lost during the pull
  drops all three pads; the carton stays on the shelf partly pulled and the pick is retried.
