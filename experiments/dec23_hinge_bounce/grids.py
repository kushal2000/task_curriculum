"""The parameter sets of physics_probe.py: one env each. mass_scale x 1 kg/m^2 (a 15 cm sheet: 22.5 g at 1),
hinge stiffness [N m/rad], damping [N m s/rad], armature [kg m^2]."""
import itertools


def product(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


def piece(mass_scale, side=0.15):
    """One moving piece of a split sheet (half of the moving half): its weight's torque about the crease when flat
    G [N m] and its inertia about the crease I [kg m^2], at 1 kg/m^2 x mass_scale."""
    m = 0.5 * mass_scale * side * side / 2
    L = side / 2
    return m * 9.81 * L / 2, m * L * L / 3


def scaled(side=0.15, pic=lambda g: False, **axes):
    """Hinge values from numbers without a size: S = spring torque at 180 deg / G, tau = damping / G [s/rad]
    (a piece then falls at 1 / tau rad/s), JI = armature / I."""
    out = []
    for g in product(**axes):
        G, I = piece(g["mass_scale"], side)
        g = dict(g, stiffness=g["S"] * G / 3.141592653589793, damping=g["tau"] * G, armature=g["JI"] * I)
        out.append(dict(g, pic=bool(pic(g))))
    return out


def box2_sets(side, mass_scale):
    """box2 (one centre crease, the moving plate side/2 x side): the first threshold k1 = G / pi (the spring at 180 deg
    carries the plate's weight) and critical damping 2 sqrt(k (I + J)), armature J = I. Envs 0-3: stays folded or
    opens (S = k / k1 = 0.5, 2) x swings or not (damping 2x, 0.1x critical); then S across 1 at 2x critical."""
    m, L = mass_scale * side * side / 2, side / 2
    G, I = m * 9.81 * L / 2, m * L * L / 3
    k1 = G / 3.141592653589793
    one = lambda S, z: dict(mass_scale=mass_scale, stiffness=S * k1, damping=z * 2 * (S * k1 * 2 * I) ** 0.5, armature=I, S=S, zeta=z, pic=True)
    return [one(S, z) for z in (2.0, 0.1) for S in (0.5, 2.0)] + [one(S, 2.0) for S in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)]


FIXED_STIFFNESS = (0.0, 5.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3, 5.0e-3, 5.0e-2)      # the last two: the ends of the training range

FIXED_DAMPING = (3.0e-5, 1.0e-4, 2.0e-4, 3.0e-4, 6.0e-4, 1.0e-3, 2.0e-3, 1.0e-2)       # 2e-4 and 2e-3: the ends of the training range

GRIDS = {
    # the training values (mass 1-10, stiffness 5e-3..5e-2, damping 2e-4..2e-3, armature 1e-3) and around them
    "round1": lambda: product(mass_scale=[1.0, 3.0, 10.0], stiffness=[0.0, 5.0e-4, 5.0e-3, 1.6e-2, 5.0e-2],
                              damping=[2.0e-4, 6.0e-4, 2.0e-3, 2.0e-2], armature=[1.0e-5, 1.0e-4, 1.0e-3]),
    # round 2: softer hinges, more damping, armature between the two; the envs with "pic" get pictures
    "round2": lambda: [dict(g, pic=(g["mass_scale"] == 3.0 and g["stiffness"] in (0.0, 5.0e-4, 5.0e-3) and g["damping"] in (2.0e-3, 2.0e-2) and g["armature"] in (1.0e-4, 1.0e-3)))
                       for g in product(mass_scale=[1.0, 3.0, 10.0], stiffness=[0.0, 1.0e-4, 5.0e-4, 1.6e-3, 5.0e-3, 1.6e-2],
                                        damping=[2.0e-3, 6.0e-3, 2.0e-2, 6.0e-2, 2.0e-1], armature=[1.0e-5, 1.0e-4, 3.0e-4, 1.0e-3])],
    "round3": lambda: scaled(mass_scale=[0.3, 1.0, 3.0, 10.0], S=[0.0, 0.3, 1.0, 3.0], tau=[0.05, 0.15, 0.5, 1.5], JI=[0.3, 1.0, 3.0, 10.0]),
    # round 4: around the region that passed round 3, at three sheet sizes
    **{f"round4_{int(side * 100)}": (lambda side=side: scaled(
        side=side, pic=lambda g: g["mass_scale"] == 2.0 and g["S"] == 0.5 and g["tau"] in (0.2, 0.5) and g["JI"] == 1.0,
        mass_scale=[0.5, 1.0, 2.0, 5.0, 10.0], S=[0.0, 0.5, 1.0, 2.0], tau=[0.1, 0.2, 0.35, 0.5], JI=[0.3, 1.0, 3.0]))
       for side in (0.10, 0.15, 0.25)},
    # the videos: the training values, what goes wrong outside the proposed range and the range's ends (their labels below)
    "demo": lambda: [dict(g, pic=True) for g in [
        dict(mass_scale=3.0, stiffness=1.6e-2, damping=6.0e-4, armature=1.0e-3),
        dict(mass_scale=1.0, stiffness=5.0e-3, damping=2.0e-3, armature=1.0e-3),
        *scaled(mass_scale=[2.0], S=[2.0], tau=[0.3], JI=[1.0]),
        *scaled(mass_scale=[2.0], S=[0.5], tau=[1.5], JI=[1.0]),
        *scaled(mass_scale=[0.3], S=[0.5], tau=[0.3], JI=[0.3]),
        *scaled(mass_scale=[2.0], S=[0.0], tau=[0.15], JI=[0.3]),
        *scaled(mass_scale=[2.0], S=[0.5], tau=[0.3], JI=[1.0]),
        *scaled(mass_scale=[2.0], S=[1.0], tau=[0.5], JI=[3.0]),
        *scaled(mass_scale=[10.0], S=[0.5], tau=[0.3], JI=[1.0]),
    ]],
    # one parameter at a time (for the explanation page): the others at the middle of the proposed range, a 45 g sheet
    "sweep_stiffness": lambda: [dict(scaled(mass_scale=[2.0], S=[0.5], tau=[0.3], JI=[1.0])[0], stiffness=k, pic=True)
                                for k in (0.0, 3.3e-4, 6.6e-4, 1.3e-3, 2.6e-3, 5.0e-3, 1.6e-2, 5.0e-2)],
    # the press test at three sheet weights (for the MuJoCo video of how the press is done and what penetration means)
    "press_demo": lambda: [dict(g, pic=True) for g in scaled(mass_scale=[0.3, 0.5, 1.0, 3.0, 0.3, 0.5, 1.0, 3.0], S=[0.0], tau=[0.3], JI=[1.0])],
    "press_demo_25": lambda: [dict(g, pic=True) for g in scaled(side=0.25, mass_scale=[0.3, 0.5, 1.0, 3.0, 0.3, 0.5, 1.0, 3.0], S=[0.0], tau=[0.3], JI=[1.0])],
    # Kushal's Dec 2 training densities (fold_w_edges 0.06 / 0.15 / 0.4 / 1.5 kg/m^2) with his hinges: fabric stiffness at
    # c = 2 cm (~6e-4 N m/rad per kg/m^2), damping 0.25 s x stiffness, armature 1e-7
    "kushal_press": lambda: [dict(mass_scale=w, stiffness=6.0e-4 * w, damping=1.5e-4 * w, armature=1.0e-7, pic=True) for w in (0.06, 0.15, 0.4, 1.5) * 2],
    # press_demo's hinges over Kushal's light sheets and ours (for the 120 Hz + shell vs 480 Hz, no shell comparison)
    "press_compare": lambda: [dict(g, pic=True) for g in scaled(mass_scale=[0.06, 0.15, 0.3, 0.5, 1.0, 3.0] * 2, S=[0.0], tau=[0.3], JI=[1.0])],
    # one fixed list of stiffness values on the lightest and the heaviest sheet of each size (damping, armature: scaled to the sheet)
    **{f"fixed_stiffness_{int(side * 100)}": (lambda side=side: [dict(scaled(side=side, mass_scale=[m], S=[0.0], tau=[0.3], JI=[1.0])[0], stiffness=k, pic=True)
                                                                 for m in (1.0, 10.0) for k in FIXED_STIFFNESS])
       for side in (0.10, 0.15, 0.25)},
    # one fixed list of damping values (stiffness 2e-5 everywhere, armature = the piece's own inertia) on the lightest and heaviest sheet of each size
    **{f"fixed_damping_{int(side * 100)}": (lambda side=side: [dict(scaled(side=side, mass_scale=[m], S=[0.0], tau=[0.3], JI=[1.0])[0], stiffness=2.0e-5, damping=c, pic=True)
                                                               for m in (1.0, 10.0) for c in FIXED_DAMPING])
       for side in (0.10, 0.15, 0.25)},
    # box2: the stiffness threshold from the plate's weight, and the damping threshold (the 2 x 2 video)
    "box2_15_light": lambda: box2_sets(0.15, 1.0), "box2_25_heavy": lambda: box2_sets(0.25, 10.0), "box2_10_light": lambda: box2_sets(0.10, 1.0),
    # any design: every hinge at S x its own threshold (hinge_formula.py), damping zeta x critical, armature = inertia
    "formula": lambda: [dict(mass_scale=1.0, stiffness=0.0, damping=0.0, armature=0.0, S=S, zeta=z, per_hinge=True, pic=True)
                        for S, z in [(0.5, 2.0), (0.5, 0.1), (2.0, 2.0), (2.0, 0.1)] + [(S, 2.0) for S in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)]],
    "formula_adjacent": lambda: [dict(g, adjacent=True) for g in GRIDS["formula"]()],
    "formula_adjacent_high": lambda: [dict(mass_scale=1.0, stiffness=0.0, damping=0.0, armature=0.0, S=S, zeta=2.0, per_hinge=True, adjacent=True, pic=True)
                                      for S in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)],
    "formula_high": lambda: [dict(g, adjacent=False) for g in GRIDS["formula_adjacent_high"]()],
    "formula_adjacent_vhigh": lambda: [dict(g, S=S) for g, S in zip(GRIDS["formula_adjacent_high"](), (8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0))],
    # damping = zeta x critical: stays folded (S 0.5) and opens (S 1.5), six zeta each
    **{name: (lambda m=m: [dict(mass_scale=m, stiffness=0.0, damping=0.0, armature=0.0, S=S, zeta=z, per_hinge=True, pic=True)
                           for S in (0.5, 1.5) for z in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)])
       for name, m in (("zeta", 1.0), ("zeta_heavy", 10.0))},
    # armature J = arm x I at zeta 2: stays folded (S 0.5) and opens (S 1.5), six arm each
    **{name: (lambda m=m: [dict(mass_scale=m, stiffness=0.0, damping=0.0, armature=0.0, S=S, zeta=2.0, arm=a, per_hinge=True, pic=True)
                           for S in (0.5, 1.5) for a in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0)])
       for name, m in (("arm", 1.0), ("arm_heavy", 10.0))},
    # the decided ranges' corners (S 0.5 / 1.5, zeta 1.5 / 3, J = I) on a light and a heavy sheet: the check over every family
    "corners": lambda: [dict(mass_scale=m, stiffness=0.0, damping=0.0, armature=0.0, S=S, zeta=z, per_hinge=True, pic=True)
                        for m in (1.0, 10.0) for S in (0.5, 1.5) for z in (1.5, 3.0)],
    "smoke": lambda: product(mass_scale=[1.0, 10.0], stiffness=[0.0, 1.6e-2], damping=[6.0e-4], armature=[1.0e-3]),
}

DEMO_LABELS = ["training now: typical", "training now: softest, most damped", "spring too strong: S 2", "too much damping: tau 1.5", "too light: 0.3 kg/m2",
               "proposed, loose end: S 0, tau 0.15", "proposed, middle: S 0.5, tau 0.3", "proposed, stiff end: S 1, tau 0.5", "proposed, heavy: 10 kg/m2"]
