#!/usr/bin/env python3
"""One command for every physics stability test.  Examples (from the repo root):

    python3 physics_tests/run.py --list                                    # tests, groups, setups
    python3 physics_tests/run.py --test strike_flap --setup yibo           # one test, here, on this GPU
    python3 physics_tests/run.py --group contact --setup yibo,kushal --submit      # SLURM, one job per test
    python3 physics_tests/run.py --group rest --setup yibo__all --quick    # yibo and its one-setting variants, few envs
    python3 physics_tests/run.py --test flat --setup kushal --tag dt960 -- env.sim.dt=0.00104166667 env.decimation=16
    python3 physics_tests/run.py --report                                  # tables of everything finished

Everything after `--` goes to the test script unchanged (needs --tag, which names the result). Machine paths: site.env.
Standard library only, Python >= 3.6: runs on a login node.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REL = HERE.relative_to(ROOT)
SETUPS = HERE / "setups"
PROBES = "experiments/dec03_physics_stability"
CHECKS = "isaacsimenvs.tasks.cloth.tests"

# ------------------------------------------------------------------------------------------------ setups

BASES = ("yibo", "kushal")
# finger_scenes.py builds its own scene and does not read the recipes: the flags that make each setup there.
FINGER_BASE = {"yibo": dict(plates="yibo", timing="yibo", margin="0.002"),
               "kushal": dict(plates="kushal", timing="kushal", margin="0.0005")}
FINGER_SWITCH = {
    "yibo": {"density": dict(weights="0.06,0.3,1.5"), "shell": dict(shells="0.0"), "thickness": dict(thick="0.001,0.003,0.005"),
             "timestep": dict(timing="kushal"), "margin": dict(margin="0.0005"), "friction": dict(friction="kushal"),
             "damping": dict(hinge="kushal")},
    "kushal": {"density": dict(weights="1.0,3.16,10.0"), "shell": dict(shells="0.005,0.010"), "thickness": dict(thick="0.001"),
               "timestep": dict(timing="yibo"), "margin": dict(margin="0.002"), "friction": dict(friction="yibo"),
               "damping": dict(hinge="yibo")}}


def setup_file(name):
    for f in (SETUPS / (name + ".yaml"), SETUPS / "arms" / (name + ".yaml"), Path(name)):
        if f.suffix == ".yaml" and f.is_file():
            return f.resolve()
    sys.exit("unknown setup '{}': see --list, or give a path to a .yaml".format(name))


def expand_setups(text):
    out = []
    for s in text.split(","):
        if s.endswith("__all"):
            who = s[:-5]
            out += [who] + sorted(f.stem for f in (SETUPS / "arms").glob(who + "__*.yaml"))
        else:
            out.append(s)
    return out


def setup_shape(f):
    """The recipe's sheet shape, following `base:` (hinge_collision_check wants it by name)."""
    while f:
        text = Path(f).read_text()
        m = re.search(r"shapes:\s*\[\s*([\w-]+)", text)
        if m:
            return m.group(1)
        m = re.search(r"^base:\s*(\S+\.yaml)", text, re.M)
        f = ROOT / m.group(1) if m else None
    sys.exit("no fold_pool.shapes in the setup")


def recipe(setup):
    f = setup_file(setup)
    try:
        return str(f.relative_to(ROOT))
    except ValueError:
        return str(f)


def finger_flags(setup, scene):
    """None: this setup changes nothing that exists in the scene."""
    who, _, switch = setup.partition("__")
    if who.endswith("_trained"):
        who = who[:-8]
    if who not in FINGER_BASE:
        return None
    flags = dict(FINGER_BASE[who])
    if switch:
        if switch not in FINGER_SWITCH[who] or (switch == "damping" and scene != "strike_flap"):
            return None
        flags.update(FINGER_SWITCH[who][switch])
    return [x for k in sorted(flags) for x in ("--" + k, flags[k])]


# ------------------------------------------------------------------------------------------------ tests
# Each build(c) returns the arguments after the Python interpreter, or None when the test does not apply to the setup.

def finger(c):
    flags = finger_flags(c.setup, c.test)
    return flags and [REL / "rigid/finger_scenes.py", "--scene", c.test] + flags + ["--rep", c.n(16, 4), "--out", c.out, "--headless"]


def rest(c):
    return ["-m", CHECKS + ".rest_jitter_check", "--headless", "--experiment", recipe(c.setup), "--num_envs", c.n(192, 24),
            "--tag", c.name, "--out", c.out] + (["--folded"] if c.test == "folded" else [])


def stack(c):
    return ["-m", CHECKS + ".hinge_collision_check", "--headless", "--experiment", recipe(c.setup), "--recipe_sheets",
            "--shape", setup_shape(setup_file(c.setup)), "--num_envs", c.n(24, 12), "--tag", c.name]


def params(c):
    return [REL / "rigid/dump_params.py", "--headless", "--experiment", recipe(c.setup), "--out", c.out, "--num_envs", c.n(256, 64)]


def pinch(c):
    return [PROBES + "/pinch_test.py", "--headless", "--recipe", recipe(c.setup), "--recipe_sheets", "--num_envs", c.n(384, 48),
            "--tag", c.name, "--out", c.out.parent]


def policy(c):
    return [PROBES + "/stability_probe.py", "--headless", "--recipe", recipe(c.setup), "--recipe_sheets"] + c.policy() + [
        "--num_envs", c.n(192, 24), "--steps", c.n(1000, 200), "--tag", c.name, "--out", c.out.parent]


FABRICS = "denim towel chiffon cotton silk napkin big_napkin".split()


def vbd_scripted(c):
    return [REL / "vbd/cloth_probe.py", "--scenario", {"vbd_fold": "sequence", "vbd_foldline": "foldline", "vbd_droop": "cantilever"}[c.test],
            "--out", c.out.parent / c.name, "--sizes", "0.10", "--variants", "new", "--configs", REL / "vbd/fabrics_17mm.json",
            "--edge", "0.017", "--color-ratio", "1.3", "--fps", "5", "--radius", "0.004", "--table-mu", "0.6", "--soft-ke", "500",
            "--fabrics"] + c.n(FABRICS, ["denim", "chiffon"])


def vbd_press(c):
    return [REL / "vbd/vbd_press_test.py", "--out", c.out, "--variants", "new", "--edge", "0.017", "--thickness", "0.008", "--fsc",
            "--table-mu", "0.6", "--soft-ke", "500", "--drag", "0.03", "--forces"] + c.n(["1", "5", "20", "50"], ["1", "20"]) + [
            "--sites", "moving_centre", "crease", "stationary_centre", "--fabrics"] + c.n(FABRICS, ["denim", "chiffon"])


def vbd_pinch(c):
    return [REL / "vbd/vbd_pinch_test.py", "--out", c.out, "--fabrics"] + c.n(["denim", "cotton", "chiffon"], ["cotton"]) + [
        "--edges"] + c.n(["0.017", "0.010", "0.005"], ["0.017"])


def mujoco(c):
    a = [REL / "mujoco/rigid_bench.py", "--arms", "A" if c.test == "mujoco3" else "B,C,D,E", "--out", c.out]
    a += c.n([], ["--thick", "1,3", "--subs", "1,6", "--solrefs", "0.02,0.005"])
    return a + (["--cradle", REL / "mujoco/mujoco_newtons_cradle.xml"] if c.test == "mujoco4" else [])


T = OrderedDict()


def test(name, group, build, runner, minutes, doc, ext=".json", setups=True):
    T[name] = argparse.Namespace(group=group, build=build, runner=runner, minutes=minutes, doc=doc, ext=ext, setups=setups)


test("params", "params", params, "ISAACSIM", 10, "what PhysX really holds (density, hinges, shell, margins, friction, drives, dt)")
test("strike_table", "contact", finger, "ISAACSIM", 6, "scripted fingertip hits a plate on the table, 0.1-3 m/s: depth, share through")
test("strike_flap", "contact", finger, "ISAACSIM", 6, "the same fingertip hits an upright hinged plate")
test("press", "contact", finger, "ISAACSIM", 6, "fingertip pressed on a plate on the table with 1-20 N: steady depth")
test("flat", "rest", rest, "ISAACSIM", 10, "sheet lying flat, hand away: residual speed and drift")
test("folded", "rest", rest, "ISAACSIM", 10, "sheet starting folded shut: residual speed, drift, does it stay shut")
test("stack", "rest", stack, "ISAACSIM", 10, "hinge range without contact, and does a folded sheet stack one slab up")
test("pinch", "grasp", pinch, "ISAACSIM", 15, "scripted Wuji hand edge-pinches the sheet, gravity on, arm swing: slip, jitter, through", ".npz")
test("policy", "policy", policy, "ISAACSIM", 20, "a trained policy's episodes, through, depth, fingertip forces, hand-joint jumps", ".npz")
test("vbd_press", "vbd", vbd_press, "NEWTON", 15, "pad pressed into (and dragged over) VBD cloth", setups=False)
test("vbd_pinch", "vbd", vbd_pinch, "NEWTON", 15, "two pads gather VBD cloth into a ridge and lift it", setups=False)
test("vbd_fold", "vbd", vbd_scripted, "NEWTON", 15, "VBD cloth: fold, open, press-fold, open", setups=False)
test("vbd_foldline", "vbd", vbd_scripted, "NEWTON", 15, "VBD cloth: where a pressed crease forms", setups=False)
test("vbd_droop", "vbd", vbd_scripted, "NEWTON", 15, "VBD cloth: half the sheet clamped, the rest droops", setups=False)
test("mujoco3", "mujoco", mujoco, "NEWTON", 20, "strike / press / hinge scenes in plain MuJoCo Warp 3.11", setups=False)
test("mujoco4", "mujoco", mujoco, "NEWTON4", 20, "the same scenes in MuJoCo 4.1 (speculative, discrete)", setups=False)
GROUPS = list(OrderedDict((t.group, 1) for t in T.values()))


class Case(object):
    def __init__(self, a, name, setup, site):
        self.test, self.setup, self.quick, self.site = name, setup, a.quick, site
        self.name = (Path(setup).stem if T[name].setups else "default") + ("+" + a.tag if a.tag else "") + ("+quick" if a.quick else "")
        self.out = Path(a.out) / name / (self.name + T[name].ext)

    def n(self, full, quick):
        return quick if self.quick else full

    def policy(self):
        k = self.site.get("PHYS_POLICY_CKPT", "")
        if not k or not (ROOT / k).is_file():
            sys.exit("test '{}' needs a point-cloud policy checkpoint: set PHYS_POLICY_CKPT in physics_tests/site.env "
                     "(now '{}')".format(self.test, k))
        return ["--checkpoint", k, "--policy_config", self.site.get("PHYS_POLICY_CONFIG", "pretrained_policy/config.yaml")]


# ------------------------------------------------------------------------------------------------ running

def site_env(path):
    """This environment after sourcing site.env (it may also `module load`)."""
    if not Path(path).is_file():
        sys.exit("missing {0}: cp physics_tests/site.env.example physics_tests/site.env and edit it".format(path))
    out = subprocess.check_output(["bash", "-c", 'set -a; . "$1" >&2; env -0', "_", str(path)], cwd=str(ROOT))
    env = dict(x.split("=", 1) for x in out.decode().split("\0") if "=" in x)
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYGLET_HEADLESS="1", OMNI_KIT_ACCEPT_EULA="YES",
               TORCHDYNAMO_DISABLE="1", RC_PLATE_BOX="1", PYTHONPATH="{0}:{0}/rl_games".format(ROOT))
    return env


def interpreter(env, runner):
    key = "PHYS_{}_PY".format(runner)
    if not env.get(key):
        sys.exit("{} is not set in site.env".format(key))
    return shlex.split(env[key])


def stack_json(log, out):
    """hinge_collision_check only prints: keep its two summary lines as numbers."""
    r = re.search(r"every env holds from ([+-]?\d+) to ([+-]?\d+) deg", log)
    s = re.search(r"slab median ([-\d.naninf]+), tilt median ([-\d.naninf]+) mm.*?(\d+)/(\d+)\s*$", log, re.M)
    if r and s:
        out.write_text(json.dumps({"holds_from_deg": int(r.group(1)), "holds_to_deg": int(r.group(2)), "ply_height_over_slab": float(s.group(1)),
                                   "tilt_mm": float(s.group(2)), "stacked": int(s.group(3)), "n": int(s.group(4))}))


def run_here(cases, env, a):
    bad = []
    tmp = tempfile.mkdtemp(prefix="phys_")
    env = dict(env, TMPDIR=tmp, WARP_CACHE_PATH=tmp + "/warp", WARP4_CACHE_PATH=tmp + "/warp4")
    checked = set()
    try:
        for c, extra in cases:
            runner = T[c.test].runner
            argv = [str(x) for x in c.build] + extra
            if c.out.is_file() and not a.force:
                print("[phys] have {} (--force to redo)".format(c.out), flush=True)
                continue
            if runner not in checked:     # nvidia-smi can list a GPU whose driver does not start: the simulator then crawls on the CPU
                code = ("import torch; torch.zeros(1).cuda()" if runner == "ISAACSIM" else
                        "import warp as wp; wp.init(); assert wp.is_cuda_available()")
                if subprocess.call(["timeout", "300"] + interpreter(env, runner) + ["-c", code], cwd=str(ROOT), env=env):
                    sys.exit("[phys] BAD GPU: no working CUDA on this machine for {}".format(runner))
                checked.add(runner)
            c.out.parent.mkdir(parents=True, exist_ok=True)
            if c.out.is_file():
                c.out.unlink()
            log = c.out.with_name(c.name + ".log")
            cmd = ["timeout", "{}m".format(2 * T[c.test].minutes)] + interpreter(env, runner) + argv
            print("[phys] {} {} -> {}".format(c.test, c.name, log), flush=True)
            t0 = time.time()
            with open(str(log), "w") as f:
                f.write(" ".join(shlex.quote(x) for x in cmd) + "\n")
                f.flush()
                rc = subprocess.call(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
            text = log.read_text(errors="replace")
            if c.test == "stack":
                stack_json(text, c.out)
            if c.test in ("vbd_fold", "vbd_foldline", "vbd_droop"):
                made = list((c.out.parent / c.name).glob("*.json"))
                if made:
                    c.out.write_text(made[0].read_text())
            ok = rc == 0 and c.out.is_file()
            print("[phys] {} {} {} (exit {}, {:.0f} s)".format("ok    " if ok else "FAILED", c.test, c.name, rc, time.time() - t0), flush=True)
            if not ok:
                bad.append(c)
                if c.out.is_file():       # never leave a result behind that a failed run wrote
                    c.out.rename(c.out.with_name(c.out.name + ".failed"))
                print("\n".join("    " + x for x in text.splitlines()[-15:]), flush=True)
    finally:
        subprocess.call(["rm", "-rf", tmp])
    if bad:
        sys.exit("[phys] {} failed: {}".format(len(bad), ", ".join(c.test + "/" + c.name for c in bad)))


def submit(cases, env, a, extra):
    by = OrderedDict()
    for c, _ in cases:
        by.setdefault(c.test, []).append(c)
    (ROOT / "slurm_logs").mkdir(exist_ok=True)
    for name, cs in by.items():
        args = ["--test", name, "--site", a.site, "--out", a.out] + (["--setup", ",".join(c.setup for c in cs)] if T[name].setups else [])
        args += [f for f, on in (("--quick", a.quick), ("--force", a.force)) if on] + (["--tag", a.tag] if a.tag else [])
        args += ["--"] + extra if extra else []
        cmd = ["sbatch", "--parsable", "-J", "phys_" + name, "--time", str(10 + T[name].minutes * len(cs))]
        cmd += shlex.split(env.get("PHYS_SBATCH_ARGS", "")) + [str(REL / "job.sh")] + args
        if a.dry_run:
            print(" ".join(shlex.quote(x) for x in cmd))
            continue
        job = subprocess.check_output(cmd, cwd=str(ROOT), env=env).decode().strip().split(";")[0]
        if env.get("PHYS_ANY_GPU") == "1":   # this site pins --gres=gpu:1 to one GPU type at submission: undo that
            subprocess.call(["scontrol", "update", "JobId=" + job, "TresPerNode=gres/gpu:1"], stderr=subprocess.DEVNULL)
        print("{}  {}  {}  slurm_logs/phys_{}_{}.out".format(job, name, ",".join(c.name for c in cs), name, job))


def show():
    for g in GROUPS:
        print("\n--group " + g)
        for k, t in T.items():
            if t.group == g:
                print("  --test {:13s} {}{}".format(k, t.doc, "" if t.setups else "  [no --setup]"))
    print("\n--setup (comma list; or a path to your own recipe .yaml; <base>__all = the base and all its variants)")
    for f in sorted(SETUPS.glob("*.yaml")):
        if f.stem != "common":
            print("  {:20s} {}".format(f.stem, f.read_text().splitlines()[0].lstrip("# ")))
    for b in BASES:
        print("  {}__<x>{} one setting changed: {}".format(b, " " * (14 - len(b)), ", ".join(
            f.stem.split("__")[1] for f in sorted((SETUPS / "arms").glob(b + "__*.yaml")))))


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="tests, groups and setups")
    p.add_argument("--test", default="", help="comma list of tests")
    p.add_argument("--group", default="", help="comma list of groups ({}), or all".format(", ".join(GROUPS)))
    p.add_argument("--setup", default="yibo,kushal", help="comma list of physics setups (default: %(default)s)")
    p.add_argument("--quick", action="store_true", help="few envs / cells: does it run, not for conclusions")
    p.add_argument("--submit", action="store_true", help="SLURM, one job per test, instead of running here")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--force", action="store_true", help="redo results that exist")
    p.add_argument("--tag", default="", help="suffix of the result's name; required with extra arguments after --")
    p.add_argument("--out", default="outputs/physics_tests", help="result folder (default: %(default)s)")
    p.add_argument("--site", default=str(REL / "site.env"), help="machine settings (default: %(default)s)")
    p.add_argument("--report", action="store_true", help="tables of the finished results in --out")
    a = p.parse_args(argv)
    os.chdir(str(ROOT))
    if a.report:
        cmd = shlex.split(site_env(a.site).get("PHYS_REPORT_PY", "") or sys.executable) + [str(HERE / "report.py"), a.out]
        sys.exit(subprocess.call(cmd))
    if a.list or not (a.test or a.group):
        return show()
    if extra and not a.tag:
        p.error("arguments after -- change the test: name the result with --tag")
    if not re.match(r"^[\w.-]*$", a.tag):
        p.error("--tag: letters, digits, . _ - only")
    want = [x for x in a.test.split(",") if x]
    groups = GROUPS if a.group == "all" else [x for x in a.group.split(",") if x]
    for x in want:
        if x not in T:
            p.error("unknown test '{}': see --list".format(x))
    for x in groups:
        if x not in GROUPS:
            p.error("unknown group '{}': see --list".format(x))
    want += [k for k, t in T.items() if t.group in groups and k not in want]
    env = site_env(a.site)
    cases = []
    for name in want:
        for s in (expand_setups(a.setup) if T[name].setups else [""]):
            if s:
                setup_file(s)
            c = Case(a, name, s, env)
            c.build = T[name].build(c)
            if c.build is None:
                print("[phys] skip {} {}: this scene has no such setting".format(name, s))
            else:
                cases.append((c, extra))
    if a.submit:
        return submit(cases, env, a, extra)
    if a.dry_run:
        for c, x in cases:
            print(" ".join(shlex.quote(str(v)) for v in interpreter(env, T[c.test].runner) + c.build + x))
        return
    run_here(cases, env, a)


if __name__ == "__main__":
    main()
