"""Every key in task.yaml, a run recipe or a DR block must name a real field on its configclass, and
task.yaml must give every field the schema leaves MISSING.

`configclass.from_dict` walks the overlay and applies it onto the typed config, so a
misspelled or stale YAML key fails at env-construction time — after Kit has booted and
the assets have been generated. That is an expensive way to find a typo, and this test
finds it in milliseconds instead.

The check is static (AST over the cfg modules) rather than importing them, because
importing a configclass pulls in `isaaclab.utils`, which needs a booted Kit.
"""

from __future__ import annotations

import ast

import pytest

yaml = pytest.importorskip("yaml")

from isaacsimenvs.conftest import REPO_ROOT  # noqa: E402

# Fields DirectRLEnvCfg / SimulationCfg / InteractiveSceneCfg contribute. Listed rather
# than parsed because they live in the installed isaaclab wheel, whose layout is not this
# repo's business.
DIRECT_RL_FIELDS = {
    "decimation", "episode_length_s", "action_space", "observation_space", "state_space",
    "sim", "scene", "viewer", "events", "seed", "rerender_on_reset", "wait_for_textures",
    "num_rerenders_on_reset", "is_finite_horizon", "action_noise_model",
    "observation_noise_model", "xr", "ui_window_class_type",
}
SIM_FIELDS = {"dt", "render_interval", "gravity", "physx", "device", "use_fabric"}
SCENE_FIELDS = {
    "num_envs", "env_spacing", "replicate_physics", "clone_in_fabric",
    "lazy_sensor_update", "filter_collisions",
}

SCHEMA = "isaacsimenvs/tasks/cloth/config/schema"
CLOTH_CFG = [f"{SCHEMA}/env.py", f"{SCHEMA}/cloth.py"]
RIGID_CLOTH_CFG = [f"{SCHEMA}/rigid_cloth.py", *CLOTH_CFG]
VBD_CLOTH_CFG = [f"{SCHEMA}/vbd.py", f"{SCHEMA}/vbd_cloth.py", *CLOTH_CFG]

def _collect_classes(modules: list[str]) -> dict:
    classes: dict[str, tuple] = {}
    for rel in modules:
        tree = ast.parse((REPO_ROOT / rel).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or node.name in classes:
                continue
            fields, annotations, missing = set(), {}, set()
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields.add(stmt.target.id)
                    ann = stmt.annotation
                    annotations[stmt.target.id] = ann.id if isinstance(ann, ast.Name) else None
                    if isinstance(stmt.value, ast.Name) and stmt.value.id == "MISSING":
                        missing.add(stmt.target.id)
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            classes[node.name] = (bases, fields, annotations, missing)
    return classes


def _resolve(classes: dict, name: str, seen=None) -> tuple[set, dict, set] | None:
    """Fields, annotations and MISSING fields of `name`, with subclass definitions winning over bases."""
    if name not in classes:
        return None
    seen = seen or set()
    if name in seen:
        return set(), {}, set()
    seen.add(name)

    bases, fields, annotations, missing = classes[name]
    out_fields, out_ann, out_missing = set(), {}, set()
    for base in bases:  # bases first...
        resolved = _resolve(classes, base, seen)
        if resolved:
            out_fields |= resolved[0]
            out_ann.update(resolved[1])
            out_missing |= resolved[2]
    out_fields |= fields  # ...so the subclass overrides
    out_ann.update(annotations)
    out_missing = (out_missing - fields) | missing
    return out_fields, out_ann, out_missing


# --- run recipes (config/runs/, experiments/) and DR blocks (config/dr/) ----------------------

from isaacsimenvs.tasks.recipes import DR_DIR, RUNS_DIR, load_recipe  # noqa: E402

RECIPES = sorted(
    [str(p.relative_to(REPO_ROOT)) for p in RUNS_DIR.glob("*.yaml")]
    + [str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "experiments").rglob("*.yaml")]
)
_CLOTH_SAPG = "isaacsimenvs/tasks/cloth/config/ClothSAPG.yaml"
# Per task id: env root configclass, its modules, and the SAPG agent YAML.
EXPERIMENT_TASKS = {
    "Isaacsimenvs-RigidCloth-Direct-v0": ("RigidClothEnvCfg", RIGID_CLOTH_CFG, _CLOTH_SAPG),
    "Isaacsimenvs-Cloth-Direct-v0": ("VbdClothEnvCfg", VBD_CLOTH_CFG, _CLOTH_SAPG),
}


def _env_problems(overlay: dict, classes: dict, cls: str, path: str) -> list[str]:
    fields, annotations, _ = _resolve(classes, cls)
    problems = []
    for key, value in overlay.items():
        where = f"{path}{key}"
        if path == "" and key in DIRECT_RL_FIELDS:
            allowed = {"sim": SIM_FIELDS, "scene": SCENE_FIELDS}.get(key)
            if isinstance(value, dict) and allowed is not None:
                problems += [f"{where}.{k}" for k in value if k not in allowed]
        elif key not in fields:
            problems.append(f"{where} is not a field of {cls}")
        elif isinstance(value, dict):
            sub = annotations.get(key)
            if sub == "dict":        # a plain dict field (reset.bank.group_weights): any keys
                continue
            if sub not in classes:
                problems.append(f"cannot resolve {where} (annotated {sub})")
            else:
                problems += _env_problems(value, classes, sub, where + ".")
    return problems


def _agent_problems(overlay: dict, ref: dict, path: str) -> list[str]:
    problems = []
    for key, value in overlay.items():
        if key not in ref:
            problems.append(f"agent.{path}{key} is not in the agent YAML")
        elif isinstance(value, dict):
            problems += _agent_problems(value, ref[key], f"{path}{key}.")
    return problems


@pytest.mark.parametrize("name", RECIPES)
def test_every_recipe_key_maps_to_a_config_field(name):
    exp = load_recipe(name)
    assert exp.get("task") in EXPERIMENT_TASKS, f"{name}: task {exp.get('task')!r} has no checker entry"
    root_cls, modules, agent_yaml = EXPERIMENT_TASKS[exp["task"]]
    problems = _env_problems(exp["env"], _collect_classes(modules), root_cls, "")
    problems += _agent_problems(exp["agent"], yaml.safe_load((REPO_ROOT / agent_yaml).read_text()), "")
    assert not problems, f"{name}:\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("block", sorted(p.stem for p in DR_DIR.glob("*.yaml")))
def test_every_dr_block_key_maps_to_a_rigid_cloth_field(block):
    overlay = yaml.safe_load((DR_DIR / f"{block}.yaml").read_text()) or {}
    assert overlay, f"{block}: empty DR block"
    problems = _env_problems(overlay, _collect_classes(RIGID_CLOTH_CFG), "RigidClothEnvCfg", "")
    assert not problems, f"{block}:\n  " + "\n  ".join(problems)


# --- task.yaml: the values every task id starts from -------------------------------------------

from isaacsimenvs.tasks.cloth.config import task_values  # noqa: E402

TASK_BACKENDS = {"rigid": ("RigidClothEnvCfg", RIGID_CLOTH_CFG), "vbd": ("VbdClothEnvCfg", VBD_CLOTH_CFG)}


def _missing_paths(classes: dict, cls: str, path: str = "") -> set[str]:
    """Every field under ``cls`` the schema leaves MISSING, as dotted paths."""
    fields, annotations, missing = _resolve(classes, cls)
    out = {path + f for f in missing}
    for f in fields - missing:
        if annotations.get(f) in classes:
            out |= _missing_paths(classes, annotations[f], path + f + ".")
    return out


def _leaf_paths(values: dict, path: str = "") -> set[str]:
    out = set()
    for k, v in values.items():
        out |= _leaf_paths(v, path + k + ".") if isinstance(v, dict) else {path + k}
    return out


@pytest.mark.parametrize("backend", sorted(TASK_BACKENDS))
def test_task_yaml_keys_map_to_fields(backend):
    root, modules = TASK_BACKENDS[backend]
    problems = _env_problems(task_values(backend), _collect_classes(modules), root, "")
    assert not problems, f"task.yaml ({backend}):\n  " + "\n  ".join(problems)


@pytest.mark.parametrize("backend", sorted(TASK_BACKENDS))
def test_task_yaml_gives_every_missing_field(backend):
    root, modules = TASK_BACKENDS[backend]
    need = _missing_paths(_collect_classes(modules), root)
    assert need, "the schema has no MISSING fields: the AST walk is broken"
    absent = need - _leaf_paths(task_values(backend))
    assert not absent, f"task.yaml ({backend}) gives no value for: {sorted(absent)}"


def test_task_yaml_numbers_are_numbers():
    """YAML 1.1 reads `1.0e2` (and `1e-5`) as a string; every value in task.yaml that looks numeric must parse as one."""
    import re

    for backend in TASK_BACKENDS:
        def walk(v, where):
            if isinstance(v, dict):
                for k, x in v.items():
                    walk(x, f"{where}.{k}")
            elif isinstance(v, str):
                assert not re.fullmatch(r"[-+]?[0-9.]+(e[-+]?[0-9]+)?", v, re.I), f"{where} = {v!r} is a string"

        walk(task_values(backend), backend)
