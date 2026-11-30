"""Sheet-only physics throughput vs joints per sheet, per family (sheet_speed.py results).

    python3 experiments/nov29_cloth_model_unification/plot_sheet_speed.py \
        --jsonl outputs/cloth_model_unification/sweep_v2.jsonl --out outputs/plots/sheet_speed_vs_joints.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAM = {"hinge": ("simple hinge  O(1)", "#257de0"), "flaps": ("n-flaps  O(n)", "#f47230"), "mesh": ("n-mesh  O(n²)", "#00b894")}
ENVS = {1024: ("o", "-"), 4096: ("s", "--"), 6144: ("^", ":")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jsonl", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.jsonl)]
    rows = [r for r in rows if "vram_gb" in r]
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    for envs, (mk, ls) in ENVS.items():
        sub = [r for r in rows if r["num_envs"] == envs]
        if not sub:
            continue
        for fam, (lab, col) in FAM.items():
            pts = sorted([r for r in sub if r["family"] == fam], key=lambda r: r["joints"])
            if not pts:
                continue
            ok = [r for r in pts if r["finite"]]
            ax.plot([r["joints"] for r in pts], [r["env_steps_per_s"] for r in pts], color=col, ls=ls, lw=1.6, alpha=0.9)
            ax.plot([r["joints"] for r in ok], [r["env_steps_per_s"] for r in ok], mk, color=col, ms=8, mec="white", mew=1.5)
            bad = [r for r in pts if not r["finite"]]
            ax.plot([r["joints"] for r in bad], [r["env_steps_per_s"] for r in bad], mk, color="white", ms=8, mec=col, mew=1.8)
            for r in pts:
                tag = {"hinge": "hinge", "flaps": f"{r['n']}-flaps", "mesh": f"{r['n']}-mesh"}[fam]
                if envs == min(e for e in ENVS if any(x["num_envs"] == e for x in rows)):
                    ax.annotate(tag + ("  (NaN)" if not r["finite"] else ""), (r["joints"], r["env_steps_per_s"]),
                                textcoords="offset points", xytext=(6, 5), fontsize=8.5, color=INK2)
    fam_h = [plt.Line2D([], [], color=c, lw=2, label=l) for l, c in FAM.values()]
    env_h = [plt.Line2D([], [], color=INK2, ls=ls, marker=mk, ms=7, label=f"{e:,} envs") for e, (mk, ls) in ENVS.items()
             if any(r["num_envs"] == e for r in rows)]
    env_h.append(plt.Line2D([], [], color=INK2, marker="o", ls="", mfc="white", ms=7, label="unstable (NaN)"))
    ax.legend(handles=fam_h + env_h, frameon=False, fontsize=9.5, labelcolor=INK, loc="lower left")
    ax.set_xlabel("joints per sheet (log)", color=INK)
    ax.set_ylabel("env-steps / s  (sheet only, 8 substeps; log)", color=INK)
    ax.set_title("PhysX throughput of the rigid-sheet families (sheet only, RTX 6000 Ada, random kicks)", color=INK, fontsize=11.5, loc="left")
    fig.tight_layout(); fig.savefig(a.out, dpi=140, facecolor="white"); print("wrote", a.out)


if __name__ == "__main__":
    main()
