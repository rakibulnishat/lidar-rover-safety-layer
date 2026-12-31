"""Figures 1 to 9 of the paper, drawn from paper/data, the raw result files and paper/renders. Every file is saved through the
no-overlap check in figcheck.py. Run from the top folder: python paper/scripts/make_figures_1_to_9.py"""
import json, os, sys
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon, Patch
from matplotlib.lines import Line2D
from figcheck import save_checked
from navsim import make_layout
F = "paper/figures"; D = "paper/data"; R = "paper/renders"
os.makedirs(F, exist_ok=True)
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2", "vermilion": "#D55E00", "purple": "#CC79A7"}
FAMS = ["clutter", "corridor", "deadend", "moving", "slip", "low"]
NAME = {"sparse": "Sparse", "dense": "Dense", "clutter": "Clutter", "corridor": "Corridor", "deadend": "Dead end", "moving": "Moving obstacles", "slip": "Slippery floor", "low": "Low obstacles"}
OUTC = {"success": ("Reached the goal", OI["blue"], None), "collision": ("Crashed", OI["orange"], "////"), "timeout": ("Ran out of time", "#DDDDDD", None)}
ARM = {"frozen": ("Frozen policy", OI["black"], "o", "-"), "online": ("Keeps learning", OI["green"], "s", "--"), "replay": ("Keeps learning, with replay", OI["purple"], "^", ":")}
matplotlib.rcParams.update({"figure.dpi": 200, "text.hinting": "no_hinting", "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.axisbelow": True, "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "xtick.major.width": .6, "ytick.major.width": .6, "hatch.linewidth": .5})
W1, W2 = 3.5, 6.5      # printed widths in inches: one column, full page


def save(fig, name, w, **kw):
    save_checked(fig, f"{F}/{name}.png", width_px=round(w * 600), dpi=600, **kw); plt.close(fig)


# ---------------------------------------------------------------- diagrams
def _canvas(h):
    fig = plt.figure(figsize=(W2, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W2); ax.set_ylim(0, h); ax.axis("off"); return fig, ax


def _band(ax, y, h, text, fill, sub=None):
    ax.add_patch(FancyBboxPatch((.08, y), W2 - .16, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec="none", gid="band", zorder=0))
    ax.text(.18, y + (h / 2 if sub is None else .7 * h), text, fontsize=8, va="center", ha="left", fontweight="bold")
    if sub:
        ax.text(.18, y + .33 * h, sub, fontsize=6.5, va="center", ha="left", linespacing=1.2)


def _box(ax, x, y, w, h, lines, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec="#333333", lw=.7, zorder=2))
    ax.text(x + w / 2, y + h / 2, "\n".join(lines), fontsize=7, ha="center", va="center", linespacing=1.35, zorder=3)


def _arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=.9, color="#333333", shrinkA=0, shrinkB=0, zorder=4, **kw))


def fig_architecture():
    bh, gap, n = .74, .13, 5; H = n * bh + (n - 1) * gap + .16
    fig, ax = _canvas(H)
    y = [H - .08 - (i + 1) * bh - i * gap for i in range(n)]; h, o = .5, .12
    for yi, t, c in zip(y, ("1  Sense", "2  Decide", "3  Select", "4  Act", "5  Learn"), ("#EAF3FA", "#F3F3F3", "#FDF3E1", "#F3F3F3", "#E8F5F0")):
        _band(ax, yi, bh, t, c)
    sx, dx, px, w = 1.12, 2.74, 4.36, 1.5
    _box(ax, sx, y[0] + o, w, h, ["Wheel speed and", "body speed"])
    _box(ax, dx, y[0] + o, 1.02, h, ["Low range ring", "36 rays, 0.05 m"])
    _box(ax, 3.88, y[0] + o, px + w - 3.88, h, ["72 LiDAR ranges, goal distance", "and bearing, own speed (77 values)"])
    _box(ax, sx, y[1] + o, w, h, ["Slip detector", "1 s window"])
    _box(ax, dx, y[1] + o, w, h, ["DWA planner", "short arc search"])
    _box(ax, px, y[1] + o, w, h, ["PPO policy", "two layers of 128"])
    _box(ax, sx, y[2] + o, px + w - sx, h, ["Planner drives if the nearest reading is under 0.35 m (0.60 m after slip);", "otherwise the policy drives"])
    _box(ax, sx, y[3] + o, 2.3, h, ["Forward speed and turn rate", "10 commands per second"])
    _box(ax, px - .54, y[3] + o, w + .54, h, ["Simulated rover (MuJoCo)", "200 physics steps per second"])
    _box(ax, px, y[4] + o, w, h, ["PPO update", "every 512 steps"])
    _box(ax, 1.9, y[4] + o, 2.06, h, ["Reward: progress, goal, crash,", "time, planner takeover"])
    top, bot = (lambda i: y[i] + o + h), (lambda i: y[i] + o)
    g = .015
    for x0, i in ((sx + w / 2, 0), (dx + .5, 0), (4.06, 0), (px + w / 2, 0), (sx + w / 2, 1), (dx + w / 2, 1), (px + w / 2, 1), (sx + 1.15, 2)):
        _arrow(ax, (x0, bot(i) - g), (x0, top(i + 1) + g))
    _arrow(ax, (sx + 2.3 + g, y[3] + o + h / 2), (px - .54 - g, y[3] + o + h / 2))
    _arrow(ax, (3.89, bot(3) - g), (3.89, top(4) + g))
    _arrow(ax, (3.96 + g, y[4] + o + h / 2), (px - g, y[4] + o + h / 2))
    xr = px + w + .28
    ax.add_line(Line2D([px + w + g, xr, xr], [y[4] + o + h / 2, y[4] + o + h / 2, y[1] + o + h / 2], color="#333333", lw=.9, ls=(0, (4, 2)), zorder=4))
    _arrow(ax, (xr, y[1] + o + h / 2), (px + w + g, y[1] + o + h / 2))
    save(fig, "fig1_architecture", W2, diagram=True)


def fig_study_design():
    bh, gap, n = .74, .13, 4; H = n * bh + (n - 1) * gap + .16
    fig, ax = _canvas(H)
    y = [H - .08 - (i + 1) * bh - i * gap for i in range(n)]; h, o = .5, .12
    subs = ("2 environments,\nnew layout each run", "6 other environments,\n1,000 layouts each", "6 environments,\n100 new layouts each", None)
    for yi, t, c, sb in zip(y, ("1  Pre-train", "2  Deploy", "3  Final test", "4  Compare"), ("#EAF3FA", "#F3F3F3", "#FDF3E1", "#E8F5F0"), subs):
        _band(ax, yi, bh, t, c, sb)
    x0, tot, g = 1.42, 4.86, .015
    w = (tot - 3 * .14) / 4; mid = [x0 + i * (w + .14) + w / 2 for i in range(4)]
    _box(ax, x0, y[0] + o, tot, h, ["10 policies, each trained from its own random seed for 2.0 million steps", "on sparse and dense layouts"])
    for i, t in enumerate((["Frozen policy"], ["Policy keeps", "learning"], ["Frozen policy", "+ safety layer"], ["Policy keeps learning", "+ safety layer"])):
        _box(ax, x0 + i * (w + .14), y[1] + o, w, h, t); _arrow(ax, (mid[i], y[0] + o - g), (mid[i], y[1] + o + h + g))
    x2 = x0 + 2 * (w + .14)
    _box(ax, x2, y[2] + o, 2 * w + .14, h, ["Policies after deployment against", "frozen policies, exploration off"])
    _box(ax, x0, y[3] + o, tot, h, ["Share of layouts reached, crashed and timed out,", "paired tests over the 10 policies"])
    for i in (0, 1):
        _arrow(ax, (mid[i], y[1] + o - g), (mid[i], y[3] + o + h + g))
    for i in (2, 3):
        _arrow(ax, (mid[i], y[1] + o - g), (mid[i], y[2] + o + h + g)); _arrow(ax, (mid[i], y[2] + o - g), (mid[i], y[3] + o + h + g))
    save(fig, "fig2_study_design", W2, diagram=True)


# ---------------------------------------------------------------- pictures of the simulation
def _img(ax, name, crop=None):
    im = plt.imread(f"{R}/{name}.png")[..., :3]
    if crop:
        h, w = im.shape[:2]; im = im[int(crop[2] * h):int(crop[3] * h), int(crop[0] * w):int(crop[1] * w)]
    ax.imshow(im, interpolation="lanczos"); ax.axis("off"); return im.shape


def fig_environments():
    fig, axs = plt.subplots(2, 4, figsize=(W2, 3.0)); fig.subplots_adjust(.01, .01, .99, .93, wspace=.03, hspace=.16)
    for ax, f in zip(axs.flat, ["sparse", "dense", *FAMS]):
        _img(ax, f"env_{f}", (.03, .91, .11, .985))
        ax.set_title(NAME[f] + (" (training)" if f in ("sparse", "dense") else ""), fontsize=8, pad=3)
    save(fig, "fig4_environments", W2)


def fig_paths():
    P = pd.read_csv("paper/example_paths.csv"); sel = json.load(open("paper/example_layouts.json"))
    fig, axs = plt.subplots(2, 3, figsize=(W2, 4.75)); fig.subplots_adjust(.015, .085, .985, .95, wspace=.05, hspace=.12)
    for ax, f in zip(axs.flat, FAMS):
        L = make_layout(f, sel[f]); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-3.12, 3.12); ax.set_ylim(-3.12, 3.12)
        ax.add_patch(Rectangle((-3, -3), 6, 6, fc="none", ec="#555555", lw=1.4))
        for o in L["walls"] + L["obstacles"]:
            low, mv = o.get("low"), o.get("move")
            kw = dict(fc="#FFFFFF" if low else ("#E9DDEB" if mv else "#BBBBBB"), ec="#777777", lw=.6, hatch="xxxx" if low else None, zorder=1)
            if o["type"] == "box":
                c, s = np.cos(o.get("yaw", 0)), np.sin(o.get("yaw", 0)); q = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [o["hx"], o["hy"]]
                ax.add_patch(Polygon(q @ np.array([[c, s], [-s, c]]) + [o["x"], o["y"]], **kw))
            else:
                if mv:
                    e = np.array([mv["ax"], mv["ay"]]) * mv["amp"]; ax.plot([o["x"] - e[0], o["x"] + e[0]], [o["y"] - e[1], o["y"] + e[1]], color="#9A7AA0", lw=.8, zorder=1)
                ax.add_patch(Circle((o["x"], o["y"]), o["r"], **kw))
        a = P[(P.family == f) & (P.arm == "frozen")]; b = P[(P.family == f) & (P.arm == "frozen_v2")]
        ax.plot(b.x, b.y, color=OI["sky"], lw=1.6, zorder=3)
        dw = b.dwa_drives.values.astype(bool); xs, ys = b.x.where(dw | np.r_[dw[1:], False]), b.y.where(dw | np.r_[dw[1:], False])
        ax.plot(xs, ys, color=OI["vermilion"], lw=1.6, zorder=3.1)
        ax.plot(a.x, a.y, color="black", lw=1.1, ls=(0, (3, 1.5)), zorder=4); ax.plot(a.x.iloc[-1], a.y.iloc[-1], "x", color="black", ms=6, mew=1.6, zorder=5)
        ax.plot(L["start"][0], L["start"][1], "s", color="black", ms=4, zorder=5); ax.add_patch(Circle(L["goal"], .3, fc="none", ec=OI["green"], lw=1.6, zorder=2))
        ax.set_title(NAME[f], pad=2)
    fig.legend(handles=[Line2D([], [], color="black", ls=(0, (3, 1.5)), lw=1.1, marker="x", ms=5, mew=1.4, label="Policy alone, crash at x"), Line2D([], [], color=OI["sky"], lw=1.8, label="With layer: policy drives"),
        Line2D([], [], color=OI["vermilion"], lw=1.8, label="With layer: planner drives"), Line2D([], [], color="black", marker="s", ls="", ms=4, label="Start"), Line2D([], [], color=OI["green"], marker="o", mfc="none", mew=1.4, ls="", ms=7, label="Goal")],
        loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, .012), columnspacing=1.3, handletextpad=.5)
    save(fig, "fig7_example_paths", W2)


# ---------------------------------------------------------------- results
def fig_training():
    c = pd.read_csv("step2/learning_curve_100k.csv"); fig, ax = plt.subplots(figsize=(W1, 2.3), layout="constrained")
    x = lambda q: q.k_end / 1000
    for s, q in c.groupby("seed"):
        ax.plot(x(q), q.success * 100, color="#AAAAAA", lw=.6, label="Single policies" if s == 0 else None)
    m = c.groupby("k_end").success.mean().reset_index(); ax.plot(m.k_end / 1000, m.success * 100, color=OI["black"], marker="o", ms=3, label="Mean of 10 policies")
    ax.yaxis.grid(True, color="#DDDDDD", lw=.5); ax.set_ylim(50, 100); ax.set_xlim(0, 2.08); ax.set_xlabel("Training steps (millions)"); ax.set_ylabel("Training episodes that\nreached the goal (%)")
    fig.legend(loc="outside upper center", ncol=2, frameon=False); save(fig, "fig5_training", W1)


def fig_stream():
    b = pd.read_csv(f"{D}/stream_blocks.csv"); fig, axs = plt.subplots(2, 3, figsize=(W2, 3.7), sharex=True, sharey=True, layout="constrained")
    for ax, f in zip(axs.flat, FAMS):
        for a, (lab, col, mk, ls) in ARM.items():
            q = b[(b.family == f) & (b.arm == a)]; x = q.block * 100 + 50
            ax.fill_between(x, q.crash_mean - q.crash_sd, q.crash_mean + q.crash_sd, color=col, alpha=.13, lw=0)
            ax.plot(x, q.crash_mean, color=col, marker=mk, ls=ls, label=lab if f == "clutter" else None)
        ax.set_title(NAME[f], loc="left", pad=3); ax.yaxis.grid(True, color="#DDDDDD", lw=.5); ax.set_ylim(0, 104); ax.set_xlim(0, 1000); ax.set_xticks([0, 250, 500, 750, 1000]); ax.set_yticks([0, 25, 50, 75, 100])
    fig.supxlabel("Layouts driven so far", fontsize=8); fig.supylabel("Crashes per 100 layouts (mean and SD, 10 policies)", fontsize=8)
    fig.legend(loc="outside upper center", ncol=3, frameon=False); save(fig, "fig6_learning_stream", W2)


def _stacked(csv, arms, labels, name, h):
    t = pd.read_csv(f"{D}/{csv}.csv").set_index(["family", "arm"]); fig, axs = plt.subplots(2, 3, figsize=(W2, h), sharex=True, sharey=True, layout="constrained")
    for ax, f in zip(axs.flat, FAMS):
        for i, a in enumerate(arms):
            left = 0
            for k, (lab, col, ha) in OUTC.items():
                v = t.loc[(f, a), k]; ax.barh(i, v, left=left, height=.72, color=col, hatch=ha, edgecolor="white" if ha else col, lw=0)
                if k == "success":
                    ax.text(v - 1.5 if v > 20 else 1.5, i, f"{v:.0f}", ha="right" if v > 20 else "left", va="center", fontsize=7, color="white") if v > 12 else ax.text(103, i, f"{v:.0f}", ha="left", va="center", fontsize=7, color=OI["blue"])
                left += v
        ax.set_yticks(range(len(arms)), labels); ax.set_ylim(len(arms) - .45, -.55); ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_title(NAME[f], loc="left", pad=3); ax.tick_params(axis="y", length=0)
    fig.supxlabel("Share of layouts (%)", fontsize=8)
    fig.legend(handles=[Patch(fc=c, hatch=ha, ec="white" if ha else c, lw=0, label=l) for l, c, ha in OUTC.values()], loc="outside upper center", ncol=3, frameon=False); save(fig, name, W2)


def fig_added():
    E = pd.read_csv("step5/equivalence.csv"); P = pd.read_csv(f"{D}/learning_added_per_policy.csv"); lim = (-38, 38)
    for hyp, test, name in (("H10", "deployment", "fig9a_learning_added_deployment"), ("H11", "exploration_off", "fig9b_learning_added_final_test")):
        fig, ax = plt.subplots(figsize=(W2 / 2, 2.55), layout="constrained")
        ax.axvspan(-5, 5, color="#EEEEEE", lw=0, zorder=0); ax.axvline(0, color="#999999", lw=.7, ls="--", zorder=1)
        for i, f in enumerate(FAMS):
            q = P[(P.test == test) & (P.family == f)]["diff"].values; e = E[(E.hypothesis == hyp) & (E.family == f)].iloc[0]
            assert abs(q.mean() - e.mean_diff) < 1e-6 and lim[0] < q.min() and q.max() < lim[1], (f, q)
            ax.plot(q, np.full(len(q), i + .24), "o", color="#8A8A8A", ms=2.6, mew=0, zorder=2)
            ax.errorbar(e.mean_diff, i - .12, xerr=[[e.mean_diff - e.ci90_low], [e.ci90_high - e.mean_diff]], fmt="D", color=OI["blue"], ms=4, capsize=2, lw=1.2, zorder=3)
        ax.set_yticks(range(6), [NAME[f] for f in FAMS]); ax.set_ylim(5.6, -.6); ax.set_xlim(*lim); ax.set_xticks([-30, -20, -10, 0, 10, 20, 30]); ax.xaxis.grid(True, color="#DDDDDD", lw=.5); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Change in success from learning (points)")
        fig.legend(handles=[Line2D([], [], color=OI["blue"], marker="D", ms=4, lw=1.2, label="Mean, 90% CI"), Line2D([], [], color="#8A8A8A", marker="o", ms=3, ls="", label="One policy"), Patch(fc="#EEEEEE", label="±5 points")],
                   loc="outside upper center", ncol=3, frameon=False, columnspacing=1, handletextpad=.5)
        save(fig, name, W2 / 2)


def fig_robot_parts():
    S = lambda **k: dict(fontsize=7, ha="center", va="center", **k)
    # (a) side view: x scale from the render itself: chassis is 0.30 m long
    fig, ax = plt.subplots(figsize=(W2 / 2, 2.35)); fig.subplots_adjust(.015, .02, .985, .98)
    im = plt.imread(f"{R}/robot_side.png")[..., :3]; H, W = im.shape[:2]; ax.imshow(im, interpolation="lanczos"); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(H * 1.0, H * .02)
    ln = dict(arrowstyle="-", lw=.6, color="#444444", shrinkB=0, shrinkA=1)
    for t, xy, xt in (("LiDAR: 72 beams, 3.5 m range,\n0.15 m above the floor", (.5, .345), (.27, .15)), ("Chassis 0.30 × 0.20 × 0.08 m,\n2.0 kg", (.70, .47), (.755, .29)),
                      ("Driven wheel,\nradius 0.04 m", (.40, .66), (.19, .775)), ("Free caster\nwheel", (.688, .655), (.82, .775))):
        ax.annotate(t, xy=(xy[0] * W, xy[1] * H), xytext=(xt[0] * W, xt[1] * H), arrowprops=ln, **S())
    save(fig, "fig3a_robot", W2 / 2)
    fig, ax = plt.subplots(figsize=(W2 / 2, 2.35)); fig.subplots_adjust(.015, .02, .985, .98)
    im = plt.imread(f"{R}/sensors.png")[..., :3]; H, W = im.shape[:2]; ax.imshow(im, interpolation="lanczos", aspect="auto"); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(H, 0)
    for t, xy, xt, c in (("LiDAR at 0.15 m passes\nover the low obstacle", (.40, .245), (.21, .15), "#004C78"), ("Low obstacle,\n0.08 m tall", (.50, .45), (.60, .93), "#333333"),
                         ("Low ring at 0.05 m\ndetects the low obstacle", (.36, .60), (.24, .90), "#8A3B00")):
        ax.annotate(t, xy=(xy[0] * W, xy[1] * H), xytext=(xt[0] * W, xt[1] * H), arrowprops=dict(ln, color=c), color=c, **S())
    save(fig, "fig3b_sensing", W2 / 2)


ALL = [fig_architecture, fig_study_design, fig_robot_parts, fig_environments, fig_paths, fig_training, fig_stream,
       lambda: _stacked("outcomes_late", ["frozen", "online", "frozen_v2", "online_v2"], ["Frozen", "Learning", "Frozen + layer", "Learning + layer"], "fig8_outcomes", 3.6),
       fig_added]


if __name__ == "__main__":
    bad = 0
    for f in ALL:
        try:
            f()
        except SystemExit as e:
            bad += 1; print(e)
    print("figures with problems:", bad); sys.exit(bad)
