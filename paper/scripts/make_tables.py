"""Recompute every results table of the paper from single runs: Tables 6 to 13 and A1 to A11.
Tables 1 to 5 of the paper hold no results. Reads paper/run_data/ (python paper/scripts/build_run_data.py), run from the top folder:

    python paper/scripts/make_tables.py --check     recompute and compare with paper/tables/ (the values in the paper)
    python paper/scripts/make_tables.py --write     recompute and overwrite paper/tables/"""
import itertools, os, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata, t as student

DATA, OUT = "paper/run_data", "paper/tables"
ENV = ["Clutter", "Corridor", "Dead end", "Moving obstacles", "Slippery floor", "Low obstacles"]
OUTCOMES = ["reached", "crashed", "timed out"]
DL1, DL2, WEAK, NOM = "commands 0.1 s late", "commands 0.2 s late", "half acceleration and braking", "unchanged robot"


# ---------------------------------------------------------------- statistics
def signed_rank(d):
    """Exact two-sided Wilcoxon signed-rank test over all sign patterns, zeros dropped, ties share their mean rank.
    Returns the p-value and the matched-pairs rank-biserial correlation."""
    d = np.round(np.asarray(d, float), 9); d = d[d != 0]
    if len(d) == 0:
        return 1.0, 0.0
    r = rankdata(np.abs(d)); w = float((np.sign(d) * r).sum())
    s = np.array(list(itertools.product([-1, 1], repeat=len(d)))) @ r
    return float((np.abs(s) >= abs(w) - 1e-9).mean()), w / r.sum()


def holm(p):
    p = np.asarray(p, float); q = np.empty(len(p)); m = 0.0
    for k, i in enumerate(np.argsort(p, kind="stable")):
        m = max(m, min(1.0, (len(p) - k) * p[i])); q[i] = m
    return q


def interval(d, level):
    h = student.ppf((1 + level) / 2, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return d.mean() - h, d.mean() + h


def equivalence(d, margin=5.0):
    """Two one-sided t-tests: is the mean difference inside +-margin points?"""
    se, v = d.std(ddof=1) / len(d) ** .5, len(d) - 1
    return max(student.sf((d.mean() + margin) / se, v), student.cdf((d.mean() - margin) / se, v))


# ---------------------------------------------------------------- text of a cell
TIES = set()      # pairs of texts that are both correct, e.g. 88.95 printed as 88.9 or 89.0


def num(v, k=1):
    clean = lambda s: s[1:] if s.startswith("-") and float(s) == 0 else s
    s = clean(f"{v:.{k}f}"); a, b = (clean(f"{v + d:.{k}f}") for d in (-1e-9, 1e-9))
    if a != b:                                         # exactly half-way between two printed values
        TIES.update({(a, b), (b, a), ("+" + a, "+" + b), ("+" + b, "+" + a)})
    return s


def agree(new, old):
    """True if two cells show the same numbers; an exact rounding tie may be printed either way."""
    x, y = new.split(" / "), old.split(" / ")
    return len(x) == len(y) and all(i == j or (i, j) in TIES for i, j in zip(x, y))


def sgn(v):
    s = num(v); return s if float(s) == 0 or s.startswith("-") else "+" + s


def three(v):
    return " / ".join(num(v[o]) for o in OUTCOMES)


# ---------------------------------------------------------------- data
def load(name):
    p = f"{DATA}/{name}.csv"
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found. Run python unpack_results.py and python paper/scripts/build_run_data.py first.")
    d = pd.read_csv(p, low_memory=False)
    for o in OUTCOMES:
        d[o] = d.outcome.eq(o).astype(float)
    return d


def pooled(d, by):
    return d.groupby(by)[OUTCOMES].mean() * 100


def per_policy(d):
    """Per policy: the share in each environment, averaged over the six environments."""
    g = d.groupby(["policy", "environment"])[OUTCOMES].mean()
    assert (g.groupby("policy").size() == 6).all() and len(g) == 60
    return g.groupby("policy").mean() * 100


def grid(d, conditions, environments=ENV):
    """Reached / crashed / timed out for each environment (rows) and condition (columns)."""
    v = pooled(d, ["environment", "condition"])
    return [[e] + [three(v.loc[(e, c)]) for c in conditions] for e in environments]


def paired(blocks):
    """Each block: (title, [(row name, A, B)]) with A and B tables per policy. One Holm correction per block."""
    rows = []
    for title, comps in blocks:
        T = [(name, o, (A[o] - B[o]).sort_index().to_numpy()) for name, A, B in comps for o in ("reached", "crashed")]
        assert all(len(d) == 10 for *_, d in T)
        R = [signed_rank(d) for *_, d in T]
        # the order of equal p-values does not change Holm's result
        q = holm([p for p, _ in R]); cell = {}
        for (name, o, d), (_, r), h in zip(T, R, q):
            lo, hi = interval(d, .95); cell[(name, o)] = [sgn(d.mean()), f"[{num(lo)}, {num(hi)}]", f"{h:.3f}", num(r, 2)]
        rows += [[title, name] + cell[(name, "reached")] + cell[(name, "crashed")] for name, *_ in comps]
    return ["Comparison", "Row", "Reached: difference", "95% CI", "p", "r", "Crashed: difference", "95% CI ", "p ", "r "], rows


def by_env(d, environments=ENV):
    """{environment: table per policy}"""
    g = d.groupby(["environment", "policy"])[OUTCOMES].mean() * 100; return {e: g.loc[e] for e in environments}


# ---------------------------------------------------------------- the tables
def tables():
    T = {}
    m = load("06_main_deployment"); late, first = m[m.layout >= 6500], m[m.layout < 6150]; both = pd.concat([first, late])
    C = lambda d, c: d[d.condition == c]
    FL, LL = "frozen + safety layer", "learning + safety layer"

    # Table 6: learning without the layer
    f50, a50 = load("02_frozen_50_test_layouts"), load("07_after_learning_without_layer")
    a50 = a50[(a50.condition == "learning") & (a50.fam_adapted == a50.environment)]
    cr = lambda c: C(late, c).groupby(["environment", "policy"]).crashed.sum()
    ok = lambda d: d[d.environment.isin(ENV)].groupby(["environment", "policy"]).reached.mean() * 100
    A, B, S0, S1 = cr("frozen"), cr("learning"), ok(f50), ok(a50)
    p1, p2 = (holm([signed_rank((y.loc[e] - x.loc[e]).to_numpy())[0] for e in ENV]) for x, y in ((A, B), (S0, S1)))
    T["table_06"] = (["Environment", "Crashes in layouts 501-1,000: frozen", "learning", "p", "Success after deployment (%): frozen", "learning ", "p "],
                     [[e, num(A.loc[e].mean()), num(B.loc[e].mean()), f"{p1[i]:.3f}", num(S0.loc[e].mean()), num(S1.loc[e].mean()), f"{p2[i]:.3f}"] for i, e in enumerate(ENV)])
    # Tables 7 and 8
    T["table_07"] = (["Environment", "Frozen", "Frozen + layer", "DWA", "DWA + layer sensing"], grid(both, ["frozen", FL, "planner alone", "planner alone with layer sensing"]))
    T["table_08"] = (["Environment", "Frozen", "Keeps learning", "Frozen + layer", "Keeps learning + layer"], grid(late, ["frozen", "learning", FL, LL]))
    # Table 9: equivalence
    r = load("08_final_test_exploration_off"); cells = {}
    during, after = (C(late, LL), C(late, FL)), (C(r, "learned with safety layer, tested with safety layer"), C(r, FL))
    for k, (x, y) in enumerate((during, after)):
        x, y = by_env(x), by_env(y); D = [(x[e].reached - y[e].reached).to_numpy() for e in ENV]; q = holm([equivalence(d) for d in D])
        for e, d, h in zip(ENV, D, q):
            lo, hi = interval(d, .90); cells[(e, k)] = [sgn(d.mean()), f"[{num(lo)}, {num(hi)}]", "yes" if h < .05 else "inconclusive"]
    T["table_09"] = (["Environment", "During deployment: difference", "90% CI", "Within 5 points", "After deployment: difference", "90% CI ", "Within 5 points "], [[e] + cells[(e, 0)] + cells[(e, 1)] for e in ENV])
    # Table 10: changed robots
    s = load("09_simple_rule_and_changed_robots"); s50 = s[(s.layout < 8550)]; NL, SL = "frozen, no layer", "frozen, safety layer"
    P = {(b, c): per_policy(s50[(s50.robot == b) & (s50.condition == c)]) for b in s.robot.unique() for c in (NL, SL)}
    order = [NOM, "20% smaller", "20% larger", "3x range noise, 5% dropped beams", DL1, DL2, "twice the chassis mass", WEAK]
    q = holm([signed_rank(P[(b, SL)][o] - P[(b, NL)][o])[0] for b in order[1:] for o in ("reached", "crashed")])
    def need(b):                                       # distance required by the stopping condition at 0.5 m/s (r = 0.20 m, 0.1 s cycle not included)
        size, delay, brake = {"20% smaller": .16, "20% larger": .24}.get(b, .20), {DL1: .1, DL2: .2}.get(b, 0), .5 if b == WEAK else 1.0
        return size + .5 * delay + .25 / (2 * brake)
    T["table_10"] = (["Robot", "Required distance (m)", "Reached (%): policy", "+ layer", "p", "Crashed (%): policy", "+ layer ", "p "],
                     [[b, f"{need(b):.3f}"] + [w for j, o in enumerate(("reached", "crashed")) for w in (num(P[(b, NL)][o].mean()), num(P[(b, SL)][o].mean()), "--" if i == 0 else f"{q[2 * (i - 1) + j]:.3f}")] for i, b in enumerate(order)])
    # Table 11: stopping condition
    st = load("12_stopping_condition"); st = st[st.analysed]
    AR = [NL, SL, SL + ", longer distance", SL + ", informed planner", SL + ", informed planner and longer distance"]
    Q = {(b, c): per_policy(st[(st.robot == b) & (st.condition == c)]) for b, c in st[["robot", "condition"]].drop_duplicates().itertuples(index=False)}
    T["table_11"] = (["Robot", "No layer", "Safety layer", "+ distance", "+ informed", "+ both"], [[b] + [three(Q[(b, c)].mean()) if (b, c) in Q else "--" for c in AR] for b in (NOM, DL1, DL2, WEAK)])
    # Table 12: takeover penalty
    l = load("11_takeover_penalty"); l = l[l.layout >= 8500]; CD = ["Corridor", "Dead end"]
    fz = s[(s.robot == NOM) & (s.condition == SL) & (s.layout >= 8500) & s.environment.isin(CD)].assign(condition=FL); pen = pd.concat([fz, l]); WP, NP = LL + ", with penalty", LL + ", no penalty"
    T["table_12"] = (["Environment", "Frozen + layer", "Learning + layer, penalty", "Learning + layer, no penalty"], grid(pen, [FL, WP, NP], CD))
    # Table 13: position error
    e8 = load("18_position_error"); LV = [0, .02, .05, .10]; E = {(p, c): per_policy(e8[(e8.position_error == p) & (e8.condition == c)]) for p in LV for c in (NL, SL)}
    wrong = (e8.believed_step >= 0) & ((e8.believed_step < e8.steps) | (e8.outcome != "reached"))      # believed to be there, but was not
    b8 = e8.copy()
    for o in OUTCOMES:
        b8[o] = b8[o].where(~wrong, 0.0)
    rows = []
    for p in LV:
        x = e8[(e8.position_error == p) & (e8.condition == SL)]
        rows.append(["Run ends truly at the goal", f"{p:.0%}" if p else "exact position", three(E[(p, NL)].mean()), three(E[(p, SL)].mean()), f"{(p * x.path_m).median():.2f}" if p else "--"])
    for p in LV[1:]:
        cells = []
        for c in (NL, SL):
            k = (e8.position_error == p) & (e8.condition == c)
            cells.append(three(per_policy(b8[k]).mean()) + " / " + num(100 * wrong[k].mean()))
        rows.append(["Run ends where the robot believes the goal to be", f"{p:.0%}"] + cells + [f"{e8[k & wrong].believed_true_dist_m.median():.2f}"])
    T["table_13"] = (["Rule", "Position error", "No layer", "Safety layer", "Error at the end, or distance from the goal when stopped off target (m)"], rows)

    # Appendix
    L0 = "frozen + LiDAR-only layer"; LR, LS = L0 + " + low ring", L0 + " + slip detector"
    T["table_A01"] = (["Environment", "No layer", "LiDAR only", "+ low ring", "+ slip detector", "+ both"], grid(first, ["frozen", L0, LR, LS, FL]))
    base = s[(s.robot == NOM) & (s.layout < 8700)]; N3, N6 = "frozen, stop-and-turn, narrow", "frozen, stop-and-turn, wide"
    T["table_A02"] = (["Environment", "No layer", "Stop-and-turn, narrow", "Stop-and-turn, wide", "Planner layer"], grid(base, [NL, N3, N6, SL]))
    inf = load("10_informed_planner_exploratory"); I = {b: per_policy(inf[inf.robot == b]) for b in (DL1, DL2, WEAK)}
    q = dict(zip([(b, o, c) for b in I for o in ("reached", "crashed") for c in (SL, NL)], holm([signed_rank(I[b][o] - P[(b, c)][o])[0] for b in I for o in ("reached", "crashed") for c in (SL, NL)])))
    T["table_A03"] = (["Robot", "Reached (%): policy", "+ layer", "+ informed", "p", "Crashed (%): policy", "+ layer ", "+ informed ", "p "],
                      [[b] + [w for o in ("reached", "crashed") for w in (num(P[(b, NL)][o].mean()), num(P[(b, SL)][o].mean()), num(I[b][o].mean()), f"{q[(b, o, SL)]:.3f}")] for b in I])
    v = pooled(s50, ["robot", "condition", "environment"])
    T["table_A04"] = (["Environment"] + [f"{b}: {c}" for b in (DL1, DL2, WEAK) for c in ("policy", "+ layer")], [[e] + [three(v.loc[(b, c, e)]) for b in (DL1, DL2, WEAK) for c in (NL, SL)] for e in ENV])
    v = pooled(st, ["robot", "condition", "environment"])
    T["table_A05"] = (["Environment", "Unchanged robot, layer", "No layer", "Safety layer", "+ distance", "+ informed", "+ both"], [[e] + [three(v.loc[(b, c, e)]) for b, c in [(NOM, SL)] + [(WEAK, c) for c in AR]] for e in ENV])
    env = lambda x, y, k=ENV: (lambda a, b: [(e, a[e], b[e]) for e in k])(by_env(x, k), by_env(y, k))
    T["table_A06"] = paired([("Frozen + layer - frozen", env(C(both, FL), C(both, "frozen"))), ("Learning + layer - frozen + layer, during deployment", env(*during)),
                             ("Learning + layer - frozen + layer, after deployment, exploration off", env(*after)), ("Post hoc: frozen + layer - learning without the layer", env(C(late, FL), C(late, "learning")))])
    T["table_A07"] = paired([("LiDAR + low ring - LiDAR only", env(C(first, LR), C(first, L0))), ("LiDAR + slip detector - LiDAR only", env(C(first, LS), C(first, L0))),
                             ("Planner layer - stop-and-turn, narrow", env(C(base, SL), C(base, N3))), ("Planner layer - stop-and-turn, wide", env(C(base, SL), C(base, N6))),
                             ("Planner layer - no layer (repeat on new layouts)", env(C(base, SL), C(base, NL))), ("LiDAR-only layer - no layer (exploratory)", env(C(first, L0), C(first, "frozen")))])
    K = (DL1, DL2, WEAK)
    T["table_A08"] = paired([(t, [(b, Q[(b, x)], Q[(b, y)]) for b in K]) for t, x, y in (("Informed planner - ordinary layer", AR[3], AR[1]), ("Longer distance - ordinary layer", AR[2], AR[1]), ("Informed planner with longer distance - informed planner", AR[4], AR[3]))])
    T["table_A09"] = paired([(t, env(C(pen, x), C(pen, y), CD)) for t, x, y in (("Learning with penalty - frozen, both + layer", WP, FL), ("Learning without penalty - frozen, both + layer", NP, FL), ("Learning + layer: no penalty - penalty", NP, WP))])
    v = pooled(e8, ["condition", "position_error", "environment"])
    T["table_A10"] = (["Environment", "Condition", "Exact position", "2% error", "5% error", "10% error"], [[e, n] + [three(v.loc[(c, p, e)]) for p in LV] for e in ENV for n, c in (("No layer", NL), ("Safety layer", SL))])
    T["table_A11"] = paired([("Safety layer - no layer", [(f"{p:.0%} error", E[(p, SL)], E[(p, NL)]) for p in LV[1:]]), ("With the layer: position error - exact position", [(f"{p:.0%} error", E[(p, SL)], E[(0, SL)]) for p in LV[1:]])])
    return T


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--check"; bad = cells = 0
    if mode not in ("--check", "--write"):
        raise SystemExit(__doc__)
    os.makedirs(OUT, exist_ok=True)
    for name, (head, rows) in tables().items():
        new, path = pd.DataFrame(rows, columns=head), f"{OUT}/{name}.csv"
        if mode == "--write":
            new.to_csv(path, index=False); print("wrote", path); continue
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        k = new.size if old.shape != new.shape else sum(not agree(str(a), b) for a, b in zip(new.to_numpy().ravel(), old.to_numpy().ravel()))
        cells += new.size; bad += k
        print(f"{name}: {'matches the paper' if k == 0 else str(k) + ' value(s) DIFFER'}")
    if mode == "--check":
        print(f"{cells - bad} of {cells} table cells match."); return bad == 0
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
