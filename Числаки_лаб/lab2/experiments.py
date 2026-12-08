import math
import os
from decimal import Decimal, getcontext

import numpy as np
import pandas as pd

import plotstyle as ps
from plotstyle import plt
from methods import (grid_search, dichotomy, golden_section, fibonacci_search,
                     fibonacci_index, fib_numbers, brent, METHODS, TAU)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

A0, B0 = -2.0, 2.0
L0 = B0 - A0
C, R = 0.37, 0.4
MD = []


def md(s=""):
    MD.append(s)
    print(s)


def md_df(df, floatfmt=None):
    cols = list(df.columns)
    md("| " + " | ".join(cols) + " |")
    md("|" + "|".join("---" for _ in cols) + "|")
    for _, row in df.iterrows():
        md("| " + " | ".join(fmt(v) for v in row.values) + " |")
    md()


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isnan(v):
            return "—"
        if math.isinf(v):
            return "∞"
        if v == 0:
            return "0"
        if abs(v) < 1e-3 or abs(v) >= 1e5:
            return f"{v:.3e}"
        return f"{v:.6g}"
    return str(v)





FUNCS = {
    "f1": (lambda x: x, -2.0, -2.0, -2.0, "x"),
    "f2": (lambda x: -x, 2.0, 2.0, -2.0, "−x"),
    "f3": (lambda x: (x - C) ** 2, C, C, 0.0, "(x−c)²"),
    "f4": (lambda x: abs(x - C), C, C, 0.0, "|x−c|"),
    "f5": (lambda x: (x - C) ** 4, C, C, 0.0, "(x−c)⁴"),
    "f6": (lambda x: max(abs(x - C) - R, 0.0) ** 2, C - R, C + R, 0.0,
           "max{|x−c|−r,0}²"),
}
EXTRA = {
    "f0": (lambda x: 1.0, -2.0, 2.0, 1.0, "1"),
    "(x−2)²": (lambda x: (x - 2.0) ** 2, 2.0, 2.0, 0.0, "(x−2)²"),
}
MNAMES = list(METHODS)
SLUG = {"сетка": "grid", "дихотомия": "dichotomy", "золотое сечение": "golden",
        "Фибоначчи": "fibonacci"}
SLUG3 = {"дихотомия δ=1e-3": "dichotomy_delta1e-3", "дихотомия δ=1e-7": "dichotomy_delta1e-7",
         "золотое сечение": "golden", "Фибоначчи, m=30": "fibonacci_m30"}


def dist_to_set(x, lo, hi):
    return max(lo - x, 0.0, x - hi)


def errors(res, spec):
    f, lo, hi, fstar, _ = spec
    if res["x"] is None:
        return float("nan"), float("nan")
    return dist_to_set(res["x"], lo, hi), f(res["x"]) - fstar


def row_of(fname, res, spec, key, keyval):
    ex, ef = errors(res, spec)
    return {"функция": fname, "метод": res["method"], key: keyval,
            "Nf": res["nf"], "итер.": res["iters"], "L": res["L"], "x̂": res["x"],
            "E_x": ex, "E_f": ef, "остановка": res["reason"]}





def nf_theory(method, eps):
    if method == "сетка":
        return math.ceil(L0 / eps) + 1
    if method == "дихотомия":
        d = eps / 2
        k = math.ceil(math.log2((L0 - d) / (2 * eps - d)))
        return 2 + 2 * k + 1
    if method == "золотое сечение":
        k = math.ceil(math.log(2 * eps / L0) / math.log(TAU))
        return 2 + (k + 1) + 1
    if method == "Фибоначчи":
        m = fibonacci_index(L0, eps, eps / 2)
        return 2 + m + 1
    raise KeyError(method)





def task3():
    md("# Задание 3")
    f = FUNCS["f3"][0]
    runs = {
        "дихотомия δ=1e-3": dichotomy(f, A0, B0, delta=1e-3, maxiter=30),
        "дихотомия δ=1e-7": dichotomy(f, A0, B0, delta=1e-7, maxiter=30),
        "золотое сечение": golden_section(f, A0, B0, maxiter=60),
        "Фибоначчи, m=30": fibonacci_search(f, A0, B0, m=30, delta=1e-9),
    }
    series = {}
    for name, r in runs.items():
        Ls = [h["b"] - h["a"] for h in r["history"]]
        rk = [Ls[i + 1] / Ls[i] for i in range(len(Ls) - 1)]
        series[name] = (Ls, rk)
        pd.DataFrame({"k": range(len(Ls)), "L_k": Ls,
                      "r_k": rk + [np.nan]}).to_csv(
            os.path.join(RES, "task3_" + SLUG3[name] + ".csv"),
            index=False)


    def dich_L(k, d):
        return d + (L0 - d) / 2 ** k

    md("### Дихотомия: наблюдаемые r_k и формула r_k = 1/2 + δ/(2L_k)")
    rows = []
    for d, nm in [(1e-3, "дихотомия δ=1e-3"), (1e-7, "дихотомия δ=1e-7")]:
        Ls, rk = series[nm]
        for k in [0, 1, 5, 10, 12, 15, 20, 25, 29]:
            if k < len(rk):
                rows.append({"δ": d, "k": k, "L_k": Ls[k],
                             "L_k по формуле": dich_L(k, d), "r_k": rk[k],
                             "1/2+δ/(2L_k)": 0.5 + d / (2 * Ls[k])})
    md_df(pd.DataFrame(rows))

    Ls, rk = series["золотое сечение"]
    dev = max(abs(x - TAU) for x in rk[:40])
    md(f"Золотое сечение: max|r_k − τ| на первых 40 шагах = {dev:.2e}; "
       f"на шагах 40–59: {max(abs(x - TAU) for x in rk[40:]):.2e} "
       f"(L_40 = {Ls[40]:.2e}, L_59 = {Ls[59]:.2e}).")
    md()

    md("### Фибоначчи (m = 30): r_k и F_{m−k−1}/F_{m−k}")
    Fn = fib_numbers(30)
    Ls, rk = series["Фибоначчи, m=30"]
    rows = []
    for k in list(range(0, 4)) + list(range(23, len(rk))):
        j = 30 - k
        theo = Fn[j - 1] / Fn[j] if j >= 3 else None
        rows.append({"k": k, "уровень j": j, "L_k": Ls[k], "r_k": rk[k],
                     "F_{j−1}/F_j": theo if theo else float("nan")})
    md_df(pd.DataFrame(rows))
    md(f"Итог: L_final = {Ls[-1]:.4e}, L0/F_30 + δ = {L0 / Fn[30] + 1e-9:.4e}, "
       f"F_29/F_30 = {Fn[29] / Fn[30]:.12f}, τ = {TAU:.12f}.")
    md()


    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    style = [("дихотомия δ=1e-3", 0, "o"), ("дихотомия δ=1e-7", 6, "s"),
             ("золотое сечение", 1, "^"), ("Фибоначчи, m=30", 2, "D")]
    for nm, ci, mk in style:
        Ls, _ = series[nm]
        ax.semilogy(range(len(Ls)), Ls, marker=mk, ms=3.5, color=ps.SERIES[ci], label=nm)
    ax.axhline(1e-3, color=ps.SERIES[0], lw=0.8, ls=":")
    ax.text(31, 1.4e-3, "δ = 10⁻³", color=ps.MUTED, fontsize=8)
    ax.set_xlabel("номер итерации k")
    ax.set_ylabel("L_k")
    ax.set_title("Длина интервала неопределённости, f = (x − 0.37)²")
    ax.legend(fontsize=8)
    ps.save(fig, os.path.join(FIG, "task3_Lk.png"))

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for nm, ci, mk in style:
        _, rk = series[nm]
        ax.plot(range(len(rk)), rk, marker=mk, ms=3.5, color=ps.SERIES[ci], label=nm)
    kk = np.arange(30)
    ax.plot(kk, 0.5 + 1e-3 / (2 * dich_L(kk, 1e-3)), color=ps.INK, lw=1, ls="--",
            label="формула 1/2 + δ/(2L_k), δ=10⁻³")
    ax.axhline(TAU, color=ps.MUTED, lw=0.8, ls=":")
    ax.text(45, TAU + 0.015, "τ ≈ 0.618", color=ps.MUTED, fontsize=8)
    ax.set_xlabel("номер итерации k")
    ax.set_ylabel("r_k = L_{k+1} / L_k")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Отношение соседних длин")
    ax.legend(fontsize=8, loc="center right")
    ps.save(fig, os.path.join(FIG, "task3_rk.png"))





def task4():
    md("# Задание 4")
    rows = []
    for fname, spec in FUNCS.items():
        for eps in [1e-2, 1e-4, 1e-6]:
            for mn in MNAMES:
                r = METHODS[mn](spec[0], A0, B0, eps=eps)
                rw = row_of(fname, r, spec, "εx", eps)
                rw["Nf теор."] = nf_theory(mn, eps)
                rows.append(rw)
    acc = pd.DataFrame(rows)
    acc.to_csv(os.path.join(RES, "task4_accuracy.csv"), index=False)
    md("## 4.2 Заданная точность")
    for eps in [1e-2, 1e-4, 1e-6]:
        md(f"### εx = {eps:g}")
        md_df(acc[acc["εx"] == eps][["функция", "метод", "Nf", "Nf теор.", "L", "x̂",
                                    "E_x", "E_f", "остановка"]])

    md("## 4.1 Проверка f0 = 1 и граничного минимума (x − 2)², εx = 1e-4")
    rows = []
    for fname, spec in EXTRA.items():
        for mn in MNAMES:
            r = METHODS[mn](spec[0], A0, B0, eps=1e-4)
            rows.append(row_of(fname, r, spec, "εx", 1e-4))
    ex = pd.DataFrame(rows)
    ex.to_csv(os.path.join(RES, "task4_extra.csv"), index=False)
    md_df(ex[["функция", "метод", "Nf", "L", "x̂", "E_x", "E_f", "остановка"]])

    md("## 4.3 Заданный бюджет")
    rows = []
    for fname in ["f3", "f6"]:
        spec = FUNCS[fname]
        for N in [10, 20, 40]:
            for mn in MNAMES:
                r = METHODS[mn](spec[0], A0, B0, budget=N)
                rows.append(row_of(fname, r, spec, "бюджет N", N))
    bud = pd.DataFrame(rows)
    bud.to_csv(os.path.join(RES, "task4_budget.csv"), index=False)
    md_df(bud[["функция", "метод", "бюджет N", "Nf", "итер.", "L", "x̂", "E_x", "E_f",
               "остановка"]])


    epss = [1e-2, 1e-4, 1e-6]
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for i, mn in enumerate(MNAMES):
        sub = acc[(acc["функция"] == "f3") & (acc["метод"] == mn)]
        meas = sub[sub["остановка"] != "превышен лимит"]
        ax.loglog(meas["εx"], meas["Nf"], marker=ps.MARKERS[i], color=ps.SERIES[i],
                  label=mn)
        lim = sub[sub["остановка"] == "превышен лимит"]
        if len(lim):
            ax.loglog(lim["εx"], lim["Nf"], marker=ps.MARKERS[i], mfc="none",
                      ls="none", color=ps.SERIES[i], ms=8,
                      label=f"{mn}: теория, превышен лимит")
        ee = np.logspace(-6, -2, 30)
        ax.loglog(ee, [nf_theory(mn, e) for e in ee], color=ps.SERIES[i], lw=0.8,
                  ls=":")
    ax.axhline(1e5, color=ps.MUTED, lw=0.8, ls="--")
    ax.text(1.3e-6, 1.3e5, "лимит сетки 10⁵", color=ps.MUTED, fontsize=8)
    ax.invert_xaxis()
    ax.set_xlabel("требуемая точность εx")
    ax.set_ylabel("Nf")
    ax.set_title("Затраты от точности, f3 (пунктир — оценка задания 3)")
    ax.legend(fontsize=8)
    ps.save(fig, os.path.join(FIG, "task4_nf_vs_eps.png"))


    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for i, mn in enumerate(MNAMES):
        pts = []
        for N in range(8, 61, 2):
            r = METHODS[mn](FUNCS["f3"][0], A0, B0, budget=N)
            pts.append((r["nf"], r["L"]))
        ax.semilogy([p[0] for p in pts], [p[1] for p in pts], marker=ps.MARKERS[i],
                    ms=3.5, color=ps.SERIES[i], label=mn)
    nn = np.arange(8, 61)
    ax.semilogy(nn, L0 * TAU ** (nn - 4.0), color=ps.INK, lw=0.8, ls="--",
                label="L₀·τ^(N−4) (золотое сечение)")
    ax.set_xlabel("Nf (фактические затраты)")
    ax.set_ylabel("итоговая длина L")
    ax.set_title("Длина интервала при заданном бюджете N = 8…60, f3")
    ax.legend(fontsize=8)
    ps.save(fig, os.path.join(FIG, "task4_L_vs_nf.png"))


    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=False)
    for ax, fname in zip(axes, ["f3", "f5"]):
        spec = FUNCS[fname]
        for i, mn in enumerate(MNAMES):
            ex_l, ef_l, nf_l = [], [], []
            for N in range(8, 61, 4):
                r = METHODS[mn](spec[0], A0, B0, budget=N)
                ex, ef = errors(r, spec)
                nf_l.append(r["nf"])
                ex_l.append(max(ex, 1e-18))
                ef_l.append(max(ef, 1e-40))
            ax.semilogy(nf_l, ex_l, marker=ps.MARKERS[i], ms=3.5, color=ps.SERIES[i],
                        label=f"{mn}: E_x")
            ax.semilogy(nf_l, ef_l, marker=ps.MARKERS[i], ms=3.5, mfc="none", lw=1,
                        ls="--", color=ps.SERIES[i], label=f"{mn}: E_f")
        ax.set_title(f"{fname} = {spec[4]}: ошибки от затрат")
        ax.set_xlabel("Nf")
        ax.set_ylabel("ошибка")
    axes[0].legend(fontsize=7, ncol=2)
    ps.save(fig, os.path.join(FIG, "task4_err_vs_nf.png"))
    return acc, bud





def g(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


def task5():
    md("# Задание 5")
    segs = [(-2.0, 2.0), (0.5, 2.0)]
    rows = []
    hist_tables = {}
    for (a, b) in segs:
        for mn in MNAMES:
            r = METHODS[mn](g, a, b, eps=1e-4)
            ex = abs(r["x"] - 1.2)
            ef = r["fx"] - 0.0
            excl = None
            if mn != "сетка":
                for h in r["history"]:
                    if not (h["a"] <= 1.2 <= h["b"]):
                        excl = h
                        break
                hist_tables[(a, b, mn)] = r["history"]
            rows.append({"отрезок": f"[{a:g}, {b:g}]", "метод": mn, "Nf": r["nf"],
                         "L": r["L"], "x̂": r["x"], "g(x̂)": r["fx"], "E_x": ex,
                         "E_f": ef, "остановка": r["reason"],
                         "шаг исключения": excl["k"] if excl else "—",
                         "сравнение": (f"g({excl['c']:.4f})={excl['fc']:.4f} ≤ "
                                       f"g({excl['d']:.4f})={excl['fd']:.4f} → [a,d]"
                                       if excl and excl["fc"] <= excl["fd"] else
                                       (f"g(c)>g(d) → [c,b]" if excl else "—"))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task5_results.csv"), index=False)
    md_df(df)

    for mn in ["дихотомия", "золотое сечение", "Фибоначчи"]:
        hs = hist_tables[(-2.0, 2.0, mn)]
        md(f"### История интервалов: {mn}, [−2, 2] (первые шаги)")
        trows = []
        for h in hs[:7]:
            trows.append({"k": h["k"], "c": h["c"], "d": h["d"], "g(c)": h["fc"],
                          "g(d)": h["fd"], "a_k": h["a"], "b_k": h["b"],
                          "1.2 ∈ [a_k,b_k]": "да" if h["a"] <= 1.2 <= h["b"] else "нет"})
        md_df(pd.DataFrame(trows))
        pd.DataFrame(hs).drop(columns=[c for c in ("nodes", "vals") if c in hs[0]],
                              errors="ignore").to_csv(
            os.path.join(RES, f"task5_history_{SLUG[mn]}.csv"), index=False)


    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, (a, b) in zip(axes, segs):
        xx = np.linspace(a, b, 1200)
        ax.plot(xx, [g(x) for x in xx], color=ps.INK, lw=1.6, label="g(x)")
        sub = df[df["отрезок"] == f"[{a:g}, {b:g}]"]
        for i, (_, rw) in enumerate(sub.iterrows()):
            ax.plot(rw["x̂"], rw["g(x̂)"], marker=ps.MARKERS[i], ls="none", ms=9,
                    mfc="none", mew=1.8, color=ps.SERIES[i], label=rw["метод"])
        ax.axvline(1.2, color=ps.MUTED, lw=0.8, ls=":")
        if a < 0.1625 < b:
            ax.axvline(0.1625, color=ps.SERIES[7], lw=0.8, ls="--")
            ax.text(0.21, 1.35, "смена ветви\nx = 0.1625", fontsize=8, color=ps.MUTED)
        ax.set_title(f"g(x) на [{a:g}, {b:g}]")
        ax.set_xlabel("x")
    axes[0].legend(fontsize=8, loc="upper left")
    ps.save(fig, os.path.join(FIG, "task5_g.png"))

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for i, mn in enumerate(["дихотомия", "золотое сечение", "Фибоначчи"]):
        hs = hist_tables[(-2.0, 2.0, mn)][:16]
        ks = [h["k"] for h in hs]
        ci = MNAMES.index(mn)
        ax.plot(ks, [h["a"] for h in hs], color=ps.SERIES[ci], marker=ps.MARKERS[ci],
                ms=3.5, label=f"{mn}: a_k, b_k")
        ax.plot(ks, [h["b"] for h in hs], color=ps.SERIES[ci], marker=ps.MARKERS[ci],
                ms=3.5)
    ax.axhline(1.2, color=ps.INK, lw=1, ls="--")
    ax.text(10, 1.27, "глобальный минимум x = 1.2", fontsize=8)
    ax.axhline(-0.8, color=ps.MUTED, lw=0.8, ls=":")
    ax.text(10, -0.72, "локальный минимум x = −0.8", fontsize=8, color=ps.MUTED)
    ax.set_xlabel("k")
    ax.set_ylabel("границы интервала")
    ax.set_title("История интервалов на [−2, 2]")
    ax.legend(fontsize=8, loc="lower right")
    ps.save(fig, os.path.join(FIG, "task5_history.png"))





try:
    import mpmath
    mpmath.mp.dps = 80
    HIGH_PREC = "mpmath, 80 знаков"

    def exact_f(name, x):
        t = mpmath.mpf(x) - mpmath.mpf("0.37")
        return t * t if name == "f3" else t ** 4
except ImportError:
    getcontext().prec = 80
    DC = Decimal("0.37")
    HIGH_PREC = "decimal, 80 знаков"

    def exact_f(name, x):
        t = Decimal(x) - DC
        return t * t if name == "f3" else t ** 4


def task6():
    md("# Задание 6")
    md(f"Проверка сравнений с повышенной точностью: {HIGH_PREC}.")
    rows = []
    for fname in ["f3", "f5"]:
        f = FUNCS[fname][0]
        ref = golden_section(f, A0, B0, eps=1e-6)
        for A in [1e-12, 1.0, 1e12]:
            for B in [0.0, 1e16]:
                ft = (lambda f, A, B: (lambda x: A * f(x) + B))(f, A, B)
                r = golden_section(ft, A0, B0, eps=1e-6)

                changed, ties, first = 0, 0, None
                for h in r["history"][1:]:
                    ec, ed = exact_f(fname, h["c"]), exact_f(fname, h["d"])
                    exact_keep_left = ec <= ed
                    float_keep_left = h["fc"] <= h["fd"]
                    if h["fc"] == h["fd"] and ec != ed:
                        ties += 1
                    if exact_keep_left != float_keep_left:
                        changed += 1
                        if first is None:
                            first = h["k"]
                same_path = (len(r["history"]) == len(ref["history"]) and all(
                    h1["a"] == h2["a"] and h1["b"] == h2["b"]
                    for h1, h2 in zip(r["history"], ref["history"])))
                x = r["x"]
                rows.append({"f": fname, "A": A, "B": B, "Nf": r["nf"], "итер.": r["iters"],
                             "x̂": x, "L": r["L"], "E_x": abs(x - C),
                             "E_f по исх. f": f(x),
                             "f̃(x̂)−f̃* (в double)": r["fx"] - (A * 0.0 + B),
                             "ложных равенств": ties, "изм. сравнений": changed,
                             "первый изм. шаг": first if first else "—",
                             "путь как при A=1,B=0": "да" if same_path else "нет"})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task6_scaling.csv"), index=False)
    md_df(df)


    f = FUNCS["f3"][0]
    r = golden_section(lambda x: 1.0 * f(x) + 1e16, A0, B0, eps=1e-6)
    for h in r["history"][1:]:
        ec, ed = exact_f("f3", h["c"]), exact_f("f3", h["d"])
        if (ec <= ed) != (h["fc"] <= h["fd"]):
            md(f"Пример (f3, A=1, B=1e16, шаг {h['k']}): c = {h['c']!r}, d = {h['d']!r}; "
               f"в double f̃(c) = {h['fc']!r}, f̃(d) = {h['fd']!r} → выбран [a, d]; "
               f"точно f(c) = {ec:.6e}, f(d) = {ed:.6e} → f(c) > f(d), нужен [c, b].")
            break
    md()





def task7():
    md("# Задание 7")
    rows = []
    seqs = {}
    for fname in ["f3", "f4", "f5"]:
        spec = FUNCS[fname]
        for eps in [1e-4, 1e-6]:
            rg = golden_section(spec[0], A0, B0, eps=eps)
            rb = brent(spec[0], A0, B0, eps=eps)
            for r in (rg, rb):
                ex, ef = errors(r, spec)
                rows.append({"функция": fname, "εx": eps, "метод": r["method"],
                             "Nf": r["nf"], "итер.": r["iters"], "L": r["L"], "x̂": r["x"],
                             "E_x": ex, "E_f": ef, "остановка": r["reason"],
                             "шаги parab/golden": (f"{r['steps']['parab']}/"
                                                   f"{r['steps']['golden']}"
                                                   if "steps" in r else "—"),
                             "E_x ≤ εx": "да" if ex <= eps else "НЕТ"})
            seqs[(fname, eps)] = "".join("P" if h["type"] == "parab" else "G"
                                         for h in rb["history"][1:])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "task7_brent.csv"), index=False)
    md_df(df)
    md("Последовательность типов шагов Брента (P — парабола, G — золотое сечение):")
    for k, s in seqs.items():
        md(f"- {k[0]}, εx = {k[1]:g}: `{s}`")
    md()


    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for ax, fname in zip(axes, ["f3", "f4", "f5"]):
        spec = FUNCS[fname]
        rb = brent(spec[0], A0, B0, eps=1e-6)
        rg = golden_section(spec[0], A0, B0, eps=1e-6)
        ax.semilogy([h["k"] + 3 for h in rb["history"]],
                    [h["b"] - h["a"] for h in rb["history"]],
                    color=ps.SERIES[6], marker="o", ms=3, label="Брент: L_k")
        ax.semilogy([h["k"] + 3 if h["k"] else 2 for h in rg["history"]],
                    [h["b"] - h["a"] for h in rg["history"]],
                    color=ps.SERIES[2], marker="^", ms=3, label="золотое сечение: L_k")
        pk = [h for h in rb["history"][1:] if h["type"] == "parab"]
        ax.plot([h["k"] + 3 for h in pk], [h["b"] - h["a"] for h in pk], marker="o",
                ms=8, mfc="none", color=ps.INK, ls="none", label="параболический шаг")
        ax.axhline(2e-6, color=ps.MUTED, lw=0.8, ls=":")
        ax.set_title(f"{fname} = {spec[4]}, εx = 1e-6")
        ax.set_xlabel("Nf (накопленное)")
    axes[0].set_ylabel("длина интервала")
    axes[0].legend(fontsize=8)
    ps.save(fig, os.path.join(FIG, "task7_brent.png"))


if __name__ == "__main__":
    task3()
    task4()
    task5()
    task6()
    task7()
    with open(os.path.join(RES, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(MD))
