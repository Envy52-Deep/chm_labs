import csv
import math
import os
import random
import sys
import time

from counting import (count_naive, count_fastpow, count_fastpow_builtin,
                      count_iter, residue_histogram, mults_full, mults_sparse,
                      sparse_Y, count_sp_naive, count_sp_fastpow, count_sp_iter,
                      power_binary, mults_power_binary)
from sensitivity import (perturbations, sensitivity, strict_sensitivity,
                         kappa_lab, rel_perturbation)
import plotstyle as ps
from plotstyle import plt

QUICK = "--quick" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

MD = []


def md(s=""):
    MD.append(s)
    print(s)


def md_table(header, rows):
    md("| " + " | ".join(map(str, header)) + " |")
    md("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        md("| " + " | ".join(map(str, r)) + " |")
    md()


def write_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if math.isinf(x):
            return "+∞"
        if math.isnan(x):
            return "не опр."
        if x == 0:
            return "0"
        if abs(x) >= 1e5 or abs(x) < 1e-3:
            return f"{x:.{nd}e}"
        return f"{x:.{nd}g}"
    return str(x)


def timeit(fn, *args, repeat=3, max_total=20.0):
    best = math.inf
    total = 0.0
    res = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = fn(*args)
        dt = time.perf_counter() - t0
        best = min(best, dt)
        total += dt
        if total > max_total:
            break
    return best, res


def slope_loglog(xs, ys):
    lx = [math.log10(x) for x in xs]
    ly = [math.log10(y) for y in ys]
    n = len(lx)
    mx, my = sum(lx) / n, sum(ly) / n
    sxy = sum((u - mx) * (v - my) for u, v in zip(lx, ly))
    sxx = sum((u - mx) ** 2 for u in lx)
    k = sxy / sxx
    return k, my - k * mx





def exp_check_table():
    md("## 6.1 Проверочная таблица")
    given = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1), (0, 7, 0, 1), (0, 7, 1, 1)]
    rows = []
    for a, b, c, nt in given:
        n1, n2, n3 = count_naive(a, b, c), count_fastpow(a, b, c), count_iter(a, b, c)
        sols = [y for y in range(b) if pow(a, y, b) == c]
        rows.append((a, b, c, nt, n1, n2, n3, "да" if n1 == n2 == n3 else "НЕТ",
                     "{" + ", ".join(map(str, sols)) + "}"))
    md_table(["a", "b", "c", "N в задании", "naive", "fastpow", "iter",
              "совпадают", "решения y"], rows)
    write_csv("check_table.csv",
              ["a", "b", "c", "N_task", "naive", "fastpow", "iter", "agree", "solutions"], rows)


    random.seed(2026)
    pts = [(a, b, c) for b in range(2, 41) for a in range(b) for c in range(b)]
    bad = 0
    for p in pts:
        if not (count_naive(*p) == count_fastpow(*p) == count_iter(*p)
                == count_fastpow_builtin(*p)):
            bad += 1
    md(f"Полная проверка всех точек b ≤ 40 ({len(pts)} точек): расхождений — {bad}.")
    md()





def exp_mults():
    md("## 5. Число модульных умножений (подсчёт)")
    rows = []
    for b in [100, 1000, 10_000, 100_000]:
        nv, fp, it = mults_full(b)
        rows.append((b, nv, fmt(nv / b ** 2), fp, fmt(fp / (b * math.log2(b))), it))
    md("Полный диапазон:")
    md_table(["b", "naive", "naive/b²", "fastpow", "fastpow/(b·log₂b)", "iter"], rows)
    write_csv("mults_full.csv", ["b", "naive", "naive_over_b2", "fastpow",
                                 "fast_over_blogb", "iter"], rows)
    rows = []
    for b in [10 ** 3, 10 ** 5, 10 ** 7, 10 ** 9, 10 ** 12, 10 ** 15]:
        nv, fp, it = mults_sparse(b)
        k = len(sparse_Y(b))
        rows.append((f"1e{round(math.log10(b))}", k, fmt(float(nv)), fmt(nv / (k * b)),
                     fp, fmt(fp / (k * math.log2(b))), fmt(float(it))))
    md("Разреженный набор Y(b), k = 500:")
    md_table(["b", "|Y|", "naive", "naive/(k·b)", "fastpow", "fastpow/(k·log₂b)",
              "iter (скан)"], rows)
    write_csv("mults_sparse.csv", ["b", "k", "naive", "naive_over_kb", "fastpow",
                                   "fast_over_klogb", "iter"], rows)





def exp_timing_full():
    md("## 6.2 Замеры времени (полный диапазон, a = 2, c = 1)")
    bs = [100, 300, 1000, 3000, 10_000]
    funcs = [("count_naive", count_naive), ("count_fastpow", count_fastpow),
             ("count_fastpow_builtin", count_fastpow_builtin), ("count_iter", count_iter)]
    T = {name: [] for name, _ in funcs}
    rows = []
    for b in bs:
        row = [b]
        for name, fn in funcs:
            rep = 1 if (name == "count_naive" and b >= 3000) else 5
            t, _ = timeit(fn, 2, b, 1, repeat=rep)
            T[name].append(t)
            row.append(f"{t:.3e}")
        rows.append(row)
    md_table(["b"] + [n for n, _ in funcs], rows)
    write_csv("timing_full.csv", ["b"] + [n for n, _ in funcs], rows)

    slopes = {}
    for name, _ in funcs:
        k, c0 = slope_loglog(bs, T[name])
        k_tail, _ = slope_loglog(bs[2:], T[name][2:])
        slopes[name] = (k, c0, k_tail)
    md_table(["реализация", "наклон (все точки)", "наклон (b ≥ 1000)"],
             [(n, f"{slopes[n][0]:.3f}", f"{slopes[n][2]:.3f}") for n, _ in funcs])

    ratio = T["count_naive"][-1] / T["count_iter"][-1]
    ratio_fp = T["count_fastpow"][-1] / T["count_fastpow_builtin"][-1]
    md(f"При b = 10⁴: count_naive медленнее count_iter в **{ratio:.0f} раз**; "
       f"собственный fastpow медленнее встроенного pow в {ratio_fp:.1f} раза.")

    t_b2 = T["count_naive"][-1] * (10 ** 5 / 10 ** 4) ** 2
    k, c0, _ = slopes["count_naive"]
    t_fit = 10 ** (c0 + k * 5)
    md(f"Экстраполяция count_naive на b = 10⁵: по закону t ∝ b² — {t_b2:.0f} с "
       f"(≈{t_b2 / 60:.1f} мин), по подобранной прямой — {t_fit:.0f} с. "
       f"Число умножений {10 ** 5 * (10 ** 5 - 1) // 2:.3e}.")
    md()

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = {"count_naive": "count_naive", "count_fastpow": "count_fastpow (своя)",
              "count_fastpow_builtin": "count_fastpow (pow из C)", "count_iter": "count_iter"}
    for i, (name, _) in enumerate(funcs):
        ax.loglog(bs, T[name], marker=ps.MARKERS[i], color=ps.SERIES[i],
                  label=f"{labels[name]}, наклон {slopes[name][0]:.2f}")
    ax.loglog([10 ** 5], [t_b2], marker="o", mfc="none", color=ps.SERIES[0], ls="none",
              label="naive, экстраполяция b=10⁵")
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.set_title("Время подсчёта N(2, b, 1), логарифмические оси")
    ax.legend(fontsize=8)
    ps.save(fig, os.path.join(FIG, "timing_full.png"))
    return T





def exp_perturb_tables():
    md("## 7.2.1 Возмущение c → c+1 (b ∈ {7, 11, 13, 17}, a ∈ {2, 3, 5})")
    rows_c, jumps = [], []
    for b in [7, 11, 13, 17]:
        for a in [2, 3, 5]:
            h = residue_histogram(a, b)
            for c in range(b):
                n0 = h.get(c, 0)
                n1 = h.get((c + 1) % b, 0)
                rows_c.append((a, b, c, n0, n1))
                if n0 != n1:
                    jumps.append((a, b, c, n0, n1))
    write_csv("perturb_c.csv", ["a", "b", "c", "N(a,b,c)", "N(a,b,c+1)"], rows_c)
    md(f"Всего строк: {len(rows_c)}; строк, где N(a,b,c) ≠ N(a,b,c+1): {len(jumps)}. "
       "Полная таблица — results/perturb_c.csv. Фрагмент (b = 7):")
    md_table(["a", "b", "c", "N(a,b,c)", "N(a,b,(c+1) mod b)"],
             [r for r in rows_c if r[1] == 7])

    sel = []
    for r in jumps:
        if r[3] == 0 and r[4] > 0 and len([s for s in sel if s[3] == 0]) < 2:
            sel.append(r)
        elif r[3] > 0 and r[4] == 0 and len([s for s in sel if s[4] == 0]) < 2:
            sel.append(r)
        elif r[3] > 1 and r[4] > 0 and r[3] != r[4] and len([s for s in sel if s[3] > 1 and s[4] > 0]) < 2:
            sel.append(r)
    md("Примеры скачков:")
    md_table(["a", "b", "c", "N(c)", "N(c+1)"], sel)

    md("## 7.2.2 Возмущения a → a±1 и b → b±1")
    rows_a, rows_b = [], []
    chg = {"a": 0, "b": 0, "c": 0}
    tot = 0
    for b in [7, 11, 13, 17]:
        for a in [2, 3, 5]:
            for c in range(b):
                p = (a, b, c)
                n = count_iter(*p)
                na1 = count_iter((a + 1) % b, b, c)
                na_1 = count_iter((a - 1) % b, b, c)
                nb1 = count_iter(a % (b + 1), b + 1, c % (b + 1))
                nb_1 = count_iter(a % (b - 1), b - 1, c % (b - 1))
                nc1 = count_iter(a, b, (c + 1) % b)
                nc_1 = count_iter(a, b, (c - 1) % b)
                rows_a.append((a, b, c, n, na1, na_1))
                rows_b.append((a, b, c, n, nb1, nb_1))
                tot += 1
                chg["a"] += (na1 != n) or (na_1 != n)
                chg["b"] += (nb1 != n) or (nb_1 != n)
                chg["c"] += (nc1 != n) or (nc_1 != n)
    write_csv("perturb_a.csv", ["a", "b", "c", "N", "N(a+1)", "N(a-1)"], rows_a)
    write_csv("perturb_b.csv", ["a", "b", "c", "N", "N(b+1)", "N(b-1)"], rows_b)
    md("Фрагмент (b = 7, a = 2 и a = 3):")
    md_table(["a", "b", "c", "N", "N(a+1,b,c)", "N(a−1,b,c)"],
             [r for r in rows_a if r[1] == 7 and r[0] in (2, 3)])
    md_table(["a", "b", "c", "N", "N(a,b+1,c)", "N(a,b−1,c)"],
             [r for r in rows_b if r[1] == 7 and r[0] in (2, 3)])
    md(f"Доля точек (из {tot}), где возмущение параметра на ±1 меняет N: "
       f"a — {chg['a'] / tot:.2f}, c — {chg['c'] / tot:.2f}, b — {chg['b'] / tot:.2f}.")

    md()





def exp_kappa10():
    md("## 7.2.3 κ_lab для 10 точек")
    pts = [(2, 7, 4), (2, 7, 1), (3, 11, 1), (2, 13, 1), (5, 12, 1),
           (6, 7, 1), (1, 10, 1), (0, 7, 0), (2, 7, 3), (4, 16, 0)]
    rows = []
    for p in pts:
        k, arg, n, det = kappa_lab(p, return_details=True)
        d = {name: nq for name, q, nq, s in det}
        rows.append((str(p), n, d.get("a-1"), d.get("a+1"), d.get("c-1"), d.get("c+1"),
                     d.get("b-1"), d.get("b+1"), fmt(k), arg[0] if arg else "—"))
    md_table(["p=(a,b,c)", "N(p)", "a−1", "a+1", "c−1", "c+1", "b−1", "b+1", "κ_lab",
              "худшее возм."], rows)
    write_csv("kappa10.csv", ["p", "N", "a-1", "a+1", "c-1", "c+1", "b-1", "b+1",
                              "kappa", "argmax"], rows)





def exp_zero_to_pos():
    md("## 7.2.4 Точки с N = 0, где возмущение даёт N > 0")
    found = []
    for b in range(5, 20):
        for a in range(2, b):
            for c in range(b):
                p = (a, b, c)
                if count_iter(*p) != 0:
                    continue
                for name, q in perturbations(p):
                    nq = count_iter(*q)
                    if nq > 0:
                        found.append((p, name, q, nq))
                        break
            if len(found) >= 40:
                break

    chosen, types = [], set()
    for item in found:
        t = item[1][0]
        if t not in types:
            chosen.append(item)
            types.add(t)
        if len(chosen) == 3:
            break
    for item in found:
        if len(chosen) >= 4:
            break
        if item not in chosen:
            chosen.append(item)
    rows = []
    for p, name, q, nq in chosen:
        s_reg = sensitivity(p, q)
        s_str = strict_sensitivity(p, q)
        rel = rel_perturbation(p, q)
        rows.append((str(p), name, str(q), 0, nq, fmt(rel), fmt(s_str), fmt(s_reg)))
    md_table(["p", "возм.", "p'", "N(p)", "N(p')", "‖Δp‖ отн.", "S строгая", "S регуляр."],
             rows)





def exp_study50():
    md("## 7.2.5 Мини-исследование, b ≤ 50")
    H = {}
    for b in range(2, 52):
        for a in range(b):
            H[(a, b)] = residue_histogram(a, b)

    def N(a, b, c):
        return H[(a, b)].get(c, 0)

    total = n0 = n2 = 0
    hist = {}
    best = (-1, None, None)
    stable_examples = []
    n_stable = 0
    dsum = {"a": 0, "b": 0, "c": 0}
    dcnt = {"a": 0, "b": 0, "c": 0}
    dmax = {"a": 0, "b": 0, "c": 0}
    wcount = {"a": 0, "b": 0, "c": 0}
    frac_any, frac_a, frac_b, frac_c = {}, {}, {}, {}
    kappa_rows = []
    for b in range(2, 51):
        cnt_any = cnt_a = cnt_b = cnt_c = 0
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                n = N(*p)
                total += 1
                n0 += n == 0
                n2 += n >= 2
                hist[n] = hist.get(n, 0) + 1
                kap, ch_any, ch = 0.0, False, {"a": False, "b": False, "c": False}
                kap_t = {"a": 0.0, "b": 0.0, "c": 0.0}
                for name, q in perturbations(p):
                    nq = N(*q)
                    t = name[0]
                    dsum[t] += abs(nq - n)
                    dcnt[t] += 1
                    dmax[t] = max(dmax[t], abs(nq - n))
                    if nq != n:
                        ch_any = True
                        ch[t] = True
                    s = sensitivity(p, q, Np=n, Nq=nq)
                    if s is not None and s > kap:
                        kap = s
                    if s is not None and s > kap_t[t]:
                        kap_t[t] = s
                if kap > 0:
                    worst = max(kap_t, key=kap_t.get)
                    wcount[worst] += 1
                if kap > best[0]:
                    best = (kap, p, n)
                cnt_any += ch_any
                cnt_a += ch["a"]
                cnt_b += ch["b"]
                cnt_c += ch["c"]
                if not ch_any and len(perturbations(p)) == 6:
                    n_stable += 1
                    if len(stable_examples) < 400:
                        stable_examples.append((p, n))
                kappa_rows.append((a, b, c, n, f"{kap:.6g}"))
        m = b * b
        frac_any[b], frac_a[b], frac_b[b], frac_c[b] = (cnt_any / m, cnt_a / m,
                                                         cnt_b / m, cnt_c / m)
    write_csv("study50_kappa.csv", ["a", "b", "c", "N", "kappa_lab"], kappa_rows)
    md(f"Всего точек: {total}.  N = 0: **{n0}** ({n0 / total:.1%}).  "
       f"N ≥ 2: **{n2}** ({n2 / total:.1%}).")
    kap, p, n = best
    _, arg, _, det = kappa_lab(p, return_details=True)
    md(f"Максимальная κ_lab = **{kap:.4g}** в точке p = {p} (N(p) = {n}), "
       f"худшее возмущение {arg[0]} → p' = {arg[1]}, N(p') = {count_iter(*arg[1])}.")

    nontriv = [e for e in stable_examples if e[1] > 0 and e[0][1] >= 5]
    ex = nontriv[0] if nontriv else stable_examples[0]
    p = ex[0]
    _, _, n, det = kappa_lab(p, return_details=True)
    md(f"Пример устойчивой точки (все шесть возмущений не меняют N): p = {p}, N = {n}; "
       f"N(p') = " + ", ".join(f"{nm}: {nq}" for nm, q, nq, s in det) + ".")
    md(f"Всего устойчивых точек (κ_lab = 0, все 6 возмущений допустимы): "
       f"{n_stable} ({n_stable / total:.1%}).")
    md()
    md_table(["возмущение", "средний |ΔN|", "max |ΔN|", "сколько раз даёт κ_lab"],
             [(t + "±1", f"{dsum[t] / dcnt[t]:.3f}", dmax[t], wcount[t]) for t in "acb"])
    md_table(["N", "число точек"], sorted(hist.items()))


    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ks = sorted(hist)
    ax.bar(ks, [hist[k] for k in ks], color=ps.SERIES[0], width=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("N(a, b, c)")
    ax.set_ylabel("число точек (лог. шкала)")
    ax.set_title("Распределение N по всем (a, b, c), b ≤ 50")
    ax.grid(axis="x", visible=False)
    ps.save(fig, os.path.join(FIG, "hist_N_b50.png"))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bs = sorted(frac_any)
    ax.plot(bs, [frac_any[b] for b in bs], marker="o", ms=3, color=ps.INK, lw=1.6,
            label="любое из 6 возмущений")
    ax.plot(bs, [frac_b[b] for b in bs], marker="s", ms=3, color=ps.SERIES[1], lw=1.4,
            label="b → b±1")
    ax.plot(bs, [frac_a[b] for b in bs], marker="^", ms=3, color=ps.SERIES[0], lw=1.4,
            label="a → a±1")
    ax.plot(bs, [frac_c[b] for b in bs], marker="D", ms=3, color=ps.SERIES[2], lw=1.4,
            label="c → c±1")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("b")
    ax.set_ylabel("доля точек с ΔN ≠ 0")
    ax.set_title("Доля точек, где возмущение на ±1 меняет N")
    ax.legend(fontsize=8, loc="lower right")
    ps.save(fig, os.path.join(FIG, "frac_changed_vs_b.png"))
    md("Средние доли по b: любое — "
       f"{sum(frac_any.values()) / len(frac_any):.3f}, b — {sum(frac_b.values()) / len(frac_b):.3f}, "
       f"a — {sum(frac_a.values()) / len(frac_a):.3f}, c — {sum(frac_c.values()) / len(frac_c):.3f}.")
    md()





def exp_sparse_check():
    md("## 8.3.1 Совпадение разреженных реализаций (k = 500)")
    bs = [2, 3, 10, 101, 499, 500, 501, 1000, 4096, 10_007, 65_536, 99_991, 100_000]
    rows, bad = [], 0
    for b in bs:
        for a, c in [(2 % b, 1), (3 % b, 1), (b - 1, 1), (7 % b, 0), (5 % b, (5 * 5) % b)]:
            if QUICK and b > 20_000:
                continue
            n1 = count_sp_naive(a, b, c)
            n2 = count_sp_fastpow(a, b, c)
            n3 = count_sp_iter(a, b, c)
            ok = n1 == n2 == n3
            bad += not ok
            rows.append((b, len(sparse_Y(b)), a, c, n1, n2, n3, "да" if ok else "НЕТ"))
    write_csv("sparse_check.csv", ["b", "|Y|", "a", "c", "sp_naive", "sp_fastpow",
                                   "sp_iter", "agree"], rows)
    md(f"Проверено {len(rows)} троек при b ≤ 10⁵, расхождений: {bad}. "
       "Полная таблица — results/sparse_check.csv. Фрагмент:")
    md_table(["b", "|Y(b)|", "a", "c", "sp_naive", "sp_fastpow", "sp_iter", "совп."],
             [r for r in rows if r[0] in (10, 501, 100_000)])





def exp_sparse_timing():
    md("## 8.3.2 Время разреженных реализаций (a = 3, c = 1, k = 500)")
    LIMIT = 60.0
    bs = [10 ** 3, 10 ** 5, 10 ** 7, 10 ** 9, 10 ** 12, 10 ** 15]

    cost = {
        "count_sp_naive": lambda b: sum(sparse_Y(b)),
        "count_sp_fastpow": lambda b: sum(mults_power_binary(y) for y in sparse_Y(b)),
        "count_sp_iter": lambda b: b,
    }
    funcs = {"count_sp_naive": count_sp_naive, "count_sp_fastpow": count_sp_fastpow,
             "count_sp_iter": count_sp_iter}
    per_op = {}
    table = {}
    for name, fn in funcs.items():
        for b in bs:
            ops = cost[name](b)
            if name in per_op:
                pred = per_op[name] * ops
            else:
                pred = 0.0
            if pred > LIMIT or (QUICK and pred > 3):
                table[(name, b)] = ("est", pred)
                continue
            t, val = timeit(fn, 3, b, 1, repeat=3 if pred < 1 else 1)
            per_op[name] = t / ops
            table[(name, b)] = ("meas", t)
    rows = []
    for b in bs:
        row = [f"1e{round(math.log10(b))}"]
        for name in funcs:
            kind, t = table[(name, b)]
            if kind == "meas":
                row.append(f"{t:.3g} с")
            else:
                row.append(f"не выполнять (оценка ≈ {human_time(t)})")
        rows.append(row)
    md_table(["b", "count_sp_naive", "count_sp_fastpow", "count_sp_iter"], rows)
    write_csv("timing_sparse.csv", ["b", "sp_naive", "sp_fastpow", "sp_iter"], rows)
    md("Оценки получены как (время на операцию по последнему замеру) × (число операций): "
       "для naive — Σ_{y∈Y} y ≈ k·b/2 умножений, для iter — b шагов, "
       "для fastpow — Σ (popcount(y)+log₂y) ≈ 1.5·k·log₂b умножений.")
    md()

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, name in enumerate(funcs):
        xm = [b for b in bs if table[(name, b)][0] == "meas"]
        ym = [table[(name, b)][1] for b in xm]
        xe = [b for b in bs if table[(name, b)][0] == "est"]
        ye = [table[(name, b)][1] for b in xe]
        ax.loglog(xm, ym, marker=ps.MARKERS[i], color=ps.SERIES[i], label=f"{name} (замер)")
        if xe:
            ax.loglog([xm[-1]] + xe, [ym[-1]] + ye, ls="--", marker=ps.MARKERS[i],
                      mfc="none", color=ps.SERIES[i], label=f"{name} (оценка)")
    ax.axhline(LIMIT, color=ps.MUTED, lw=1, ls=":")
    ax.text(1.2e3, LIMIT * 1.4, "60 с", color=ps.MUTED, fontsize=8)
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.set_title("Разреженная модель, k = 500")
    ax.legend(fontsize=8)
    ps.save(fig, os.path.join(FIG, "timing_sparse.png"))


def human_time(t):
    if t < 120:
        return f"{t:.0f} с"
    if t < 2 * 3600:
        return f"{t / 60:.0f} мин"
    if t < 2 * 86400:
        return f"{t / 3600:.0f} ч"
    if t < 2 * 365 * 86400:
        return f"{t / 86400:.0f} сут"
    return f"{t / (365 * 86400):.2g} лет"





def exp_sparse_kappa():
    md("## 8.3.3 κ_lab разреженной модели (через count_sp_fastpow)")
    rows = []
    for b in [10 ** 6, 10 ** 9, 10 ** 12]:
        Y = sparse_Y(b)
        cands = [(3, 1, "a=3, c=1"),
                 (2, power_binary(2, Y[7], b), "a=2, c=2^{y₇}"),
                 (b - 1, 1, "a=b−1, c=1")]
        for a, c, label in cands:
            p = (a, b, c)
            k, arg, n, det = kappa_lab(p, N=count_sp_fastpow, return_details=True)
            d = {nm: nq for nm, q, nq, s in det}
            rows.append((f"1e{round(math.log10(b))}", label, n, d["a-1"], d["a+1"],
                         d["c-1"], d["c+1"], d["b-1"], d["b+1"], fmt(k),
                         arg[0] if arg else "—"))
    md_table(["b", "точка", "N_sp", "a−1", "a+1", "c−1", "c+1", "b−1", "b+1", "κ_lab",
              "худшее"], rows)
    write_csv("sparse_kappa.csv", ["b", "point", "N", "a-1", "a+1", "c-1", "c+1",
                                   "b-1", "b+1", "kappa", "argmax"], rows)





def multiplicative_order(a, b, lam_factors):
    lam = 1
    for p, e in lam_factors.items():
        lam *= p ** e
    o = lam
    for p in lam_factors:
        while o % p == 0 and power_binary(a, o // p, b) == 1:
            o //= p
    return o


def exp_b1e12():
    md("## 8.3.4 b = 10¹², c = 1")
    b = 10 ** 12
    Y = sparse_Y(b)
    lam = {2: 10, 5: 11}
    rows = []
    for a in [0, 1, 2, 3, 5, 7, 11, 13, 10 ** 6 + 1, 123456789, b // 2 + 1, b - 1]:
        n = count_sp_fastpow(a, b, 1)
        g = math.gcd(a, b)
        order = multiplicative_order(a, b, lam) if g == 1 else None
        sols = [y for y in Y if power_binary(a, y, b) == 1]
        rows.append((a, g, order if order is not None else "—", n,
                     ", ".join(map(str, sols[:4])) + (" …" if len(sols) > 4 else "")))
    md_table(["a", "gcd(a,b)", "ord_b(a)", "N_sp(a,b,1)", "y∈Y с a^y≡1"], rows)

    random.seed(7)
    sample = [random.randrange(b) for _ in range(300)]
    ones = sum(1 for a in sample if count_sp_fastpow(a, b, 1) == 1)
    md(f"Случайная выборка из 300 значений a: N_sp = 1 у {ones} из 300.")
    md(f"y₁ = {Y[1]} = " + factor_str(Y[1]) + f";  y₂ = {Y[2]} = " + factor_str(Y[2]))
    md()


def factor_str(n):
    f, d = [], 2
    while d * d <= n:
        e = 0
        while n % d == 0:
            n //= d
            e += 1
        if e:
            f.append(f"{d}^{e}" if e > 1 else str(d))
        d += 1 if d == 2 else 2
    if n > 1:
        f.append(str(n))
    return "·".join(f)



if __name__ == "__main__":
    t0 = time.time()
    exp_check_table()
    exp_mults()
    exp_timing_full()
    exp_perturb_tables()
    exp_kappa10()
    exp_zero_to_pos()
    exp_study50()
    exp_sparse_check()
    exp_sparse_timing()
    exp_sparse_kappa()
    exp_b1e12()
    md(f"_Общее время прогона: {time.time() - t0:.0f} с._")
    with open(os.path.join(RES, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(MD))
