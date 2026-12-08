import math

TAU = (math.sqrt(5.0) - 1.0) / 2.0


R_ACC = "точность"
R_BUDGET = "бюджет"
R_ROUND = "округление"
R_MAXIT = "макс. итераций"
R_LIMIT = "превышен лимит"
R_BRENT = "критерий Брента"


class Evaluator:

    def __init__(self, f):
        self.f = f
        self.cache = {}
        self.nf = 0

    def __call__(self, x):
        v = self.cache.get(x)
        if v is None:
            v = self.f(x)
            self.cache[x] = v
            self.nf += 1
        return v

    def known(self, x):
        return x in self.cache


def _result(method, F, a, b, iters, reason, history, eps=None, budget=None,
            xhat=None, extra=None):
    if xhat is None:
        xhat = 0.5 * (a + b)
    fx = F(xhat)
    L = b - a
    res = dict(method=method, x=xhat, fx=fx, a=a, b=b, L=L, iters=iters,
               nf=F.nf, reason=reason, history=history, eps=eps, budget=budget,

               accuracy_reached=(reason in (R_ACC, R_BRENT)))
    if extra:
        res.update(extra)
    return res





def grid_search(f, a, b, eps=None, budget=None, limit=10 ** 5):
    a0, b0 = a, b
    if budget is not None:
        n = budget - 2
        if n < 1:
            raise ValueError("слишком маленький бюджет")
    else:
        n = math.ceil((b - a) / eps)
    nodes = n + 1
    if nodes > limit:
        return dict(method="сетка", x=None, fx=None, a=a, b=b, L=2 * (b - a) / n,
                    iters=n - 1, nf=nodes, reason=R_LIMIT, history=[], eps=eps,
                    budget=budget, accuracy_reached=False, nf_theory=nodes)
    F = Evaluator(f)
    xs = [a0 + (b0 - a0) * i / n for i in range(n + 1)]
    xs[0], xs[-1] = a0, b0
    F(xs[0])
    F(xs[-1])
    vals = [F(x) for x in xs]
    j = min(range(n + 1), key=lambda i: (vals[i], i))
    lo, hi = xs[max(j - 1, 0)], xs[min(j + 1, n)]
    xhat = xs[j] if 0 < j < n else 0.5 * (lo + hi)
    hist = [dict(k=0, a=lo, b=hi, nodes=xs, vals=vals, j=j)]
    reason = R_ACC if budget is None else R_BUDGET
    return _result("сетка", F, lo, hi, n - 1, reason, hist, eps, budget, xhat=xhat,
                   extra=dict(h=(b0 - a0) / n, nodes=nodes))





def dichotomy(f, a, b, eps=None, budget=None, delta=None, maxiter=10 ** 4):
    if delta is None:
        delta = eps / 2 if eps is not None else 1e-9 * (b - a)
    if eps is not None and delta >= 2 * eps:
        raise ValueError("нужно δ < 2εx, иначе L_k → δ ≥ 2εx")
    F = Evaluator(f)
    F(a)
    F(b)
    hist = [dict(k=0, a=a, b=b, c=None, d=None, fc=None, fd=None)]
    k, reason = 0, None
    while True:
        L = b - a
        if eps is not None and L <= 2 * eps:
            reason = R_ACC
            break
        if k >= maxiter:
            reason = R_MAXIT
            break
        if budget is not None and (F.nf - 2) + 2 > budget - 3:
            reason = R_BUDGET
            break
        m = 0.5 * (a + b)
        c, d = m - 0.5 * delta, m + 0.5 * delta
        if not (a < c < d < b):
            reason = R_ROUND
            break
        fc, fd = F(c), F(d)
        if fc <= fd:
            b = d
        else:
            a = c
        k += 1
        hist.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd))
        if b - a >= L:
            reason = R_ROUND
            break
    return _result("дихотомия", F, a, b, k, reason, hist, eps, budget,
                   extra=dict(delta=delta))





def golden_section(f, a, b, eps=None, budget=None, maxiter=10 ** 4):
    F = Evaluator(f)
    F(a)
    F(b)
    c, d = b - TAU * (b - a), a + TAU * (b - a)
    hist = [dict(k=0, a=a, b=b, c=c, d=d, fc=None, fd=None)]
    k, reason = 0, None
    while True:
        L = b - a
        if eps is not None and L <= 2 * eps:
            reason = R_ACC
            break
        if k >= maxiter:
            reason = R_MAXIT
            break
        if not (a < c < d < b):
            reason = R_ROUND
            break
        need = (not F.known(c)) + (not F.known(d))
        if budget is not None and (F.nf - 2) + need > budget - 3:
            reason = R_BUDGET
            break
        fc, fd = F(c), F(d)
        c0, d0 = c, d
        if fc <= fd:
            b, d = d, c
            c = b - TAU * (b - a)
        else:
            a, c = c, d
            d = a + TAU * (b - a)
        k += 1
        hist.append(dict(k=k, a=a, b=b, c=c0, d=d0, fc=fc, fd=fd))
        if b - a >= L:
            reason = R_ROUND
            break
    return _result("золотое сечение", F, a, b, k, reason, hist, eps, budget)





def fib_numbers(m):
    F = [1, 1]
    while len(F) <= m:
        F.append(F[-1] + F[-2])
    return F


def fibonacci_index(L0, eps, delta):
    F = [1, 1]
    m = 1
    while L0 / F[m] + delta > 2 * eps:
        F.append(F[-1] + F[-2])
        m += 1
    return max(m, 3)


def fibonacci_search(f, a, b, eps=None, budget=None, m=None, delta=None):
    L0 = b - a
    if delta is None:
        delta = eps / 2 if eps is not None else 1e-9 * L0
    if m is None:
        if budget is not None:
            m = budget - 3
        else:
            m = fibonacci_index(L0, eps, delta)
    if m < 3:
        raise ValueError("m ≥ 3")
    Fn = fib_numbers(m)
    F = Evaluator(f)
    F(a)
    F(b)
    hist = [dict(k=0, a=a, b=b, c=None, d=None, fc=None, fd=None, ratio=None)]
    c = a + Fn[m - 2] / Fn[m] * (b - a)
    d = a + Fn[m - 1] / Fn[m] * (b - a)
    k, reason = 0, None
    for j in range(m, 2, -1):
        L = b - a
        if not (a < c < d < b):
            reason = R_ROUND
            break
        fc, fd = F(c), F(d)
        c0, d0 = c, d
        if fc <= fd:
            b, d = d, c
            c = a + Fn[j - 3] / Fn[j - 1] * (b - a) if j > 3 else None
        else:
            a, c = c, d
            d = a + Fn[j - 2] / Fn[j - 1] * (b - a) if j > 3 else None
        k += 1
        hist.append(dict(k=k, a=a, b=b, c=c0, d=d0, fc=fc, fd=fd,
                         ratio=Fn[j - 1] / Fn[j], level=j))
    else:

        x1 = c if c is not None else d
        x2 = x1 + delta
        L = b - a
        if a < x1 < x2 < b:
            f1, f2 = F(x1), F(x2)
            if f1 <= f2:
                b = x2
            else:
                a = x1
            k += 1
            hist.append(dict(k=k, a=a, b=b, c=x1, d=x2, fc=f1, fd=f2,
                             ratio=(b - a) / L, level=2))
            if eps is not None and b - a <= 2 * eps:
                reason = R_ACC
            elif budget is not None:
                reason = R_BUDGET
            else:
                reason = "индекс мал"
        else:
            reason = R_ROUND
    return _result("Фибоначчи", F, a, b, k, reason, hist, eps, budget,
                   extra=dict(m=m, delta=delta, F_m=Fn[m]))





CGOLD = 1.0 - TAU


def parabola_vertex(x1, f1, x2, f2, x3, f3):
    if x1 == x2 or x2 == x3 or x1 == x3:
        return None
    d1 = (f2 - f1) / (x2 - x1)
    d2 = ((f3 - f2) / (x3 - x2) - d1) / (x3 - x1)
    if d2 == 0 or not math.isfinite(d2):
        return None
    return 0.5 * (x1 + x2) - d1 / (2.0 * d2), d2


def brent(f, a, b, eps, maxiter=500, rel=1e-15):
    F = Evaluator(f)
    F(a)
    F(b)
    x = w = v = a + CGOLD * (b - a)
    fx = fw = fv = F(x)
    d = e = 0.0
    hist = [dict(k=0, a=a, b=b, x=x, u=None, type="init")]
    counts = {"parab": 0, "golden": 0}
    k, reason = 0, R_MAXIT
    while k < maxiter:
        m = 0.5 * (a + b)
        tol = 0.5 * eps + rel * abs(x)
        tol2 = 2.0 * tol
        if max(x - a, b - x) <= tol2:
            reason = R_BRENT
            break
        step_type = "golden"
        if abs(e) > tol:
            pv = parabola_vertex(v, fv, w, fw, x, fx)
            if pv is not None:
                u_p, curv = pv
                s = u_p - x
                if curv > 0 and abs(s) < 0.5 * abs(e) and a < u_p < b:
                    e, d = d, s
                    step_type = "parab"
                    if (u_p - a) < tol2 or (b - u_p) < tol2:
                        d = tol if m >= x else -tol
        if step_type == "golden":
            e = (a - x) if x >= m else (b - x)
            d = CGOLD * e
        u = x + d if abs(d) >= tol else x + (tol if d > 0 else -tol)
        fu = F(u)
        counts[step_type] += 1

        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        k += 1
        hist.append(dict(k=k, a=a, b=b, x=x, u=u, type=step_type))
    res = _result("Брент", F, a, b, k, reason, hist, eps, None, xhat=x,
                  extra=dict(steps=counts))
    return res


METHODS = {
    "сетка": grid_search,
    "дихотомия": dichotomy,
    "золотое сечение": golden_section,
    "Фибоначчи": fibonacci_search,
}
