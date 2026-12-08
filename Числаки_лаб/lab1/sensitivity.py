import math

from counting import count_iter


def perturbations(p):
    a, b, c = p
    out = [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
    ]
    for s, nb in (("b+1", b + 1), ("b-1", b - 1)):
        if nb >= 2:
            out.append((s, (a % nb, nb, c % nb)))
    return out


def rel_perturbation(p, q):
    return max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip(p, q))


def sensitivity(p, q, N=count_iter, Np=None, Nq=None):
    den = rel_perturbation(p, q)
    if den == 0:
        return None
    if Np is None:
        Np = N(*p)
    if Nq is None:
        Nq = N(*q)
    return (abs(Nq - Np) / max(Np, 1)) / den


def strict_sensitivity(p, q, N=count_iter, Np=None, Nq=None):
    den = rel_perturbation(p, q)
    if Np is None:
        Np = N(*p)
    if Nq is None:
        Nq = N(*q)
    num_abs = abs(Nq - Np)
    if Np == 0:
        return math.inf if num_abs > 0 else math.nan
    return (num_abs / Np) / den


def kappa_lab(p, N=count_iter, return_details=False):
    Np = N(*p)
    best, arg, details = 0.0, None, []
    for name, q in perturbations(p):
        Nq = N(*q)
        s = sensitivity(p, q, N, Np, Nq)
        details.append((name, q, Nq, s))
        if s is not None and s > best:
            best, arg = s, (name, q)
    if return_details:
        return best, arg, Np, details
    return best
