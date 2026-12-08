

def _check(a, b, c):
    if not (isinstance(a, int) and isinstance(b, int) and isinstance(c, int)):
        raise TypeError("a, b, c должны быть целыми")
    if b < 2:
        raise ValueError("b >= 2")
    if not (0 <= a < b and 0 <= c < b):
        raise ValueError("a, c должны лежать в {0, ..., b-1}")






def power_naive(a, y, b):
    r = 1 % b
    for _ in range(y):
        r = r * a % b
    return r


def power_binary(a, y, b):
    result = 1 % b
    base = a % b
    while y > 0:
        if y & 1:
            result = result * base % b
        y >>= 1
        if y:
            base = base * base % b
    return result






def count_naive(a: int, b: int, c: int) -> int:
    _check(a, b, c)
    cnt = 0
    for y in range(b):
        if power_naive(a, y, b) == c:
            cnt += 1
    return cnt


def count_fastpow(a: int, b: int, c: int) -> int:
    _check(a, b, c)
    cnt = 0
    for y in range(b):
        if power_binary(a, y, b) == c:
            cnt += 1
    return cnt


def count_fastpow_builtin(a: int, b: int, c: int) -> int:
    _check(a, b, c)
    cnt = 0
    for y in range(b):
        if pow(a, y, b) == c:
            cnt += 1
    return cnt


def count_iter(a: int, b: int, c: int) -> int:
    _check(a, b, c)
    cnt = 0
    r = 1 % b
    for _ in range(b):
        if r == c:
            cnt += 1
        r = r * a % b
    return cnt


def residue_histogram(a, b):
    h = {}
    r = 1 % b
    for _ in range(b):
        h[r] = h.get(r, 0) + 1
        r = r * a % b
    return h






def mults_power_binary(y):
    if y == 0:
        return 0
    bits = y.bit_length()
    ones = bin(y).count("1")
    return ones + (bits - 1)


def mults_full(b):
    naive = b * (b - 1) // 2
    fast = sum(mults_power_binary(y) for y in range(b))
    it = b
    return naive, fast, it


def mults_sparse(b, k=500):
    Y = sparse_Y(b, k)
    naive = sum(Y)
    fast = sum(mults_power_binary(y) for y in Y)
    it = b
    return naive, fast, it






K_DEFAULT = 500


def sparse_Y(b, k=K_DEFAULT):
    return sorted({(i * (b - 1)) // (k - 1) for i in range(k)})


def count_sp_naive(a: int, b: int, c: int, k: int = K_DEFAULT) -> int:
    _check(a, b, c)
    return sum(1 for y in sparse_Y(b, k) if power_naive(a, y, b) == c)


def count_sp_fastpow(a: int, b: int, c: int, k: int = K_DEFAULT) -> int:
    _check(a, b, c)
    return sum(1 for y in sparse_Y(b, k) if power_binary(a, y, b) == c)


def count_sp_iter(a: int, b: int, c: int, k: int = K_DEFAULT) -> int:
    _check(a, b, c)
    Y = sparse_Y(b, k)
    j, nxt, m = 0, Y[0], len(Y)
    cnt = 0
    r = 1 % b
    for y in range(b):
        if y == nxt:
            if r == c:
                cnt += 1
            j += 1
            if j == m:
                break
            nxt = Y[j]
        r = r * a % b
    return cnt
