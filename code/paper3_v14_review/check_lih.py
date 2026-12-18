# Exact post-check for LiH m=8, N=4, beta=1.
#
# Usage:
# python check_lih.py lih_2rdm_certificate.npz
#
# Scope: H_red, E_nuc and eps_mo are interpreted
# as exact binary input data. No certification of the
# upstream molecular integrals is claimed.

import sys
from fractions import Fraction as F
from itertools import combinations, product

import numpy as np


m = 8
N = 4
c = N*(N-1)//2

P = list(combinations(range(m), 2))
n = len(P)

pidx = {p: j for j, p in enumerate(P)}


def require(flag, message):
    if not flag:
        raise ValueError(message)


def exact(x):
    return F.from_float(float(x))


def text(q, digits=12, upper=False):

    r = 10**digits

    if upper:
        v = -((-q*r)//1)
    else:
        v = (q*r)//1

    return (
        ("-" if v < 0 else "")
        + f"{abs(v)//r}.{abs(v)%r:0{digits}d}"
    )


def pd(A, name):

    # Fraction-free symmetric Bareiss elimination.

    l = len(A)

    require(
        A.shape == (l, l)
        and (A == A.T).all(),
        name + ": not symmetric"
    )

    B = A.tolist()
    prev = 1

    for k in range(l):

        pivot = B[k][k]

        require(
            isinstance(pivot, int) and pivot > 0,
            f"{name}: nonpositive pivot {k}"
        )

        for i in range(k+1, l):
            for j in range(i, l):

                p, r = divmod(
                    pivot*B[i][j]-B[k][i]*B[k][j],
                    prev
                )

                require(
                    r == 0,
                    "Nonintegral Bareiss update"
                )

                B[i][j] = p

        prev = pivot

    print("Exact positive definite:", name)


def pair(a, b):

    if a < b:
        return pidx[a, b], 1

    return pidx[b, a], -1


def residual(H, yd, yq, yg, nu):

    # Exact adjoints on real symmetric matrices.
    # Result scaled by N-1.

    R = (N-1)*(
        H-yd-yq-nu*np.eye(n, dtype=object)
    )

    g = np.zeros((m, m), dtype=object)

    for a, (p, q) in enumerate(P):

        for b, (r, s) in enumerate(P):

            v = yq[a, b]

            if p == r:
                g[s, q] -= v

            if p == s:
                g[r, q] += v

            if q == r:
                g[s, p] += v

            if q == s:
                g[r, p] -= v

    for p, q, r, s in product(range(m), repeat=4):

        v = yg[m*p+q, m*r+s]

        if q == s:
            g[p, r] += v

        if p != s and q != r:

            i, x = pair(p, s)
            j, y = pair(q, r)

            R[i, j] -= (N-1)*x*y*v

    for p, r in product(range(m), repeat=2):

        for q in range(m):

            if q != p and q != r:

                i, x = pair(p, q)
                j, y = pair(r, q)

                R[i, j] -= x*y*g[p, r]

    return R


def upper_energy(H, scale, E):

    dets = list(combinations(range(m), N))

    links = [
        [] for _ in combinations(range(m), N-2)
    ]

    for j, det in enumerate(dets):

        for a, b in combinations(range(N), 2):

            rem = tuple(
                det[t] for t in range(N)
                if t != a and t != b
            )

            links[pidx[rem]].append(
                (
                    j,
                    pidx[det[a], det[b]],
                    (-1)**(a+b-1)
                )
            )

    A = np.zeros(
        (len(dets), len(dets)),
        dtype=object
    )

    for row in links:

        for i, j, x in row:
            for u, v, y in row:
                A[i, u] += x*y*H[j, v]

    require(
        (A.T == A).all(),
        "CI Hamiltonian is not symmetric"
    )

    # The floating-point eigenvector only proposes
    # a trial vector. Its Rayleigh quotient is exact.

    v = np.linalg.eigh(
        A.astype(float)/float(scale)
    )[1][:, 0]

    w = np.array(
        [int(round(t*10**12)) for t in v],
        dtype=object
    )

    return E+F(
        int(w@A@w),
        scale*int(w@w)
    )


def exp_bounds(x, dec=25):

    a = abs(x)
    lower = F(1)
    term = F(1)
    order = 80

    require(a < order+2, "Argument out of range")

    for k in range(1, order+1):
        term = term*a/k
        lower += term

    upper = (
        lower
        + term*a/(order+1)/(1-a/(order+2))
    )

    if x < 0:
        lower, upper = 1/upper, 1/lower

    r = 10**dec

    return (
        F((r*lower)//1, r),
        F(-((-r*upper)//1), r)
    )


def z(weights, s, omit=()):

    a = [F(1)]+[F(0)]*s

    for i, w in enumerate(weights):

        if i not in omit:

            for j in range(s, 0, -1):
                a[j] += w*a[j-1]

    return a[s]


def lambda_upper(H, scale, E, orbital, dual):

    eps = [orbital[i//2] for i in range(m)]

    lo, hi = zip(
        *(exp_bounds(-e) for e in eps)
    )

    zl = z(lo, N)
    zu = z(hi, N)

    require(zl > 0, "Zero denominator")

    correction = E

    for j, (p, q) in enumerate(P):

        coeff = (
            F(H[j, j], scale)
            - (eps[p]+eps[q])/(N-1)
        )

        if coeff >= 0:
            w, Z = hi, zl
        else:
            w, Z = lo, zu

        correction += (
            coeff*w[p]*w[q]
            * z(w, N-2, (p, q))/Z
        )

    return exp_bounds(correction-dual)[1]/zl


def check(path):

    keys = [
        "H_red",
        "Y_D_cert",
        "Y_Q_cert",
        "Y_G_cert"
    ]

    with np.load(path, allow_pickle=False) as data:

        raw = [data[key] for key in keys]

        nu = exact(data["nu_cert"].item())
        E = exact(data["E_nuc"].item())

        eps = list(map(exact, data["eps_mo"]))

    require(len(eps) == 4, "Expected 4 spatial orbitals")

    for M, dim in zip(raw, [n, n, n, m*m]):

        require(
            M.dtype == np.dtype("float64")
            and M.shape == (dim, dim)
            and (M == M.T).all(),
            "Expected symmetric real float64 matrices"
        )

    den = max(
        nu.denominator,
        max(
            exact(v).denominator
            for M in raw for v in M.flat
        )
    )

    def scaled(M):

        return np.array(
            [
                [int(exact(t)*den) for t in row]
                for row in M
            ],
            dtype=object
        )

    H, yd, yq, yg = map(scaled, raw)

    pd(yd, "Y_D")
    pd(yq, "Y_Q")
    pd(yg, "Y_G")

    R = residual(
        H, yd, yq, yg,
        int(nu*den)
    )

    pd(R, "(N-1)*(R_dual-nu*I)")

    dual = E+nu*c-F(
        int(sum(yq.diagonal())), den
    )

    upper = upper_energy(H, den, E)

    gap = (upper-dual)*1000

    print("E_SDP >=", text(dual, 13), "Ha")
    print("E_FCI <=", text(upper, 13, True), "Ha")

    print(
        "0 <= E_FCI - E_SDP <=",
        text(gap, 10, True),
        "mHa"
    )

    require(
        0 <= gap < F("0.053"),
        "Gap threshold not established"
    )

    probability = lambda_upper(
        H, den, E, eps, dual
    )

    print(
        "lambda_1 <=",
        text(probability, 14, True)
    )

    for K in [1, 2, 4, 8]:

        lower = max(F(0), 1-K*probability)

        print(
            f"T_{K} >=",
            text(lower, 12),
            "four places:",
            text(lower, 4)
        )

        require(
            lower > F(1, 5),
            "No certificate at tolerance 0.2"
        )

    print(
        "PASS: scope is the stored binary H_red, "
        "E_nuc and eps_mo, not their construction."
    )


if __name__ == "__main__":

    filename = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "lih_2rdm_certificate.npz"
    )

    check(filename)
