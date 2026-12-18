import numpy as np
from numpy.linalg import eigh, eigvalsh, norm, inv, det, solve


def herm(a):
    return (a+a.T.conj())/2


def spec(a, f):
    l, V = eigh(herm(a))
    return (V*f(l)) @ V.T.conj()


def exp_skew(k):
    return spec(1j*k, lambda x: np.exp(-1j*x))


def conjugate(u, h):
    return u @ h @ u.conj().T


def proj_effect(d):
    return spec(d, lambda x: np.clip(x, 0, 1))


def encode(x, z):
    return np.r_[x.real, x.imag, z.real, z.imag]


def decode(v):
    r, i, s, j = np.split(v, 4)
    return r+1j*i, s+1j*j


def K(x, j):
    A = np.zeros((d, d), complex)
    A[:k, j] = -x
    return (A-A.conj().T)/np.sqrt(2)


def retract(a):
    w, V = eigh(herm(a))
    U = V[:, -k:]
    t = np.maximum(w[-k:], 1e-14)
    return (U*(t/t.sum())) @ U.conj().T


def step(v, j, kind, order, g, b):

    x, z = decode(v)

    u = exp_skew(K(x, j))
    U = exp_skew(-K(z, j))

    s = conjugate(u, s0)
    D = conjugate(U, d0)

    Dp = proj_effect(D+b*(tau-s))
    dact = Dp if order == "alt" else D

    if kind == "unitary":
        sp = conjugate(
            exp_skew(g*(dact@s-s@dact)), s
        )

    elif kind == "riem":
        p = conjugate(u, np.eye(d)-d0)
        q = np.eye(d)-p

        grad = herm(
            dact - q@dact@q
            - np.trace(p@dact)/k*p
        )

        sp = retract(s+g*grad)

    elif kind == "factor":
        y = u@y0

        y += (
            2*g
            * (dact - np.trace(dact@s).real*np.eye(d))
            @ y
        )

        y /= norm(y)
        sp = y@y.conj().T

    else:
        raise ValueError(kind)

    return encode(
        solve(S, sp[:k, j]*np.sqrt(2)),
        Dp[:k, j]*np.sqrt(2)
    )


def linear(v, j, G, order, g, b):

    x, z = decode(v)

    M = inv(
        np.eye(k)+b*(R+tau[j, j]*np.eye(k))
    )

    zn = M@(z-b*S@x)

    xn = x+g*G@(
        x+(zn if order == "alt" else z)
    )

    return encode(xn, zn)


k = 2
d = 4

tau = np.diag([.53, .27, .13, .07])

R = np.array([
    [.13, .035+.009j],
    [.035-.009j, .07]
])

S = tau[:k, :k]+R

s0 = np.zeros((d, d), complex)
s0[:k, :k] = S

assert eigvalsh(R)[0] > 0
assert np.isclose(np.trace(s0), 1)
assert norm(S@R-R@S) > .001

y0 = np.zeros((d, k), complex)
y0[:k] = spec(S, np.sqrt)

d0 = np.diag([0, 0, 1, 1])
E = np.eye(4*k)

h = 1e-5

errors = []
det_errors = []

for kind, G in [
    ("unitary", S),
    ("riem", inv(S)),
    ("factor", 2*np.eye(k))
]:

    for order in ["alt", "sim"]:

        for j in range(k, d):

            for g, b in [
                (.017, .17),
                (.17, .17),
                (.33, .17)
            ]:

                J = np.column_stack([
                    (
                        step(h*v, j, kind, order, g, b)
                        - step(-h*v, j, kind, order, g, b)
                    )/(2*h)
                    for v in E
                ])

                Jth = np.column_stack([
                    linear(v, j, G, order, g, b)
                    for v in E
                ])

                A = R+tau[j, j]*np.eye(k)

                B = (
                    G if order == "alt"
                    else G@(np.eye(k)+b*S)
                )

                pred = abs(
                    det(np.eye(k)+g*B)
                    / det(np.eye(k)+b*A)
                )**2

                errors.append(norm(J-Jth))

                det_errors.append(
                    abs(det(J)-pred)/max(1, pred)
                )

                assert errors[-1] < 5e-8
                assert det_errors[-1] < 5e-8

                if g == b:
                    print(
                        kind, order, j+1,
                        "det =", det(J),
                        "predicted =", pred
                    )

                    assert pred > 1
                    assert det(J) > 1

print("Tests:", len(errors))
print("Max Jacobian error:", max(errors))
print("Max determinant error:", max(det_errors))
