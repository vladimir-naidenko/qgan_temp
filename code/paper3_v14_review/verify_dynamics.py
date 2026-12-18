import numpy as np
from numpy.linalg import norm, eigh, eigvalsh


E = np.array([
    -4.5, -3.5, -.5, .5,
    .5, 1.5, 2.5, 3.5
])

lam = np.exp(-E)
lam /= lam.sum()

tau = np.diag(lam)

d = 8
k = 2

I = np.eye(d)
P = np.diag([1., 1., 0., 0., 0., 0., 0., 0.])
Q = I-P

T = lam[2:].sum()

center = P@tau@P+T/2*P

delta = .75*lam[1]**2
r0 = T/4
c0 = r0**2


def herm(a):
    return (a+a.conj().T)/2


def state(y):
    a = y@y.conj().T
    return herm(a)/np.trace(a).real


def retract(a):
    w, U = eigh(herm(a))
    v = np.maximum(w[-2:], 1e-14)
    U = U[:, -2:]
    return herm((U*(v/v.sum()))@U.conj().T)


def tangent(s, z):
    _, U = eigh(herm(s))
    U = U[:, -2:]
    p = U@U.conj().T

    return herm(
        z-(I-p)@z@(I-p)
        - np.trace(p@z)/2*p
    )


def project(s):
    w, U = eigh(herm(s[:2, :2])-tau[:2, :2])

    x = np.clip((w[0]-w[1]+T)/2, 0, T)

    a = np.zeros((d, d), complex)

    a[:2, :2] = (
        tau[:2, :2]
        + (U*[x, T-x])@U.conj().T
    )

    return a


def trace_distance(s):
    return np.abs(eigvalsh(tau-s)).sum()/2


def effect(a):
    w, U = eigh(herm(a))
    return herm(
        (U*np.clip(w, 0, 1))@U.conj().T
    )


def direct(s):
    w, U = eigh(tau-s)
    V = U[:, w > 0]
    return tangent(s, -V@V.conj().T)


def objective(s):
    z = s-project(s)
    b = P@(s-center)@P
    return (
        norm(z)**2+norm(b)**2,
        norm(z)**2,
        tangent(s, 2*(z+b))
    )


def init_b():
    rng = np.random.default_rng(42)

    y = np.vstack([
        np.array([[.84, .03], [-.03, .50]]),
        .085*(
            rng.normal(size=(6, 2))
            + 1j*rng.normal(size=(6, 2))
        )
    ])

    return y/norm(y)


def update_y(y, D, alpha):
    s = state(y)

    y = y+2*alpha*(
        D-np.trace(D@s).real*I
    )@y

    return y/norm(y)


V = np.array([
    [0,0,0,1,0,-2,1,0],
    [0,1,-2,0,1,0,0,0],
    [0,0,0,1,0,0,-1,0],
    [0,1,0,0,-1,0,0,0],
    [0,0,0,0,0,0,0,1],
    [0,0,0,1,0,1,1,0],
    [0,1,1,0,1,0,0,0],
    [1,0,0,0,0,0,0,0]
], dtype=float).T

V /= norm(V, axis=0)


def init_a(seed):
    rng = np.random.default_rng(seed)

    y = (
        .55*V.T@(
            rng.normal(size=(d, k))
            + 1j*rng.normal(size=(d, k))
        )
        + np.vstack([
            1.35*rng.normal(size=(k, k)),
            np.zeros((6, 2))
        ])
    )

    return retract(state(y))


seeds = list(range(3000, 3100, 17))

print("T2 =", T)

ratios = []
losses = []

for seed in seeds:

    s = init_a(seed)
    history = []

    for t in range(80):

        z = s-project(s)
        loss = norm(z)**2
        g = tangent(s, 2*z)

        history.append(loss)

        if 1e-10 < loss < delta**2:
            ratios.append(norm(g)**2/(2*loss))

        s = retract(s-.08*g)

    losses.append(history)

losses = np.array(losses)

print("PL minimum:", min(ratios))
print("PL samples:", len(ratios))
print("Mean L at t=79:", losses[:, -1].mean())
print("Entry times:", np.argmax(losses < delta**2, axis=1))


for h in [.08, .04, .02, .01]:

    results = []
    gaps = []
    margins = []
    raw_margins = []

    for seed in seeds:

        s = init_a(seed)
        history = []

        for t in range(320):

            history.append(
                (trace_distance(s)-T)**2
            )

            raw = s-h*direct(s)

            if h == .08 and 50 <= t <= 79:

                gaps.append(
                    np.min(np.abs(eigvalsh(tau-s)))
                )

                margins.append(
                    eigvalsh((s-tau)[:2, :2])[0]
                )

                negative_mass = np.maximum(
                    -eigvalsh(raw), 0
                ).sum()

                raw_margins.append(
                    eigvalsh(
                        (
                            raw-(1+negative_mass)*tau
                        )[:2, :2]
                    )[0]
                )

            s = retract(raw)

        results.append(history)

    results = np.array(results)

    print(
        "h =", h,
        "mean excess^2 at 79 =", results[:, 79].mean(),
        "at 319 =", results[:, 319].mean()
    )

    if h == .08:
        print("Minimum spectral gap:", min(gaps))
        print("Minimum initial margin:", min(margins))
        print("Minimum raw margin:", min(raw_margins))


print("Alternating GDA")

y = init_b()
D = I/2
distances = []

for t in range(220):
    s = state(y)
    distances.append(trace_distance(s))
    D = effect(D+.32*(tau-s))
    y = update_y(y, D, .16)

print(
    "Alternating range:",
    min(distances[50:]),
    max(distances[50:])
)


print("Stage 1 without locking")

y = init_b()
D = I/2
locked = False

for t in range(1001):

    s = state(y)

    for _ in range(40):
        D = effect(.9*D+.05*I+2*(tau-s))

    leakage = np.trace(Q@s).real
    disc = norm(P@D@P)

    if (
        not locked
        and t >= 15
        and (
            leakage <= .6*T
            or (leakage <= 1.25*T and disc < .45)
        )
    ):
        locked = True
        lock = t
        s_lock = s.copy()

        print(
            "Trigger:", t,
            "leakage:", leakage,
            "disc:", disc,
            "distance:", norm(s-center)
        )

    if t in [91, 219, 300, 400, 500, 750, 1000]:
        print(
            "t =", t,
            "trace residual =", trace_distance(s)-T,
            "center distance =", norm(s-center)
        )

    y = update_y(y, D, .003)


if not locked:
    raise RuntimeError("No locking event")


print("Corrected Stage 2")

s = s_lock.copy()
rows = []

for t in range(lock, 220):

    j, l, g = objective(s)
    r = norm(s-center)

    rows.append([
        t, t-lock, trace_distance(s), l, j, r
    ])

    if t < 219:
        s = retract(s-.12*g)

rows = np.array(rows)

np.savetxt(
    "stage2_rows.csv",
    rows,
    delimiter=",",
    comments="",
    header=(
        "t,n_refinement,trace_distance,"
        "L_set,J_lock,dist_center"
    )
)

print(
    "First PL tube index:",
    int(rows[rows[:, 3] < delta**2, 0][0])
)

print(
    "First J sublevel index:",
    int(rows[rows[:, 4] < c0, 0][0])
)

print(
    "Final center distance:",
    rows[-1, 5]
)


print("Immediate Stage 2")

s = state(init_b())

for t in range(101):

    j, l, g = objective(s)

    if t in [0, 5, 10, 15, 20, 50, 91]:
        print(
            "t =", t,
            "J =", j,
            "center distance =", norm(s-center)
        )

    s = retract(s-.12*g)
