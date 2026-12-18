import numpy as np
from math import sqrt

E = np.array([
    -4.5, -3.5, -0.5, 0.5,
    0.5, 1.5, 2.5, 3.5
])

w = np.exp(-E)
lam = w / w.sum()

T = lam[2:].sum()
a = lam[1]

delta = min(0.75*a*a, 0.5*a)
delta_new = a/2

mu_old = 2*(
    1 - 1.5*delta**2
    / (4*(1-(delta/a)**2)**2*a**4)
)

mu_new = 2*(1-1.5*(delta/a)**2)

print("Spectrum:", lam)
print("T2:", T)
print("Old radius:", delta)
print("New radius:", delta_new)
print("Old PL constant:", mu_old)
print("New PL constant at old radius:", mu_new)

H = (
    (lam[:2, None]-lam[2:])
    / (
        (lam[:2, None]+T/2)
        * (lam[2:]+T/2)
    )
)

print("Transverse Hessian:")
print(H)

print("Maximum curvature:", H.max())
print("Upper stability endpoint:", 2/H.max())

print("BM threshold:", (T/2 + lam[2])/2)
print("BM determinant:", 1.32/(1+.32*(T/2+lam[2])))

print("Inner contraction:", 0.9**40)
print("Outer step bound:", 0.5/82.08)

for name, M, h, radius, ac in [
    ("L_set", 2., .08, delta, a),
    ("J_lock", 4., .12, .1, a+T/2)
]:
    b = ac-(1+h*M)*radius

    q = (
        sqrt((1-2*h)**2 + 1.5*(radius/ac)**2)
        + h*h*M*M*radius/(2*b)
    )

    print(name, "b =", b, "q =", q)

    assert b > 1e-14 and q < 1

assert T/2 < .05/2

print("All constant checks passed.")
