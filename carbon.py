import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0,1],[1,0]], dtype=complex)
Y = np.array([[0,-1j],[1j,0]], dtype=complex)
Z = np.array([[1,0],[0,-1]], dtype=complex)
def kron3(A,B,C): return np.kron(np.kron(A,B),C)
H = (kron3(X,X,I) + kron3(Y,Y,I) + kron3(Z,Z,I) +
     kron3(I,X,X) + kron3(I,Y,Y) + kron3(I,Z,Z) +
     0.5*(kron3(Z,I,I) + kron3(I,Z,I) + kron3(I,I,Z)))
evals = np.sort(np.linalg.eigvalsh(H))
w = np.exp(-1.0 * evals)
lam = np.sort(w / np.sum(w))[::-1]
p2, p3, p4 = np.sum(lam**2), np.sum(lam**3), np.sum(lam**4)
T2 = 1 - lam[0] - lam[1]

def bisect(f, a, b):
    fa, fb = f(a), f(b)
    for _ in range(80):
        m = 0.5*(a+b)
        fm = f(m)
        if fa*fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5*(a+b)

def residual_x0(x0):
    m0 = 2.0
    m1 = 1.0 - 6.0*x0
    m2 = p2 - 6.0*(x0**2)
    m3 = p3 - 6.0*(x0**3)
    m4 = p4 - 6.0*(x0**4)
    return np.linalg.det([[m0, m1, m2], [m1, m2, m3], [m2, m3, m4]])

x0 = bisect(residual_x0, 0.0040, 0.0043)
m0, m1, m2, m3 = 2.0, 1.0 - 6*x0, p2 - 6*x0**2, p3 - 6*x0**3
c0_4, c1_4 = np.linalg.solve([[m0, m1], [m1, m2]], [m2, m3])
x1, x2 = np.sort(np.roots([1.0, -c1_4, -c0_4]))[::-1]
w1, w2 = np.linalg.solve([[1,1],[x1,x2]], [m0, m1])
print(f'Primal measure: {w1:.4f}*delta_{x1:.5f} + {w2:.4f}*delta_{x2:.5f} + 6*delta_{x0:.6f}')
bound_lp = 6*x0
print(f'LP bound 1 - s2_max = {bound_lp:.6f}, % of T2 = {100*bound_lp/T2:.2f}%, gap = {T2 - bound_lp:.6e}')

poly_base = np.polymul([1, -x1], [1, -x1])
poly_base = np.polymul(poly_base, np.polymul([1, -x2], [1, -x2]))
dpoly_base = np.polyder(poly_base)
A = -1.0 / np.polyval(dpoly_base, x0)
t_val = x0 + A * np.polyval(poly_base, x0)
print(f'Dual Q(x): t = {t_val:.6f}, A = {A:.6f}')
Q_desc = -A * poly_base
Q_desc[-1] += t_val
c_asc = Q_desc[::-1]
print('c0..c4:', c_asc)
grid = np.linspace(0, 1, 100000)
Q_grid = np.polyval(Q_desc, grid)
print('Max violation of Q(x) <= min(x, t) on [0,1]:', np.max(Q_grid - np.minimum(grid, t_val)))
dual_val = c_asc[0]*8 + c_asc[1] + c_asc[2]*p2 + c_asc[3]*p3 + c_asc[4]*p4 - 2*t_val
print('Dual objective at delta=0:', dual_val)
sens = np.sum(np.abs(c_asc[2:]))
print(f'Dual sensitivity sum_{{r=2}}^4 |c_r| = {sens:.4f}')
for dr in [5e-4, 1e-3]:
    b_dr = dual_val - sens * dr
    print(f'delta_r={dr}: r >= {b_dr:.4f} ({100*b_dr/T2:.1f}% of T2)')

s0_inf = bisect(lambda s: np.linalg.det([[2.0, 1.0-s, p2],[1.0-s, p2, p3],[p2, p3, p4]]), 0.020, 0.028)
print(f'd -> infty bound s0 = {s0_inf:.6f} ({100*s0_inf/T2:.2f}% of T2)')

nu = 0.01
delta4 = 5e-4
N4_hoeff = (4.0 * np.log(6.0/nu)) / (2 * delta4**2)
print(f'N4_hoeff = {N4_hoeff:.3e}, 4*N4_hoeff = {4*N4_hoeff:.3e}')
v4 = (1 + p2**2)/2.0 - p4**2
N4_bern = (2*v4 / delta4**2 + 2*2.0/(3*delta4)) * np.log(6.0/nu)
print(f'v4 = {v4:.4f}, 4*N4_bern = {4*N4_bern:.3e}')