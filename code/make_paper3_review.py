# -*- coding: utf-8 -*-
"""
make_paper3_review.py

Offline reconstruction of the mathematical review of paper3_v14.tex.

No external packages are required to build the ZIP archive.
The included numerical verification programs require NumPy.

Usage:
    python make_paper3_review.py
"""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import ast
import textwrap


ROOT = Path("paper3_v14_review")
ROOT.mkdir(exist_ok=True)

files = {}


def add(name, content):
    files[name] = textwrap.dedent(content).strip() + "\n"


# ==============================================================
# 1. README
# ==============================================================

add("README.md", r"""
# Review of paper3_v14.tex

Восстановленная автономная версия материалов рецензии.

## Основные документы

- `editing_notes.md` — математические и редакторские замечания.
- `optional_results.tex` — дополнительные доказательства:
  - точная характеристика глобальных минимумов Moreau smoothing;
  - усиленное PL-неравенство;
  - расширенная область притяжения Stage 2;
  - достаточное условие дискретной сходимости;
  - гессиан trace distance;
  - тест отсутствия пересечений негладкой границы.
- `general_gda.tex` — обобщение анализа projected GDA
  на некоммутирующие оптимизаторы.
- `abstract_revised.tex` — предлагаемый вариант аннотации.
- `stage2_time_fix.py` — исправление индексации Stage 2.
- `verify_constants.py` — численная проверка констант.
- `verify_general_gda.py` — проверка обобщённого якобиана.
- `verify_dynamics.py` — дополнительные контрольные эксперименты.
- `check_lih.py` — проверка двойственного сертификата LiH.
- `reference_results.md` — сводка численных результатов.

## Использование LaTeX

Файлы optional_results.tex и general_gda.tex используют
макросы из преамбулы paper3_v14.tex.

Для временного включения перед библиографией:

    \appendix
    \input{optional_results.tex}
    \input{general_gda.tex}

Перед публикацией необходимо самостоятельно проверить результаты,
ширину формул, нумерацию и интеграцию с основным текстом.

Это предлагаемые математические дополнения, а не утверждение
о подтверждённом научном приоритете.

## Проверочные программы

    python verify_constants.py
    python verify_general_gda.py
    python verify_dynamics.py

Для проверки архива, создаваемого оригинальным скриптом автора:

    python check_lih.py lih_2rdm_certificate.npz

Проверка LiH относится к сохранённому численному гамильтониану,
а не к интервальной сертификации всех предшествующих вычислений
электронных интегралов и преобразований базиса.

## Область данного комплекта

Это восстановленная версия основных текстовых материалов.
Она не включает исходный авторский NPZ-файл, бинарные результаты
независимого расчёта LiH и ранее сгенерированные PDF/PNG.
""")


# ==============================================================
# 2. MATHEMATICAL ADDITIONS
# ==============================================================

add("optional_results.tex", r"""
% Optional mathematical additions to paper3_v14.tex.
% Uses the original manuscript's preamble.
% Not a standalone document.

\section{Additional Results on Smoothed and Retracted Dynamics}
\label{app:additional_dynamics}

Throughout this section, let $1\le k<d$,
$\lambda_k(\tau)>\lambda_{k+1}(\tau)$, and
$T:=T_k(\tau)>0$. Put $P=P_k$,
$a=\lambda_k(\tau)$, and
$C_*=P\tau P+(T/k)P$.
All state-space gradients use the embedded Frobenius metric.

\subsection{Smoothing Preserves Trace-Distance Optimality}

\begin{proposition}[Global minimizers of the smoothed envelope]
\label{prop:exact_smoothed_audit}
For $\eta=\eta_D>0$, define
$$
h_\eta(x)=
\begin{cases}
x^2/(2\eta), & |x|\le\eta/2,\\
|x|/2-\eta/8, & |x|\ge\eta/2.
\end{cases}
$$
Over states of rank at most $k$, the minimum of
$\Delta_\eta$ equals
$$
m_\eta=
\sum_{j>k}h_\eta(\lambda_j(\tau))
+k h_\eta(T/k).
$$
Furthermore, every such state satisfies
$$
\begin{aligned}
\Delta_\eta(\sigma,\tau)-m_\eta
&\ge b_\eta\bigl(\Delta(\sigma,\tau)-T\bigr),\\
b_\eta&=\min\{T/(k\eta),1/2\}>0.
\end{aligned}
$$

Consequently, every global minimizer of the smoothed
envelope is trace-distance optimal.

If $T/k\le\eta/2$, the unique smoothed minimizer is $C_*$.

If $T/k>\eta/2$, the set of smoothed minimizers consists
precisely of the states
$$
P\tau P+R\in\OptSet,\qquad R\succeq(\eta/2)P.
$$
The same statements hold under the exact-rank constraint.
\end{proposition}

\begin{proof}
Let $X=\tau-\sigma$ have eigenvalues
$x_1\ge\cdots\ge x_d$.
Writing $D=I/2+Y$, the scalar part of the linear payoff
vanishes because $\Tr X=0$.

Pinching $Y$ in an eigenbasis of $X$ preserves feasibility
and cannot increase its Frobenius norm.
Scalar maximization over $|y|\le1/2$ therefore gives
$$
\Delta_\eta(\sigma,\tau)=\sum_{i=1}^d h_\eta(x_i).
$$

For $i\le d-k$, the leading $(i+k)$-dimensional spectral
subspace of $\tau$ intersects $\ker\sigma$ in a subspace
of dimension at least $i$.
The min--max principle consequently implies
$$
x_i\ge\lambda_{i+k}(\tau)\ge0.
$$

Set
$$
S=\sum_{i\le d-k}x_i\ge T,\qquad
B=\sum_{i>d-k}\max(x_i,0).
$$
As $\Tr X=0$, we have
$$
\Delta(\sigma,\tau)=S+B
$$
and
$$
\sum_{i>d-k}|x_i|=S+2B.
$$

Convexity, evenness and monotonicity of $h_\eta$ on
the nonnegative half-line yield
$$
\begin{aligned}
\Delta_\eta
&\ge\sum_{j>k}h_\eta(\lambda_j)
+k h_\eta((S+2B)/k)\\
&\ge m_\eta+h_\eta'(T/k)(S+2B-T)\\
&\ge m_\eta+b_\eta(\Delta-T).
\end{aligned}
$$

The state $C_*$ attains $m_\eta$.
The displayed inequality then implies that every global
smoothed minimizer satisfies $\Delta=T$.
Thus $\sigma=P\tau P+R\in\OptSet$.

For such a state, equality reduces to Jensen equality
for the $k$ nonnegative eigenvalues of $R$ on $\ran P$,
whose mean equals $T/k$.

When $T/k<\eta/2$, strict convexity at the mean forces
all eigenvalues to equal their mean.
When $T/k>\eta/2$, they must all belong to the affine
part $[\eta/2,\infty)$.
At $T/k=\eta/2$, the latter condition again forces
all eigenvalues to be equal.

This proves the stated characterization.
\end{proof}

\begin{remark}[Value optimality versus stationarity]
The uniform smoothing bias $\eta d/8$ controls
objective values, not displacement of global minimizers.

The preceding proposition does not imply that every
stationary point is globally optimal or that a restricted
ansatz contains a smoothed optimizer.

For instance, choose a rank-$k$ projector $P'\ne P$
onto a different selection of eigenvectors of $\tau$,
and put $T'=1-\Tr(P'\tau)>T$.
The state
$$
\sigma'=P'\tau P'+(T'/k)P'
$$
has trace distance $T'$ but is stationary for the
smoothed objective on $\mathcal M_k$:
the optimal smoothed effect is block diagonal and
scalar on $\ran P'$, hence its tangent projection vanishes.

Stage~2 therefore provides a separate locally certified
refinement mechanism rather than a necessary correction
of an unavoidable smoothing error.
\end{remark}


\subsection{A Common Estimate for the Normal Component}

\begin{lemma}[Normal component of a secant]
\label{lem:normal_audit}
Let $\sigma\in\mathcal M_k$,
$\rho=\Pi_{\OptSet}(\sigma)$,
$L=\normF{\sigma-\rho}^2$,
$C\in\OptSet$, and
$e=\sigma-C$.
Put
$$
r=\normF e,\qquad Q=I-P_\sigma,\qquad
A_k=\sqrt{1+1/k}.
$$
Writing $e^\perp=e-\mathcal P_{T_\sigma}e$, one has
$$
\normF{e^\perp}\le A_k\sqrt L\,r/a.
$$
If $C\succeq a_C P$ with $a_C>0$, one also has
$$
\normF{e^\perp}\le A_k r^2/a_C.
$$
\end{lemma}

\begin{proof}
Put $N=QCQ\succeq0$.
As $\Tr e=0$ and $Q\sigma=0$,
$$
e^\perp=\frac{\Tr N}{k}P_\sigma-N.
$$
Orthogonality and positivity imply
$$
\normF{e^\perp}\le A_k\Tr N.
$$

Since $\rho^2\succeq a^2P$,
$$
a\normF{QP}\le\normF{Q\rho}\le\sqrt L.
$$
Similarly, $\normF{QC}\le r$, and
$a_C\normF{QP}\le r$ under the additional assumption.

Consequently
$$
\begin{aligned}
\Tr N
&=\operatorname{Re}\Tr((QP)^\dagger QC)\\
&\le\normF{QP}\normF{QC}.
\end{aligned}
$$
Substitution proves both estimates.
\end{proof}


\begin{corollary}[An enlarged PL tube]
\label{cor:enlarged_pl_tube}
For the set-distance objective
$L=\mathcal L_{\mathrm{set}}(\sigma)$,
$$
\normF{\grad\mathcal L_{\mathrm{set}}}^2
\ge4L\left(1-\frac{(1+1/k)L}{a^2}\right).
$$
In particular, for any $0<\delta\le a/2$, the sublevel
$L<\delta^2$ admits the uniform PL constant
$$
\mu_{\mathrm{PL}}(\delta)
=2\left(1-\frac{(1+1/k)\delta^2}{a^2}\right)
\ge1.
$$
\end{corollary}

\begin{proof}
Apply Lemma~\ref{lem:normal_audit} with $C=\rho$.
Then $r^2=L$ and
$$
\normF{e^\perp}^2\le(1+1/k)L^2/a^2.
$$
Using the orthogonal decomposition of $e$ and
$\grad\mathcal L_{\mathrm{set}}=2\mathcal P_{T_\sigma}e$
gives the result.

Rank preservation, positive invariance and exponential
decay follow by the same continuation argument as in
Theorem~\ref{thm:pl_inequality}.
\end{proof}


\subsection{A Larger Continuous-Flow Basin for Locking}

\begin{proposition}[A larger attraction ball]
\label{prop:flow_ball_audit}
Let
$$
F=\mathcal J_{\mathrm{lock}},\qquad
v=\mu_{\mathrm{ent}}>0,
$$
and put
$$
\alpha=\min(1,v),\qquad
B_k=\sqrt{(1+v)(1+1/k)}.
$$
For every $0<R<a/B_k$, the ball
$$
\normF{\sigma-C_*}<R
$$
on $\mathcal M_k$ is positively invariant under
$\dot\sigma=-\grad F$.

On this ball,
$$
\normF{\grad F}^2\ge2\mu_R F,
$$
where
$$
\mu_R=2\alpha(1-B_kR/a)^2.
$$
\end{proposition}

\begin{proof}
Let $e=\sigma-C_*$,
$r=\normF e$,
$\rho=\Pi_{\OptSet}(\sigma)$,
$Z=\sigma-\rho$, and
$L=\normF Z^2$.

The ambient gradient of $F$ is
$$
G=2(Z+vPeP).
$$

The orthogonal splitting into the leading block and
its complement gives $F\ge\alpha r^2$.

The characterization of the Euclidean projection gives
$$
\langle Z,\rho-C_*\rangle_{\mathrm F}\ge0.
$$
Therefore
$$
\langle G,e\rangle_{\mathrm F}\ge2F.
$$

Furthermore,
$$
\normF G\le2\sqrt{1+v}\sqrt F.
$$

From Lemma~\ref{lem:normal_audit} and $L\le F$,
$$
\begin{aligned}
\langle\grad F,e\rangle_{\mathrm F}
&=\langle G,e-e^\perp\rangle_{\mathrm F}\\
&\ge2F(1-B_k r/a).
\end{aligned}
$$

By Cauchy--Schwarz and $r^2\le F/\alpha$,
the claimed PL inequality follows when $r>0$.
At $r=0$ it is immediate.

Along the continuous gradient flow,
$$
\frac{d}{dt}r^2
\le-4\alpha(1-B_kR/a)r^2.
$$

This proves positive invariance, while
$$
s_k(\sigma)\ge a+T/k-R>0
$$
prevents rank collapse.
Compactness and local Lipschitz continuity of the vector
field guarantee global forward existence.
\end{proof}


\subsection{Explicit Discrete Contraction for Spectral Retraction}

\begin{proposition}[A sufficient discrete step test]
\label{prop:retraction_audit}
For $h\in(0,1/3]$, let
$$
A=\sigma-h\grad F(\sigma).
$$
Consider the retraction retaining the $k$ largest
eigenvalues of $A$, flooring them at
$\epsilon_{\mathrm{eig}}\ge0$, and normalizing their
sum to one.

Use one of the following choices:
\begin{enumerate}
\item $F=\mathcal L_{\mathrm{set}}$,
$C=\Pi_{\OptSet}(\sigma)$, $a_C=a$, $M=2$;
\item $F=\mathcal J_{\mathrm{lock}}$ with
$\mu_{\mathrm{ent}}=1$,
$C=C_*$, $a_C=a+T/k$, $M=4$.
\end{enumerate}

Suppose $r=\normF{\sigma-C}\le R$, and define
$$
b=a_C-(1+hM)R,
$$
$$
q=
\sqrt{(1-2h)^2+(1+1/k)R^2/a_C^2}
+\frac{h^2M^2R}{2b}.
$$

If $b>\epsilon_{\mathrm{eig}}$ and $q<1$,
then the update preserves rank and the new distance
satisfies $r_+\le qr$.

In the first case the distance is recomputed using
the new nearest point, so that
$$
\mathcal L_{\mathrm{set}}(\sigma_+)
\le q^2\mathcal L_{\mathrm{set}}(\sigma).
$$

In the second case this is contraction of the
distance to $C_*$, not necessarily one-step monotonicity
of $\mathcal J_{\mathrm{lock}}$.
\end{proposition}

\begin{proof}
Write $e=\sigma-C$ and
$\rho=\Pi_{\OptSet}(\sigma)$.

In the first case put $W=0$.
In the second case put $W=P(\sigma-\rho)P$.

In both cases,
$$
\nabla F=2(e+W),\qquad
\normF W\le r,
$$
and
$$
\langle e,W\rangle_{\mathrm F}\ge\normF W^2.
$$

For the second case the final inequality follows from
the projection inequality
$$
\langle\sigma-\rho,\rho-C_*\rangle_{\mathrm F}\ge0
$$
and the support of $\rho-C_*$.

Therefore $\normF{\grad F}\le Mr$ and
$$
\begin{aligned}
\normF{(1-2h)e-2hW}^2
&\le(1-2h)^2r^2\\
&\quad-4h(1-3h)\normF W^2\\
&\le(1-2h)^2r^2.
\end{aligned}
$$

The tangent part of $A-C$ is the tangent projection
of this vector, while the normal part is $e^\perp$.

By Lemma~\ref{lem:normal_audit},
$$
\normF{A-C}
\le r\sqrt{(1-2h)^2+(1+1/k)R^2/a_C^2}.
$$

In the splitting induced by $P_\sigma$, write
$$
A=
\begin{pmatrix}
D&B\\
B^\dagger&0
\end{pmatrix}.
$$

Weyl's inequality and the step bound imply
$$
D\succeq bI,\qquad
2\normF B^2\le h^2M^2r^2.
$$

The Schur complement is
$-B^\dagger D^{-1}B\preceq0$.
Hence $A$ has exactly $k$ positive eigenvalues,
all at least $b$ by interlacing.

The eigenvalue floor is therefore inactive.

Since
$$
A+\diag(0,B^\dagger D^{-1}B)\succeq0,
$$
the negative part of $A$ obeys
$$
\begin{aligned}
t:=\Tr A_-
&\le\Tr(B^\dagger D^{-1}B)\\
&\le h^2M^2r^2/(2b).
\end{aligned}
$$

As $\Tr A=1$, the retracted state is
$\sigma_+=A_+/(1+t)$.

Projection onto the PSD cone is nonexpansive and
$C\succeq0$, whence
$$
\begin{aligned}
r_+
&\le\normF{\sigma_+-C}\\
&\le\normF{A_+-C}+t\normF{\sigma_+}\\
&\le\normF{A-C}+t\\
&\le qr.
\end{aligned}
$$
\end{proof}

For the three-qubit experiment, with
$\epsilon_{\mathrm{eig}}=10^{-14}$,
the first test at $h=0.08$ and the original
$R=\delta_0\simeq0.051536$ gives
$b\simeq0.20235$ and $q\simeq0.87709$.

The second test at $h=0.12$ and $R=0.10$
gives $b\simeq0.12679$ and $q\simeq0.97191$.

The observed switching distance $0.097182$
satisfies the second test.
These are exact-arithmetic sufficient conditions
evaluated at the model parameters, not floating-point
error bounds or guarantees that Stage~1 will pass
the test.


\subsection{Curvature of the Trace-Distance Loss}

\begin{proposition}[Transverse trace-distance curvature]
\label{prop:curvature_audit}
Let $\tau\succ0$ and let $\sigma_*$ be an
eigenbasis-aligned interior optimizer as in
Proposition~\ref{prop:gda_instability},
with $s_i=\lambda_i+r_i$ and $r_i>0$.

At $\sigma_*$ the trace loss is smooth.
The Riemannian Hessian in either normalized real
transverse mode of the pair $i\le k<j$
for the embedded Frobenius metric has eigenvalue
$$
H^\Delta_{ij}
=\frac{\lambda_i-\lambda_j}{s_i(r_i+\lambda_j)}.
$$

The differential of retracted gradient descent
with step $h$ on the corresponding mode is
$1-hH^\Delta_{ij}$.

In particular, oscillatory instability is possible
entirely within the smooth region.
\end{proposition}

\begin{proof}
In the notation of Proposition~\ref{prop:gda_instability},
$\sigma'(0)=s_iE_0$.

The optimal unsmoothed effect near the optimizer is
the positive spectral projector of $\tau-\sigma$.

Differentiating this projector on the two separated
spectral blocks gives the first-order change
$$
-\frac{\vartheta s_i}{r_i+\lambda_j}E_0.
$$

The derivative of the tangent projection of the
fixed effect $I-P$ along the rotation is $E_0$,
as follows from
$$
P_{\sigma(\vartheta)}
=P+\vartheta E_0+\mathcal O(\vartheta^2).
$$

The trace gradient is the negative tangent projection
of the optimal effect, and vanishes at $\sigma_*$.

Its derivative is therefore
$$
\begin{aligned}
\left(\frac{s_i}{r_i+\lambda_j}-1\right)E_0
&=H^\Delta_{ij}\sigma'(0).
\end{aligned}
$$

The same calculation holds for the second real mode.

A first-order retraction has identity differential
in the step variable at zero, giving the asserted
multiplier.
\end{proof}

At $C_*$ in the three-qubit experiment, the largest
transverse Hessian eigenvalue is approximately $76.1814$.
Thus the upper endpoint of linear transverse stability is
$$
2/76.1814\simeq0.02625.
$$

A step of $0.08$ exceeds this endpoint.
This local stability test does not by itself prove
the existence of a particular nonlinear limiting orbit.


\begin{remark}[Checking a proposed crossing mechanism]
For an observed trace-gradient step, put
$A(u)=\sigma+uV$, $0\le u\le1$, with $V$ tangent,
and let $n(u)=\Tr(A(u)_-)$.

Define
$$
M(u)=P(A(u)-(1+n(u))\tau)P.
$$

If both endpoint matrices $M(0),M(1)$ are positive
definite on $\ran P$, then so is $M(u)$.

Indeed, $n(u)$ is convex because it is a maximum of
affine functions $-\Tr(D A(u))$ over effects $D$.
Consequently $M(u)$ is matrix concave.

The compression of $A(u)$ to $\ran P$ is strictly
positive, whereas the compression to $\ker\sigma$
is zero. Hence there are exactly $k$ positive
eigenvalues, all at least $a$.

For an eigenvalue floor below $a$, the retraction is
$$
S(u)=\frac{A(u)_+}{1+n(u)}
$$
and
$$
P(S(u)-\tau)P\succeq\frac{M(u)}{1+n(u)}.
$$

Consequently $\tau-S(u)$ has at least $k$ strictly
negative eigenvalues and, since $\tau\succ0$ and
$\rank S(u)=k$, at least $d-k$ strictly positive ones.

The entire retracted arc stays in the smooth region.

In the independent numerical check using the six
seeds $3000+17s$, $s=0,\ldots,5$, with positive
leading amplitudes $v_1[011],v_2[001]$, from steps
$50$ through $79$ the minimum eigenvalues on $\ran P$
of the two endpoint tests were approximately
$0.01023$ and $0.01030$, respectively.

This is a numerical diagnostic rather than an
interval-arithmetic verification of the trajectories.
\end{remark}
""")


# ==============================================================
# 3. NONCOMMUTING GDA EXTENSION
# ==============================================================

add("general_gda.tex", r"""
% Optional extension for paper3_v14.tex.

\section{Transverse Blocks Without an Alignment Assumption}
\label{app:unaligned_gda}

Let $P=P_k$, $T=T_k(\tau)>0$,
$\tau\succ0$, and $\lambda_k>\lambda_{k+1}$.

Take any $\sigma_*\in\relint\OptSet$ and write
$$
S=\sigma_*|_{\ran P}=\tau_P+R,
$$
where
$$
\tau_P=(P\tau P)|_{\ran P},\qquad R\succ0.
$$

No commutativity of $R$ and $\tau_P$ is assumed.

The pair $(\sigma_*,D_*)$, where $D_*=I-P$,
is a fixed point of projected dynamics, not a local
Nash equilibrium for a generator admitting transverse
rotations.

\begin{proposition}[Transverse expansion at general interior fixed points]
\label{prop:unaligned_gda_audit}

Use the unsmoothed projected discriminator step and
one of the three generator metrics of
Proposition~\ref{prop:gda_instability} and
Remark~\ref{rem:riem_gda}.

Fix one tail eigenvector $v_j$ of $\tau$ with
eigenvalue $\lambda_j$.

On the leading block define
$$
A_j=R+\lambda_jI_k,\qquad
M_j=(I_k+\alpha_D A_j)^{-1}.
$$

Set
$$
G=
\begin{cases}
S,&\text{unitary updates},\\
S^{-1},&\text{state-space updates},\\
2I_k,&\text{unit-sphere factor updates}.
\end{cases}
$$

Define
$$
B_{\mathrm{alt}}=G,\qquad
B_{\mathrm{sim}}=G(I_k+\alpha_DS).
$$

For either ordering $o$, the linearization has an
invariant transverse block of real dimension $4k$,
with real determinant
$$
\det_{\mathbb R}J_o^{(j)}
=
\left(
\frac{\det(I_k+\alpha_GB_o)}
{\det(I_k+\alpha_DA_j)}
\right)^2.
$$

A sufficient condition for strict linear instability is
$$
\frac{\alpha_G}{\alpha_D}>
\lambda_{\max}
\left(B_o^{-1/2}A_jB_o^{-1/2}\right)
$$
for at least one tail eigenvector.

In particular, all equal positive step sizes imply
strict linear instability, even for noncommuting
$R$ and $\tau_P$.

This condition is sufficient, not necessary:
instability in only a subset of modes need not be
detected by a volume test on a larger block.
\end{proposition}

\begin{proof}
The pre-projection operator
$$
X_*=D_*+\alpha_D(\tau-\sigma_*)
$$
is strictly below zero on the leading subspace and
strictly above one on its complement.

Hence the projection is smooth near $X_*$ and locally
produces orthogonal projectors of rank $d-k$.
We may work on the local manifold of feasible
projector effects.

The generator is stationary for fixed $D_*$ because
leakage is nonnegative and vanishes at $\sigma_*$.

For $x,z\in\mathbb C^k$, embed the following matrices
in the leading and $j$th tail subspaces, extending
them by zero on all other tail directions:
$$
K(x)=\frac1{\sqrt2}
\begin{pmatrix}
0&-x\\
x^\dagger&0
\end{pmatrix},
$$
$$
E(z)=\frac1{\sqrt2}
\begin{pmatrix}
0&z\\
z^\dagger&0
\end{pmatrix}.
$$

Use the feasible curves
$$
e^{K(x)}\sigma_*e^{-K(x)}
$$
and
$$
e^{-K(z)}D_*e^{K(z)}.
$$

Their first variations are $E(Sx)$ and $E(z)$,
respectively.

Moreover,
$$
\normF{K(x)}=\|x\|_2,
$$
$$
\langle E(z),E(w)\rangle_{\mathrm F}
=\operatorname{Re}(z^\dagger w).
$$

Diagonalizing $R$ only for differentiating the
clipping map shows that the derivative on $E(w)$
is $E(M_jw)$, by the divided differences between
$-\alpha_DR$ and $1+\alpha_D\lambda_j$.

Hence the discriminator coordinate satisfies,
to first order,
$$
z^+=M_j(z-\alpha_DSx).
$$

For the generator, leakage equals $x^\dagger Sx/2$
to second order.

The effect perturbation contributes the bilinear term
$$
\operatorname{Re}(z_{\mathrm{act}}^\dagger Sx)
$$
to $\Tr(D_{\mathrm{act}}\sigma)$.

The generator takes its partial gradient holding
the selected discriminator fixed.

The coordinate metric is $I_k$ for the unitary update
and $S^2$ for the embedded state-space update,
since the state variation is $E(Sx)$.

For a unit-norm factor with leading rows $S^{1/2}$,
the corresponding variation has only the $j$th row
nonzero, namely $x^\dagger S^{1/2}/\sqrt2$.

Its coordinate metric is $S/2$ in the real inner
product convention.

Thus in all three cases the first-order generator
update is
$$
x^+=x+\alpha_GG(x+z_{\mathrm{act}}).
$$

The metrics are block orthogonal between distinct
tail rows and leading variations.
The leakage quadratic form is a sum of the individual
tail-row forms, with no leading-block terms, and
the mixed payoff pairs only matching rows.

This proves invariance of the indicated block of the
linearization.
Retraction does not alter these first-order updates.

For alternating updates, $z_{\mathrm{act}}=z^+$,
so the Jacobian is a product of block triangular
matrices with complex determinant
$$
\det M_j\det(I_k+\alpha_GG).
$$

For simultaneous updates, $z_{\mathrm{act}}=z$,
and the complex Jacobian is
$$
\begin{pmatrix}
I_k+\alpha_GG&\alpha_GG\\
-\alpha_DM_jS&M_j
\end{pmatrix}.
$$

Taking the Schur complement of $M_j$ gives
the complex determinant
$$
\det M_j
\det(I_k+\alpha_GG+\alpha_D\alpha_GGS).
$$

The real determinant of a complex-linear map is
the squared modulus of its complex determinant.

Finally, $G$ commutes with $S$,
$0\prec S\preceq I_k$, and for each ordering,
$$
B_o\succeq G\succeq S\succ A_j,
$$
because
$$
S-A_j=\tau_P-\lambda_jI_k\succ0.
$$

The proposed step-ratio condition gives
$\alpha_GB_o\succ\alpha_DA_j$.

Determinant monotonicity on positive definite
matrices proves volume expansion and hence spectral
radius greater than one.

The displayed ordering shows that the sufficient
ratio is strictly below one.
\end{proof}
""")


# ==============================================================
# 4. REVISED ABSTRACT
# ==============================================================

add("abstract_revised.tex", r"""
% Proposed title:
% Low-Rank Quantum State Approximation:
% Local Convergence, Adversarial Instability,
% and Thermal Screening

\begin{abstract}
We study gradient and adversarial dynamics for
approximating a quantum state by states of fixed rank
$k$. Under a spectral gap at the cutoff, the
trace-distance minimizers form a convex set on the
leading subspace.

For the squared Frobenius distance to this set we
establish a uniform Riemannian
Polyak--\L{}ojasiewicz inequality in an invariant
neighborhood and give an explicit contraction test
for a spectral retraction.

For projected descent--ascent, we derive transverse
instability conditions at interior fixed points,
including noncommuting padding matrices.
These points are not local Nash equilibria when
the generator can rotate into the tail.

A quadratically regularized discriminator preserves
trace-distance optimality at every global minimizer
on the full rank-constrained state space.
For warm-started nested updates we prove an ergodic
stationarity bound; a separate refinement phase
converges locally to the isotropic minimizer when
the leading spectral block is available.

Finally, we combine cluster energy bounds or a
two-particle reduced-density-matrix relaxation with
variational partition-function bounds to rule out
insufficient rank budgets for thermal targets.

Numerical examples include a three-qubit chain, a
frustrated six-site cluster and a four-orbital active
space of lithium hydride.
\end{abstract}
""")


# ==============================================================
# 5. EDITORIAL NOTES
# ==============================================================

add("editing_notes.md", r"""
# Mathematical review of paper3_v14.tex

## Общий вывод

Рекомендуется существенная доработка перед публикацией.
Основные результаты о локальном PL-неравенстве,
tracking error, геометрии центра и двойственной
нижней границе сохраняются.

## 1. Определение оптимального множества

Перед eq:opt_set_def явно указать:

- $1\le k<d$;
- $\lambda_k(\tau)>\lambda_{k+1}(\tau)$;
- $T_k(\tau)>0$;
- $\Delta(\sigma,\tau)=\frac12\|\sigma-\tau\|_1$.

При вырожденной границе спектрального отсечения
полное множество оптимизаторов может представлять
собой невыпуклое объединение семейств.

Под границей оптимального множества следует
понимать относительную границу.

Вместо $\det R=0$ использовать
$\det_{\operatorname{ran}P_k}R=0$.

## 2. Метрика

Текст доказывает результаты для embedded
Frobenius metric, а не автоматически для
стандартной quotient metric на факторах.

Рекомендуется удалить слово Quotient либо
явно определить соответствующую метрику.

Дополнительная ссылка:
https://arxiv.org/abs/2204.07830

## 3. Касательное пространство

Для внутреннего блока указать
$A=P_\sigma A P_\sigma=A^\dagger$ и
$\operatorname{Tr}A=0$.

Условие нулевого следа произвольного объемлющего
оператора не гарантирует нулевого следа компрессии.

## 4. PL-геометрия

Доказательство Theorem 2.1 корректно.

Более сильная оценка:

$$
\mu_{\rm PL}(\delta)
=2\left(1-\frac{(1+1/k)\delta^2}{\lambda_k^2}\right).
$$

Можно использовать $\delta_0=\lambda_k/2$.
Смотрите optional_results.tex.

При изменении области обязательно пересчитать
эмпирическую PL-константу для новой трубки.

## 5. Boundary chattering

Доказательство негладкости на границе не доказывает,
что наблюдаемые колебания вызваны её пересечением.

Для исходного эксперимента на шагах 50–79
наименьшее по модулю собственное значение
разности состояний примерно равно 0.001704.

Наблюдаемый режим согласуется с превышением
допустимого шага относительно локальной кривизны.

Рекомендуемая формулировка:

Persistent finite-step oscillations may arise from
excessive transverse curvature even within the smooth
region of the trace-distance objective.

## 6. Fixed points versus Nash equilibria

Для $D_*=I-P_k$ имеем

$$
u(\sigma,D_*)=T_k-\operatorname{Tr}((I-P_k)\sigma).
$$

Если генератор допускает поперечные вращения,
возникновение утечки уменьшает его целевую функцию.

Следовательно, рассматриваемые точки являются
неподвижными точками projected GDA, но не локальными
равновесиями Нэша исходной одновременной игры.

Заменить interior equilibria на
interior fixed points of projected GDA.

## 7. Допустимые возмущения дискриминатора

Выражение $D_*+\delta E_0$ само по себе
не является допустимым эффектом при ненулевом
возмущении.

Использовать допустимую кривую:

$$
D(\delta)=e^{i\delta H_{ij}}D_*e^{-i\delta H_{ij}}.
$$

Её первая производная совпадает с $E_0$.
Формулы якобианов сохраняются.

После двух различных порогов заменить
both determinants strictly exceed one на
the determinant of the corresponding update
strictly exceeds one.

## 8. Moreau smoothing

Удалить утверждение, что Stage 2 необходима
для устранения неизбежной ошибки сглаживания.

Оценка $\eta_Dd/8$ относится к значениям функций,
а не к расстоянию между глобальными оптимизаторами.

Предлагаемая замена:

The bound $\eta_Dd/8$ controls the discrepancy
between objective values rather than a displacement
of the global minimizers. Stage 2 supplies a separate
local convergence guarantee under spectral-block access.

Дополнительная теорема дана в optional_results.tex.

## 9. Tracking

Собственное доказательство рекуррентной оценки
tracking error и RMS stationarity корректно.

Однако Algorithm 1 работы Lin, Jin and Jordan
использует одновременные обновления, тогда как
ваш алгоритм при n_D=1 использует уже обновлённый
дискриминатор.

Ссылаться на их результат как на сопоставление,
а не как на прямую теорему для вашего порядка обновлений.

https://arxiv.org/html/1906.00331

Для общей параметризации можно использовать оценку

$$
L_{\rm env}\le
\frac{\sqrt d}{2}L_2+\frac{L_1^2}{\eta_D}
$$

при соответствующей операторной норме якобиана.

## 10. Stage 2

Заменить строгие неравенства между нормами
на нестрогие там, где возможны нулевые векторы.

Сильная выпуклость в параметрах требует
иммерсии и старта в соответствующей окрестности.

Стандартный Burer–Monteiro фактор имеет
калибровочное ядро и не является иммерсией
без устранения избыточных направлений.

Экспериментальный Stage 2 выполняется в
пространстве состояний, поэтому допустим.

Дополнительный тест дискретной сходимости
при шаге 0.12 приведён в optional_results.tex.

## 11. Численная индексация

Исправить повторную регистрацию одного состояния
в момент переключения.

Исправленные числа обновлений:

- переключение: 91;
- вход в исходную PL-трубку: 94;
- вход в локальный шар: 101;
- вход в локальный подуровень: 101.

Прогрев в 15 шагов следует явно описать.

Вместо резервного значения mu_PL_emp=1.5 при
пустой выборке генерировать исключение.

Указывать выбор фаз собственных векторов или
сохранять начальные матрицы.

## 12. Контрольные эксперименты

Добавить:

1. Stage 1 без locking;
2. непосредственный Stage 2 с исходной точки;
3. прямой спуск по trace distance с шагом 0.02;
4. сравнение по числу вычислений и проекций,
   а не только по числу внешних итераций.

## 13. Химия

Условие D,Q,G PSD и двойственный аргумент
соответствуют используемой вещественной модели.

Для вещественного гамильтониана ограничение
вещественными состояниями можно объяснить
усреднением состояния с комплексно сопряжённым.

Стоимость спектральных разложений порядка $m^6$
не означает такую же стоимость всей плотной
реализации ADMM.

Плотные A_Q, A_G и K_inv требуют памяти порядка
$m^8$, а плотная подготовка обратной матрицы
может требовать порядка $m^{12}$ операций.

Не считать недопустимую primal-точку источником
строгой верхней оценки энергии.

Для проверки сохранённых матриц предлагается
отдельный check_lih.py.

## 14. Округление границ

Строгие нижние границы должны округляться вниз.

В частности, значение 0.8400503569 даёт при
четырёх знаках гарантированную границу 0.8400.

Для кластера значение 0.1448706698 аналогично
даёт 0.1448.

Можно вместо этого объявить, что таблица содержит
округлённые приближённые значения правых частей.

## 15. Screening

Тест даёт достаточное условие невозможности,
а не полное решение вопроса о достаточности
числа анцилл.

Указать предположения:

- чистое фиксированное начальное состояние;
- когерентная унитарная эволюция;
- отсутствие дополнительного классического смешивания;
- отсутствие сбросов и промежуточных измерений,
  увеличивающих ресурс смешивания.

## 16. Двумерный кластер

Первоисточник:

P. W. Anderson.
Limits on the Energy of the Antiferromagnetic
Ground State.
Physical Review 83, 1260 (1951).
https://doi.org/10.1103/PhysRev.83.1260

Линейная оценка сложности требует локальных
списков инцидентности, постоянного размера
блоков и фиксированного числа температур.

Проверочная реализация с полным ED не является
масштабируемой реализацией алгоритма.

## 17. Предлагаемое название

Low-Rank Quantum State Approximation:
Local Convergence, Adversarial Instability,
and Thermal Screening

Если скрининг выделяется в отдельную статью:

Local Convergence and Projected GDA Instability
in Low-Rank Quantum State Approximation.
""")


# ==============================================================
# 6. STAGE 2 TIMING PATCH
# ==============================================================

add("stage2_time_fix.py", r"""
# Replacement fragment for generate_paper3_figures.py.
#
# Replace the second "for t in range(STEPS_B)" loop,
# starting with "if not locked", through the fallback
# "if locking_step is None: locking_step = STEPS_B - 1".
#
# Keep initializations above the loop and the subsequent
# diagnostics beginning with err_center.
#
# This is a fragment, not an independent executable.

lock_warmup = 15
stage2_rows = []

for t in range(STEPS_B):

    if not locked:

        sigma_t = Y_tt @ Y_tt.conj().T
        sigma_t = (
            0.5 * (sigma_t + sigma_t.conj().T)
            / np.trace(sigma_t).real
        )

        for _ in range(n_D_fast):
            grad_D = (
                tau - sigma_t
                - eta_D_smooth * (D_tt - 0.5 * np.eye(d))
            )
            D_tt = project_effect(
                D_tt + alpha_D_fast * grad_D
            )

        leakage = float(
            np.trace((np.eye(d) - P2) @ sigma_t).real
        )

        disc_on_P2 = float(
            la.norm(P2 @ D_tt @ P2, "fro")
        )

        trigger = (
            leakage <= 0.6 * T2
            or (
                leakage <= 1.25 * T2
                and disc_on_P2 < 0.45
            )
        )

        if t >= lock_warmup and trigger:
            locked = True
            locking_step = t
            sigma_locked = sigma_t.copy()

        else:
            tt_trace_dist[t] = get_trace_distance(
                sigma_t, tau
            )

            if t < STEPS_B - 1:

                tr_Dt = float(
                    np.trace(D_tt @ sigma_t).real
                )

                grad_Y_t = (
                    -2.0
                    * (D_tt - tr_Dt * np.eye(d))
                    @ Y_tt
                )

                Y_tt = Y_tt - alpha_G_slow * grad_Y_t
                Y_tt /= la.norm(Y_tt, "fro")

            continue

    # Stage 2 begins immediately at the switching index.

    tt_trace_dist[t] = get_trace_distance(
        sigma_locked, tau
    )

    l_cur, sigma_opt_l = compute_L_set(sigma_locked)

    R_excess = (
        P2 @ (sigma_locked - tau) @ P2
        - (T2 / k_rank) * P2
    )

    j_cur = l_cur + mu_ent * float(
        la.norm(R_excess, "fro") ** 2
    )

    dist_cur = float(
        la.norm(sigma_locked - sigma_center, "fro")
    )

    if t == locking_step:
        lock_diagnostics = {
            "leakage": leakage,
            "disc_on_P2": disc_on_P2,
            "L_set": l_cur,
            "J_lock": j_cur,
            "dist_center": dist_cur,
        }

    if J_lock_hist and j_cur > J_lock_hist[-1] + 1e-13:
        raise ArithmeticError(
            "J_lock increased beyond numerical tolerance"
        )

    J_lock_hist.append(j_cur)

    if t_enter_pl is None and l_cur < delta_0**2:
        t_enter_pl = t

    if (
        t_enter_quad is None
        and dist_cur < T2 / (2 * k_rank)
    ):
        t_enter_quad = t

    if t_enter_c0 is None and j_cur < c_0_stage2:
        t_enter_c0 = t

    grad_amb_l = (
        2.0 * (sigma_locked - sigma_opt_l)
        + 2.0 * mu_ent * (P2 @ R_excess @ P2)
    )

    grad_riem_l = project_tangent_Mk(
        sigma_locked, grad_amb_l
    )

    if 1e-14 < j_cur < c_0_stage2:
        stage2_pl_ratios.append(
            float(la.norm(grad_riem_l, "fro") ** 2)
            / (2.0 * j_cur)
        )

    stage2_rows.append(
        (
            t,
            t - locking_step,
            tt_trace_dist[t],
            l_cur,
            j_cur,
            dist_cur,
        )
    )

    if t < STEPS_B - 1:
        sigma_locked = retract_Mk(
            sigma_locked - 0.12 * grad_riem_l,
            k_rank
        )

if locking_step is None:
    raise RuntimeError("No locking trigger in the window")

if not stage2_pl_ratios:
    raise RuntimeError("No valid Stage 2 PL samples")

np.savetxt(
    "stage2_rows.csv",
    stage2_rows,
    delimiter=",",
    comments="",
    header=(
        "t,n_refinement,trace_distance,"
        "L_set,J_lock,dist_center"
    ),
    fmt=["%d", "%d", "%.17g", "%.17g", "%.17g", "%.17g"],
)
""")


# ==============================================================
# 7. CONSTANTS
# ==============================================================

add("verify_constants.py", r"""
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
""")


# ==============================================================
# 8. NONCOMMUTING GDA NUMERICAL VERIFICATION
# ==============================================================

add("verify_general_gda.py", r"""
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
""")


# ==============================================================
# 9. INDEPENDENT DYNAMICAL CHECKS
# ==============================================================

add("verify_dynamics.py", r"""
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
""")


# ==============================================================
# 10. EXACT CHECK OF THE LiH CERTIFICATE
# ==============================================================

add("check_lih.py", r"""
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
""")


# ==============================================================
# 11. REFERENCE RESULTS
# ==============================================================

add("reference_results.md", r"""
# Independent numerical reference results

These are recorded results from the independent numerical
review, not an execution log of the archive builder itself.

## Three-qubit chain

| Quantity | Value |
|---|---:|
| lambda_1 | 0.712556710 |
| lambda_2 | 0.262134964 |
| lambda_3 | 0.013050931 |
| T_2 | 0.025308325345 |
| Original delta_0 | 0.051536054663 |
| Original delta_0 squared | 0.002655964930 |
| Original theoretical PL | 1.54351914 |
| Improved PL at original radius | 1.88404388 |
| Empirical minimum PL | 1.98629517 |
| Sample count | 294 |
| Final mean L_set | 1.926159e-12 |
| Final mean direct excess squared | 6.292793e-4 |

## GDA

| Quantity | Value |
|---|---:|
| Alternating minimum, t >= 50 | 0.039395577 |
| Alternating maximum, t >= 50 | 0.298544952 |
| BM threshold | 0.012852547 |
| BM determinant | 1.309230752 |
| Locking index | 91 |
| Leakage at switching | 0.014882557 |
| Discriminator leading norm | 0.614857916 |
| J_lock at switching | 0.009554995 |
| Center distance at switching | 0.097181529 |
| Corrected PL tube index | 94 |
| Corrected local sublevel index | 101 |

## Direct trace-gradient curvature

Maximum transverse curvature at the center: 76.18136215.

Upper linear stability endpoint: 0.02625314.

Minimum spectral gap over samples 50–79:
approximately 0.00170393.

Minimum leading-block margin:
approximately 0.01023184.

Minimum raw-step endpoint margin:
approximately 0.01030117.

## Stage 1 without switching

| Step | Trace excess | Center distance |
|---:|---:|---:|
| 219 | 2.7270e-4 | 3.2697e-3 |
| 300 | 1.7385e-6 | 2.6200e-4 |
| 400 | 3.3605e-9 | 1.1681e-5 |
| 500 | 6.5758e-12 | 5.2426e-7 |
| 750 | roundoff | 2.3037e-10 |
| 1000 | roundoff | 1.0528e-13 |

## LiH

| Quantity | Value |
|---|---:|
| E_HF | -7.862023860126 Ha |
| E_FCI | -7.881241971024 Ha |
| E_dual | -7.881294487951 Ha |
| Gap upper estimate | 0.052516927 mHa |
| Primal residual | 1.259813e-5 |
| Objective diagnostic | 6.516711e-6 |

| K | Lower estimate | Numerical FCI |
|---:|---:|---:|
| 1 | 0.9200251785 | 0.9229554887 |
| 2 | 0.8400503569 | 0.8542810384 |
| 4 | 0.6801007139 | 0.7169321378 |
| 8 | 0.3602014278 | 0.4943220402 |

The exact post-check succeeded on the independently
generated numerical matrices.

The author's saved NPZ file must be checked separately.

## Frustrated 2x3 cluster

| Quantity | Value |
|---|---:|
| Exact ground energy | -10.7115450133 |
| Plaquette bound | -12.4994271146 |
| Bond bound | -27.0133222448 |
| log Z_GB | 4.6676536979 |
| log Z | 4.8323979251 |
| beta_var | 0.2506355932 |

| K | Plaquette bound | Exact ED |
|---:|---:|---:|
| 1 | 0.7862176675 | 0.8840401968 |
| 2 | 0.5724353349 | 0.8134444496 |
| 4 | 0.1448706698 | 0.7126152445 |
| 8 | 0 | 0.5588489051 |

Temperature transitions for the 60-point variational grid:

| Method | Crossing 0.20 | Crossing 0 |
|---|---:|---:|
| Bond | 0.15304745 | 0.16217974 |
| Plaquette | 0.42435235 | 0.45929128 |
""")


# ==============================================================
# BUILD THE ARCHIVE
# ==============================================================

print("=" * 64)
print("Building paper3_v14_review.zip")
print("=" * 64)

for name, content in files.items():

    if name.endswith(".py"):
        ast.parse(content, filename=name)

    path = ROOT / name
    path.write_text(content, encoding="utf-8")

    print(f"Created: {path} ({path.stat().st_size} bytes)")


archive_path = Path("paper3_v14_review.zip")

with ZipFile(
    archive_path,
    "w",
    compression=ZIP_DEFLATED,
    compresslevel=9
) as archive:

    for name in sorted(files):

        archive.write(
            ROOT / name,
            arcname=f"{ROOT.name}/{name}"
        )


with ZipFile(archive_path, "r") as archive:

    bad_file = archive.testzip()

    if bad_file is not None:
        raise RuntimeError(
            f"ZIP integrity error: {bad_file}"
        )

    if len(archive.namelist()) != len(files):
        raise RuntimeError("Incorrect archive file count")

    for name, content in files.items():

        restored = archive.read(
            f"{ROOT.name}/{name}"
        ).decode("utf-8")

        if restored.replace("\r\n", "\n") != content:
            raise RuntimeError(
                f"Content mismatch: {name}"
            )


digest = hashlib.sha256(
    archive_path.read_bytes()
).hexdigest()

print()
print("=" * 64)
print("SUCCESS")
print("=" * 64)

print("Archive:", archive_path.resolve())
print("Files:", len(files))
print("Size:", archive_path.stat().st_size, "bytes")
print("SHA-256:", digest)
print("ZIP integrity: OK")
print("UTF-8 content verification: OK")
print()
print("Next steps:")
print("cd paper3_v14_review")
print("python verify_constants.py")
print("python verify_general_gda.py")
print("python verify_dynamics.py")
print("python check_lih.py lih_2rdm_certificate.npz")