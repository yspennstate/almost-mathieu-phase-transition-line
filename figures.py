"""Almost Mathieu operator on the line L = delta: the figures of the paper.

lambda = 2, t = 1/2, and the continued fraction of alpha is built as in the proof of the second theorem,
with q1 = 36 and q2 = 397.  Finite boxes, all eigenvalues and eigenfunctions in 1600-bit fixed point.
Run:  python figures.py          (writes fig_*.pdf and numbers.txt; a few minutes)
"""
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpmath import mp, mpf, cos, sin, pi, log, floor

mp.dps = 520
BITS = 1600
ONE = 1 << BITS
LAM, T0 = 2, mpf(1) / 2
L = log(LAM)
B = 150
OUT = []
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'lines.linewidth': 0.9, 'pdf.fonttype': 42})


def nm(t):
    return abs(t - floor(t + mpf(1) / 2))


def continued_fraction():
    """partial quotients with q1 = 36, q2 = 397, then q_{j+2} = t (2 pi q_j)^2 lambda^q_j / q_{j+1}."""
    a = [36, 11]
    q = [1, 36, 397]
    for j in (1, 2):
        target = T0 * (2 * pi * q[j]) ** 2 * mpf(LAM) ** q[j] / q[j + 1]
        k = int(floor((target - q[j]) / q[j + 1]))
        a.append(k)
        q.append(k * q[j + 1] + q[j])
    x = mpf(0)
    for k in reversed(a + [1] * 800):
        x = 1 / (k + x)
    return x, q


ALPHA, Q = continued_fraction()
Q1, Q2 = Q[1], Q[2]


def theta(signs):
    acc = mpf(0)
    for s, q in zip(signs, Q[1:4]):
        x = q * ALPHA
        acc += s * (x - floor(x + mpf(1) / 2))
    return -acc / 2


class Box:
    def __init__(self, signs):
        self.signs = signs
        self.th = theta(signs)
        self.n1 = signs[0] * Q1
        self.n2 = self.n1 + signs[1] * Q2
        self.lo = min(0, self.n2) - B
        self.hi = max(0, self.n2) + B
        self.xs = range(self.lo, self.hi + 1)
        self.V = [int((2 * LAM * cos(2 * pi * (self.th + x * ALPHA))) * mpf(ONE)) for x in self.xs]

    def T(self, n, q):
        return mpf(LAM) ** (-q) / ((2 * pi * q) ** 2 * nm(q * ALPHA) * nm(2 * self.th + n * ALPHA))

    def solve(self, e):
        u, prev, cur = [], 0, ONE
        for v in self.V:
            u.append(cur)
            prev, cur = cur, ((e - v) * cur >> BITS) - prev
        u.append(cur)
        return u

    def above(self, e):
        """number of eigenvalues of the box above e (sign changes)."""
        prev, cur, count, sign = 0, ONE, 0, 1
        for v in self.V:
            prev, cur = cur, ((e - v) * cur >> BITS) - prev
            if cur and (cur > 0) != (sign > 0):
                count += 1
                sign = -sign
        return count

    def eigenvalues(self, a, b):
        """all eigenvalues in [a, b], to 2^-1300."""
        out, stack = [], [(a, b, self.above(a), self.above(b))]
        while stack:
            a, b, na, nb = stack.pop()
            if na == nb:
                continue
            if b - a <= 1 << (BITS - 1300):
                out += [(a + b) // 2] * (na - nb)
                continue
            m = (a + b) // 2
            nm_ = self.above(m)
            stack += [(a, m, na, nm_), (m, b, nm_, nb)]
        return sorted(out)

    def approximate(self, howmany):
        d = np.array([v / ONE for v in self.V])
        n = len(d)
        w, z = np.linalg.eigh(np.diag(d) + np.eye(n, k=1) + np.eye(n, k=-1))
        i0 = -self.lo
        score = np.abs(z[i0]) / np.abs(z).max(axis=0)
        order = np.argsort(-score)
        chosen = []
        for k in order:
            if score[k] < 0.01:
                break
            if all(abs(w[k] - c) > 1e-6 for c in chosen):
                chosen.append(w[k])
            if len(chosen) == howmany:
                break
        return chosen

    def states(self, howmany):
        """(E, u) with u(0) = 1 for eigenvalues whose eigenfunction is large at 0."""
        res = []
        for w in self.approximate(howmany):
            a = int(mpf(float(w) - 1e-9) * ONE)
            b = int(mpf(float(w) + 1e-9) * ONE)
            for e in self.eigenvalues(a, b):
                u = self.solve(e)
                u0 = u[-self.lo]
                vals = {x: mpf(u[x - self.lo]) / u0 for x in range(self.lo, self.hi + 1)}
                if max(abs(v) for v in vals.values()) > 100:   # keep u bounded on the box: admissible
                    continue
                res.append((mpf(e) / ONE, vals))
        return res


def save(fig, name):
    fig.savefig(name + '.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def axes(w=2.8, h=2.2):
    return plt.subplots(figsize=(w, h))


def legend(ax, ncol=3):
    ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=ncol,
              columnspacing=0.8, handlelength=1.6)


def lg(v):
    return float(log(abs(v) + mpf(10) ** -400, 10))


def efun(box, st, name, marks=True):
    fig, ax = axes(2.8, 2.1)
    E, u = st
    xs = list(box.xs)
    ax.plot(xs, [lg(u[x]) for x in xs], color='black', lw=0.6)
    for p in (0, box.n1, box.n2):
        ax.axvline(p, color='0.6', lw=0.5, ls=':')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$\\log_{10}|u(x)|$')
    save(fig, name)


def law(box, u, j):
    """left side and right side of the reflection law at step j."""
    n, q, m = (box.n1, Q1, 0) if j == 1 else (box.n2, Q2, box.n1)
    eps = 1 if j == 1 else box.signs[0] * box.signs[1]
    c = u[n]
    lhs = abs(c) / abs(1 - c * c)
    rhs = box.T(n, q) * abs(u[m]) ** eps
    flipped = box.T(n, q) * abs(u[m]) ** (-eps)
    return lhs, rhs, flipped


def number_figures(box):
    ks = range(1, 1101)
    for name, f, lab in (('fig_phase', lambda k: nm(2 * box.th + k * ALPHA), '$-\\log s(k)/|k|$'),
                         ('fig_freq', lambda k: nm(k * ALPHA), '$-\\log\\Vert k\\alpha\\Vert/|k|$')):
        fig, ax = axes()
        for sgn, col, lbl in ((1, 'black', '$k>0$'), (-1, '0.6', '$k<0$')):
            ax.plot(list(ks), [float(-log(f(sgn * k)) / k) for k in ks], '.', color=col, ms=2, label=lbl)
        ax.axhline(float(L), color='black', lw=0.5, ls='--', label='$L$')
        ax.set_ylim(-0.05, 0.85)
        ax.set_xlabel('$|k|$')
        ax.set_ylabel(lab)
        legend(ax)
        save(fig, name)
    fig, ax = axes()
    for sgn, col, lbl in ((1, 'black', '$A(N)$'), (-1, '0.6', '$A(-N)$')):
        acc, ys = mpf(0), []
        for i in ks:
            acc -= L + log(2 * abs(sin(pi * i * ALPHA))) + log(2 * abs(sin(pi * (2 * box.th + sgn * i * ALPHA))))
            ys.append(float(acc / log(10)))
        ax.plot(list(ks), ys, color=col, lw=0.6, label=lbl)
    ax.set_xlabel('$N$')
    ax.set_ylabel('$\\log_{10}A(\\pm N)$')
    legend(ax)
    save(fig, 'fig_A')


def A(box, n):
    acc = mpf(1)
    s = 1 if n > 0 else -1
    for i in range(1, abs(n) + 1):
        acc /= LAM * 2 * abs(sin(pi * i * ALPHA)) * 2 * abs(sin(pi * (2 * box.th + s * i * ALPHA)))
    return acc


def signs_figure():
    fig, ax = axes()
    for name, eps, col, ls in (('constant', lambda j: 1, 'black', '-'), ('alternating', lambda j: -1, '0.6', '-'),
                               ('every third', lambda j: -1 if j % 3 == 0 else 1, 'black', '--')):
        x, ys = 2 * log(T0), []
        for j in range(1, 31):
            ys.append(float(x / log(10)))
            x = eps(j) * x + 2 * log(T0)
        ax.plot(range(1, 31), ys, color=col, ls=ls, marker='o', ms=2, label=name)
    ax.set_xlabel('$j$')
    ax.set_ylabel('$\\log_{10}a_j$')
    legend(ax)
    save(fig, 'fig_signs')


def main():
    OUT.append('q %d %d %.3e %.3e' % (Q1, Q2, float(Q[3]), float(Q[4]) if Q[4] < mpf(10) ** 300 else 0))
    boxes = {'same': Box((1, 1, 1)), 'flip': Box((1, -1, 1))}
    data = {}
    for key, box in boxes.items():
        cache = 'states_%s.pkl' % key
        if os.path.exists(cache):
            sts = pickle.load(open(cache, 'rb'))
        else:
            sts = box.states(48)
            pickle.dump(sts, open(cache, 'wb'))
        data[key] = sts
        OUT.append('%s: n1=%d n2=%d states=%d T1=%.6f T2=%.6f' % (key, box.n1, box.n2, len(sts),
                   float(box.T(box.n1, Q1)), float(box.T(box.n2, Q2))))
    # eigenfunctions: the state closest to energy 0, and the pair nearest to it
    for key, box in boxes.items():
        sts = data[key]
        small = [s for s in sts if abs(s[1][box.n2]) < 1]
        st = min(small, key=lambda s: abs(s[0]))
        efun(box, st, 'fig_efun_' + key)
        if key == 'same':
            big = [s for s in sts if abs(s[1][box.n2]) > 1]
            other = min(big, key=lambda s: abs(s[0] - st[0]))
            OUT.append('pair: E difference %.3e, |u(n2)| %.6f and %.6f, product %.6f' % (
                float(abs(st[0] - other[0])), float(abs(st[1][box.n2])), float(abs(other[1][box.n2])),
                float(abs(st[1][box.n2] * other[1][box.n2]))))
            efun(box, other, 'fig_efun_partner')
            fig, ax = axes()
            xs = list(range(max(-B, -(abs(box.n2) // 2)), abs(box.n2) // 2 + 1))
            u = st[1]
            err = [lg(u[box.n2 - x] - u[box.n2] * u[x]) for x in xs]
            bound = [float((L * abs(x) - L * abs(box.n2)) / log(10)) for x in xs]
            ax.plot(xs, err, color='black', lw=0.6, label='$|u(n-x)-u(n)u(x)|$')
            ax.plot(xs, bound, color='0.6', ls='--', label='$e^{L|x|-Ln}$')
            ax.set_xlabel('$x$')
            ax.set_ylabel('$\\log_{10}$')
            legend(ax, 2)
            save(fig, 'fig_reflect')
            worst = max(e - b for e, b in zip(err, bound))
            OUT.append('reflection: largest log10(error/bound) %.3f at n=%d' % (worst, box.n2))
    # the reflection law
    fig, ax = axes()
    fig2, ax2 = axes()
    fig3, ax3 = axes()
    worst = {1: 0.0, 2: 0.0}
    ctrl = []
    ratios = []
    for key, box, mk in (('same', boxes['same'], 'o'), ('flip', boxes['flip'], 's')):
        a1, a2 = A(box, box.n1), A(box, box.n2)
        for E, u in data[key]:
            for j in (1, 2):
                lhs, rhs, flipped = law(box, u, j)
                err = float(abs(lhs / rhs - 1))
                worst[j] = max(worst[j], err)
                ax2.semilogy(float(E), err + 1e-18, mk, color='black' if j == 1 else '0.55', ms=2.5,
                             mfc='none' if key == 'flip' else None)
                if j == 2:
                    ax.loglog(float(rhs), float(lhs), mk, color='black' if key == 'same' else '0.55', ms=3)
                    ax.loglog(float(flipped), float(lhs), 'x', color='0.75', ms=3)
                    ctrl.append(float(abs(lhs / flipped - 1)))
            small = abs(u[box.n2]) < 1
            if small:
                v = max(abs(u[box.n2]), abs(u[box.n2 - 1]))
                ratios.append((float(E), float(v / a2), key))
    lim = ax.get_xlim()
    ax.plot(lim, lim, color='black', lw=0.4)
    ax.set_xlabel('$T_2|u(n_1)|^{\\varepsilon_2}$')
    ax.set_ylabel('$|u(n_2)|/|1-u(n_2)^2|$')
    save(fig, 'fig_law')
    ax2.set_xlabel('energy $E$')
    ax2.set_ylabel('relative error')
    save(fig2, 'fig_law_err')
    for key, mk, col in (('same', 'o', 'black'), ('flip', 's', '0.55')):
        ax3.plot([r[0] for r in ratios if r[2] == key], [r[1] for r in ratios if r[2] == key], mk, color=col, ms=3,
                 label='$n_2=%d$' % boxes[key].n2)
    ax3.set_ylim(0, None)
    ax3.set_xlabel('energy $E$')
    ax3.set_ylabel('$\\max(|u(n_2)|,|u(n_2-1)|)/A(n_2)$')
    legend(ax3)
    save(fig3, 'fig_ratio_A')
    OUT.append('law step 1 (no asymptotics yet) largest relative error %.3e' % worst[1])
    OUT.append('law step 2 largest relative error %.3e %s' % (worst[2], 'PASS' if worst[2] < 0.05 else 'FAIL'))
    OUT.append('control with the sign of epsilon reversed: smallest relative error %.3f %s' % (
        min(ctrl), 'PASS' if min(ctrl) > 0.3 else 'FAIL'))
    OUT.append('ratio |u|/A(n2) range %.3f %.3f' % (min(r[1] for r in ratios), max(r[1] for r in ratios)))
    for key, box in boxes.items():
        OUT.append('%s log10 A(n1)=%.3f A(n2)=%.3f' % (key, float(log(A(box, box.n1), 10)), float(log(A(box, box.n2), 10))))
    number_figures(boxes['same'])
    signs_figure()
    open('numbers.txt', 'w').write('\n'.join(OUT) + '\n')
    print('\n'.join(OUT))


if __name__ == '__main__':
    main()
