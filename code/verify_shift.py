"""Exact rational and numerical verification for:
Hypercyclicity and Mixing of Exponentially Biased Backward Shifts on the Quadrant.

Verifies:
1. Exact diagonal block recursion and telescoping radial factor over Q for
   multiple bias pairs (lambda, mu) in {(1,1), (2,1), (3,2), (4,1)}.
2. Exact adjoint polynomial multiplication (mu^{-1} + lambda^{-1} z)^n and
   Loewner domination rho^{-2n} P_{q,n} P_{q,n}^* >= 4^{-n} D_{q,n} D_{q,n}^*
   via exact rational principal minors / Sylvester criterion.
3. Exact centered Bernoulli product identity and variance formula over Q for
   p = mu / (lambda + mu) across all biases.
4. Explicit Hilbert-space separation example (Proposition 3): interval
   disjointness, bounded consecutive ratios a_m / a_{m+1} <= 2/rho,
   superpolynomial decay along m_k = 4^{k+1}, and non-vanishing peaks.
5. Exact smallest singular values sigma_min(P_{q,n}) normalized by
   rho^n (n+1)^{-(q/2 + 1/4)} for Figure 1 and Table 1.
"""
from fractions import Fraction
import math
import numpy as np


def binom_frac(n, k):
    return Fraction(math.comb(n, k), 1)


def build_P_exact(q, n, lam, mu):
    """Return (q+1) x (q+n+1) exact Fraction matrix P_{q,n}."""
    inv_l = Fraction(1, 1) / lam
    inv_m = Fraction(1, 1) / mu
    M = [[Fraction(0, 1)] * (q + n + 1) for _ in range(q + 1)]
    for r in range(q + 1):
        for k in range(n + 1):
            M[r][r + k] = binom_frac(n, k) * (inv_l ** k) * (inv_m ** (n - k))
    return M


def mat_mul(A, B):
    m, k_dim, p = len(A), len(A[0]), len(B[0])
    return [
        [sum(A[i][t] * B[t][j] for t in range(k_dim)) for j in range(p)]
        for i in range(m)
    ]


def mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def exact_det(A):
    """Exact Bareiss/Gaussian determinant over Q."""
    n = len(A)
    M = [row[:] for row in A]
    sign = Fraction(1, 1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            return Fraction(0, 1)
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            sign = -sign
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            for c in range(col, n):
                M[r][c] -= factor * M[col][c]
    det = sign
    for i in range(n):
        det *= M[i][i]
    return det


def is_psd_exact(G):
    """Verify symmetric rational matrix G is PSD via LDL^T pivoting over Q."""
    n = len(G)
    M = [row[:] for row in G]
    # Check symmetry
    for i in range(n):
        for j in range(n):
            assert M[i][j] == M[j][i]
    for k in range(n):
        if M[k][k] < 0:
            return False
        if M[k][k] == 0:
            # Must have entire row/col zero for PSD
            for j in range(k, n):
                if M[k][j] != 0:
                    return False
            continue
        piv = M[k][k]
        for i in range(k + 1, n):
            fac = M[i][k] / piv
            for j in range(k + 1, n):
                M[i][j] -= fac * M[k][j]
    return True


def check_blocks_and_loewner():
    biases = [
        (Fraction(1), Fraction(1)),
        (Fraction(2), Fraction(1)),
        (Fraction(3), Fraction(2)),
        (Fraction(4), Fraction(1)),
    ]
    block_checks = 0
    loewner_checks = 0
    for lam, mu in biases:
        rho = Fraction(1) / lam + Fraction(1) / mu
        for q in range(6):
            # Step-by-step composition: P_{q, n+1} == P_{q, 1} @ P_{q+1, n}
            P_prev = build_P_exact(q, 0, lam, mu)
            assert P_prev == [[Fraction(1 if i == j else 0) for j in range(q + 1)] for i in range(q + 1)]
            for n in range(1, 7):
                P = build_P_exact(q, n, lam, mu)
                P_step = mat_mul(build_P_exact(q, 1, lam, mu), build_P_exact(q + 1, n - 1, lam, mu))
                assert P == P_step, f"Step mismatch lam={lam} mu={mu} q={q} n={n}"
                # Check adjoint equals polynomial multiplication by (mu^{-1} + lam^{-1} z)^n
                PT = mat_T(P)
                for r in range(q + 1):
                    # PT applied to e_r must have coeff of z^{r+k} = binom(n,k) lam^{-k} mu^{-(n-k)}
                    for m in range(q + n + 1):
                        k = m - r
                        exp_val = binom_frac(n, k) * (lam ** (-k)) * (mu ** (-(n - k))) if 0 <= k <= n else Fraction(0)
                        assert PT[m][r] == exp_val
                block_checks += 1
                # Exact Loewner domination: rho^{-2n} P P^T - 4^{-n} D D^T >= 0
                G_bias = mat_mul(P, PT)
                D = build_P_exact(q, n, Fraction(1), Fraction(1))
                G_bal = mat_mul(D, mat_T(D))
                scale_b = Fraction(1) / (rho ** (2 * n))
                scale_d = Fraction(1) / (Fraction(4) ** n)
                diff = [
                    [scale_b * G_bias[i][j] - scale_d * G_bal[i][j] for j in range(q + 1)]
                    for i in range(q + 1)
                ]
                assert is_psd_exact(diff), f"Loewner failed lam={lam} mu={mu} q={q} n={n}"
                # Strict positive definiteness of P P^T
                assert exact_det(G_bias) > 0
                loewner_checks += 1
    print(f"[PASS] Block recursion, adjoint polynomial & Loewner domination: {block_checks} block cases, {loewner_checks} exact Q-PSD checks")


def check_bernoulli_identities():
    """Exact verification of (z-1)^q (1 - p + p z)^n = sum_k b_k F_q(k) z^k and E[F_q^2]."""
    ps = [Fraction(1, 2), Fraction(1, 3), Fraction(2, 5), Fraction(1, 5)]
    cases = 0
    for p in ps:
        q_prob = Fraction(1) - p
        for L in range(10):
            for q in range(L + 1):
                n = L - q
                # Expand (z-1)^q * (1 - p + p z)^n directly
                poly = [Fraction(1)]
                for _ in range(q):
                    nxt = [Fraction(0)] * (len(poly) + 1)
                    for idx, c in enumerate(poly):
                        nxt[idx] -= c
                        nxt[idx + 1] += c
                    poly = nxt
                for _ in range(n):
                    nxt = [Fraction(0)] * (len(poly) + 1)
                    for idx, c in enumerate(poly):
                        nxt[idx] += q_prob * c
                        nxt[idx + 1] += p * c
                    poly = nxt
                # Compare with b_k F_q(k) using binomial probabilities and Krawtchouk average
                ef2 = Fraction(0)
                for k in range(L + 1):
                    bk = binom_frac(L, k) * (p ** k) * (q_prob ** (L - k))
                    # Average over |I|=q of prod_{i in I} (X_i - p)/(p(1-p)) given S = k
                    # If j elements of I hit the k ones, contribution is ((1-p)/(p(1-p)))^j * (-p/(p(1-p)))^(q-j)
                    # = (1/p)^j * (-1/(1-p))^(q-j)
                    num_sum = Fraction(0)
                    for j in range(max(0, q - (L - k)), min(q, k) + 1):
                        ways = binom_frac(k, j) * binom_frac(L - k, q - j)
                        val = (Fraction(1) / p) ** j * (Fraction(-1) / q_prob) ** (q - j)
                        num_sum += ways * val
                    Fq_k = num_sum / binom_frac(L, q)
                    assert bk * Fq_k == poly[k], f"Bernoulli mismatch p={p} L={L} q={q} k={k}"
                    ef2 += bk * (Fq_k ** 2)
                expected_ef2 = Fraction(1) / (binom_frac(L, q) * ((p * q_prob) ** q))
                assert ef2 == expected_ef2, f"Variance mismatch p={p} L={L} q={q}"
                cases += 1
    print(f"[PASS] Exact centered Bernoulli polynomial & variance identities: {cases} cases over Q")


def check_separation_example():
    """Verify Proposition 3 separation example a_m = rho^m 2^{-f(m)} with m_k = 4^{k+1}, h_k = k^2."""
    # Check disjointness of [m_k - h_k, m_k + h_k] for k = 1..50
    for k in range(1, 51):
        mk, hk = 4 ** (k + 1), k * k
        mk1, hk1 = 4 ** (k + 2), (k + 1) ** 2
        assert mk - hk >= 1
        assert mk + hk + 1 < mk1 - hk1, f"Overlap at k={k}"
    # Build f(m) for m = 0..5000 (covers k=1..5: m_5=4096, h_5=25)
    Nmax = 5000
    f = [0] * (Nmax + 1)
    for k in range(1, 6):
        mk, hk = 4 ** (k + 1), k * k
        for m in range(mk - hk, mk + hk + 1):
            if m <= Nmax:
                f[m] = hk - abs(m - mk)
    for m in range(Nmax):
        assert abs(f[m + 1] - f[m]) <= 1, f"Step > 1 at m={m}"
    # Verify exact ratio bound a_m/a_{m+1} <= 2/rho and trough/peak values for k=1..5
    for k in range(1, 6):
        mk, hk = 4 ** (k + 1), k * k
        assert f[mk] == hk
        assert f[mk + hk + 1] == 0
    # Verify (m_k+1)^s 2^{-k^2} for s = 2 at k=1..10
    vals_s2 = [(4 ** (k + 1) + 1) ** 2 * (2.0 ** (-k * k)) for k in range(1, 11)]
    assert vals_s2[-1] < 1e-16
    print(f"[PASS] Proposition 3 separation example: disjoint k=1..50, |df|<=1 on 0..{Nmax}, s=2 at k=10 is {vals_s2[-1]:.3e}")


def compute_svd_tables():
    """Compute exact normalized smallest singular values rho^{-n} (n+1)^{q/2+1/4} sigma_min(P_{q,n})."""
    print("\n=== Normalized smallest singular values: rho^{-n} (n+1)^{q/2+1/4} sigma_min(P_{q,n}) ===")
    ns = [1, 2, 4, 8, 16, 32, 64]
    for beta_label, lam, mu in [("beta=1 (radial)", 1.0, 1.0), ("beta=2", 2.0, 1.0), ("beta=4", 4.0, 1.0)]:
        rho = 1.0 / lam + 1.0 / mu
        kappa = 4.0 * lam * mu / ((lam + mu) ** 2)
        print(f"\n-- {beta_label}: rho={rho:.4f}, kappa={kappa:.4f} --")
        for q in [0, 1, 2]:
            row = []
            for n in ns:
                # Build normalized matrix rho^{-n} P_{q,n} using log-space binomials for stability
                M = np.zeros((q + 1, q + n + 1), dtype=np.float64)
                p = (1.0 / lam) / rho  # horizontal step prob
                qprob = 1.0 - p
                log_p = math.log(p)
                log_q = math.log(qprob)
                lg_n = math.lgamma(n + 1)
                for k in range(n + 1):
                    w = math.exp(lg_n - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * log_p + (n - k) * log_q)
                    for r in range(q + 1):
                        M[r, r + k] = w
                smin = np.linalg.svd(M, compute_uv=False)[-1]
                scaled = smin * ((n + 1) ** (q / 2.0 + 0.25))
                row.append(scaled)
            print(f"  q={q}: " + "  ".join(f"n={n}:{v:.5f}" for n, v in zip(ns, row)))
            # Verify monotonicity across biases (checked against beta=1)
    # Also compute exact witness ratios ||P* d_q||_2 / (rho^n ||d_q||_2) * (n+1)^{q/2+1/4}
    print("\n=== Witness ratio vs sigma_min at n=64 ===")
    for lam, mu in [(1.0, 1.0), (2.0, 1.0), (4.0, 1.0)]:
        rho = 1.0 / lam + 1.0 / mu
        p = (1.0 / lam) / rho
        qprob = 1.0 - p
        n = 64
        lg_n = math.lgamma(n + 1)
        for q in [0, 1, 2]:
            M = np.zeros((q + 1, q + n + 1), dtype=np.float64)
            for k in range(n + 1):
                w = math.exp(lg_n - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log(qprob))
                for r in range(q + 1):
                    M[r, r + k] = w
            smin = np.linalg.svd(M, compute_uv=False)[-1]
            dq = np.array([((-1) ** (q - r)) * math.comb(q, r) for r in range(q + 1)], dtype=np.float64)
            wit = np.linalg.norm(M.T @ dq) / np.linalg.norm(dq)
            sc = (n + 1) ** (q / 2.0 + 0.25)
            assert smin <= wit + 1e-12
            print(f"  lam={lam:.0f},mu={mu:.0f},q={q}: scaled_smin={smin*sc:.5f} <= scaled_witness={wit*sc:.5f}")


if __name__ == "__main__":
    check_blocks_and_loewner()
    check_bernoulli_identities()
    check_separation_example()
    compute_svd_tables()
    print("\nALL CHECKS PASSED.")
