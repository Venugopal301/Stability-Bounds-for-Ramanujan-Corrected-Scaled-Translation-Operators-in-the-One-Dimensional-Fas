#!/usr/bin/env python3
"""
Accuracy of Ramanujan's factorial approximation
    R_j = sqrt(pi) (j/e)^j (8 j^3 + 4 j^2 + j + 1/30)^(1/6)
versus j!, and of Stirling's leading-order approximation.

Columns produced
    rho_j - 1                 with rho_j = R_j / j!
    11 / (11520 j^4)          leading term of the asymptotic expansion
    kappa_j^Stirling / sqrt(2 pi j)   with kappa_j^Stirling = j! / (j/e)^j
    |S_j - j!| / j!           relative error of the full Stirling approximation
                              S_j = sqrt(2 pi j) (j/e)^j   (~ 1/(12 j))

Only the Python standard library is used.  All quantities are computed in
60-digit decimal arithmetic, so rho_j - 1 (which is ~1e-10 at j = 50) is
free of cancellation error and no "double precision" caveat is needed.

Usage
    python3 ramanujan_table.py                  # print table, run checks
    python3 ramanujan_table.py --latex out.tex  # also write a LaTeX table body
    python3 ramanujan_table.py -j 1 2 5 10 20 50 100
"""
import argparse
import math
from decimal import Decimal, getcontext

getcontext().prec = 60

# pi to 60 significant digits (decimal does not provide pi)
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
E = Decimal(1).exp()


def factorial(j):
    return Decimal(math.factorial(j))


def stirling_leading(j):
    """(j/e)^j"""
    J = Decimal(j)
    return (J.ln() * J - J).exp()          # exp(j ln j - j)


def ramanujan(j):
    """R_j = sqrt(pi) (j/e)^j (8j^3 + 4j^2 + j + 1/30)^(1/6)"""
    J = Decimal(j)
    poly = 8 * J**3 + 4 * J**2 + J + Decimal(1) / 30
    return PI.sqrt() * stirling_leading(j) * (poly.ln() / 6).exp()


def rho_minus_1(j):
    return ramanujan(j) / factorial(j) - 1


def leading_term(j):
    return Decimal(11) / (Decimal(11520) * Decimal(j) ** 4)


def stirling_ratio(j):
    """kappa_j^Stirling / sqrt(2 pi j),  kappa_j^Stirling = j!/(j/e)^j"""
    return factorial(j) / stirling_leading(j) / (2 * PI * Decimal(j)).sqrt()


def stirling_rel_error(j):
    """|S_j - j!| / j!  with S_j = sqrt(2 pi j) (j/e)^j  (= 1 - S_j/j!)"""
    S = (2 * PI * Decimal(j)).sqrt() * stirling_leading(j)
    return abs(S - factorial(j)) / factorial(j)


def sci(x, digits=2):
    """Format a Decimal as (mantissa, exponent) in scientific notation."""
    s = f"{x:.{digits}e}"
    m, ex = s.split("e")
    return m, int(ex)


def latex_sci(x, digits=2):
    m, ex = sci(x, digits)
    return rf"${m}\cdot 10^{{{ex}}}$"


def text_sci(x, digits=2):
    m, ex = sci(x, digits)
    return f"{m}e{ex:+03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, nargs="+",
                    default=[1, 2, 5, 10, 20, 50],
                    help="orders to tabulate")
    ap.add_argument("--latex", metavar="FILE",
                    help="write the tabular environment to FILE")
    ap.add_argument("--check-max", type=int, default=3000,
                    help="verify rho_j > 1 for all 1 <= j <= this value")
    args = ap.parse_args()

    rows = [(j, rho_minus_1(j), leading_term(j), stirling_ratio(j),
             stirling_rel_error(j)) for j in args.j]

    print(f"{'j':>4} {'rho_j-1':>10} {'11/(11520 j^4)':>15} "
          f"{'kappa_St/sqrt(2pi j)':>21} {'Stirling rel.err':>17} "
          f"{'(rho-1)/lead':>13} {'Stirl/Ramanujan':>16}")
    for j, r1, lead, sr, se in rows:
        print(f"{j:>4} {text_sci(r1):>10} {text_sci(lead):>15} "
              f"{sr:>21.4f} {text_sci(se):>17} "
              f"{float(r1 / lead):>13.4f} {text_sci(se / r1):>16}")

    # ---- sanity checks (reported, not asserted silently) -------------------
    bad = [j for j in range(1, args.check_max + 1) if rho_minus_1(j) <= 0]
    print(f"\nrho_j > 1 for all 1 <= j <= {args.check_max}: "
          f"{'yes' if not bad else 'NO, fails at ' + str(bad[:5])}")
    big = 1000
    print(f"(rho_j - 1) * j^4 at j = {big}: "
          f"{float(rho_minus_1(big) * Decimal(big)**4):.6e}   "
          f"(11/11520 = {11/11520:.6e})")
    print(f"kappa_j^Stirling / sqrt(2 pi j) - 1 vs 1/(12 j) at j = 50: "
          f"{float(stirling_ratio(50) - 1):.6e} vs {1/600:.6e}")

    if args.latex:
        lines = [r"\begin{tabular}{rccccc}", r"\toprule",
                 r"$r$ & $\rho_r-1$ & $\dfrac{11}{11520\,r^{4}}$ & "
                 r"$\dfrac{\kappa_r^{\mathrm{Stirling}}}{\sqrt{2\pi r}}$ & "
                 r"$\dfrac{|S_r-r!|}{r!}$ & "
                 r"$\dfrac{|S_r-r!|}{R_r-r!}$ \\",
                 r"\midrule"]
        for j, r1, lead, sr, se in rows:
            lines.append(f"{j} & {latex_sci(r1)} & {latex_sci(lead)} & "
                         f"{sr:.4f} & {latex_sci(se)} & "
                         f"{latex_sci(se / r1)} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        with open(args.latex, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"\nLaTeX table written to {args.latex}")


if __name__ == "__main__":
    main()
