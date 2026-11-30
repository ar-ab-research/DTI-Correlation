"""Power for questions 3 to 5 of the study proposal, at the sample size the trial plans.

Q3  ATR and SLF FA, DO present vs absent on UDS            Mann-Whitney
Q4  ATR and SLF FA vs NBSS total                           Spearman
Q5  baseline ATR and SLF FA, responders vs non-responders  Mann-Whitney, active arm only

These are the tests the pipeline runs (dtic/stats.py), two-sided at alpha 0.05, in the
MSBladder cohort only. FA is the primary measure; MD, the secondary one, is tested the
same way at the same n, so its power is the same for the same effect size. For each
question the script prints the smallest effect that 80% power can detect, the power at
a few benchmark effects, and roughly how many subjects 80% power would need.

Power is simulated with the same scipy tests the pipeline calls, so small-sample
behaviour (exact Mann-Whitney p-values) is included. The closed-form approximation is
printed beside it as a check, and is what the sample-size lines use.

Sample sizes come from the MSBladder protocol (v4.6): 26 evaluable patients (29 enrolled
with 10% loss), randomised 17 active to 9 sham, and 40% non-responders in the pilot.
The DO rate is not in the protocol: 65% is an assumption, change it with --do-rate.
Change any of them on the command line once the real counts are known:

    python scripts/power_analysis.py
    python scripts/power_analysis.py --n 24 --do-rate 0.7 --n-active 15

Rank tests do not care about the shape of the data, so effects are given on a normal
scale (Cohen's d for groups, Spearman rho for correlations). The proposal expects lower
FA with DO, with worse symptoms and in non-responders; the tests are two-sided, so the
direction does not change the power.

Needs numpy and scipy only.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy import stats

STUDY = "DTI white matter integrity"
OUTCOME = "FA in the ATR and SLF"
# how many primary outcomes the pipeline tests in each question, for the Bonferroni
# line: FA in the ATR and FA in the SLF
N_TESTS = {"q3": 2, "q4": 2, "q5": 2}

ARE = 3 / math.pi   # efficiency of a rank test against the t-test, for normal data (0.955)
D_BENCH = (0.5, 0.8, 1.2)
RHO_BENCH = (0.3, 0.5, 0.7)


# ---- closed-form approximations ---------------------------------------------------------

def group_power(d: float, n1: int, n2: int, alpha: float) -> float:
    """Mann-Whitney power, as the t-test's power with each group shrunk by the ARE."""
    m1, m2 = n1 * ARE, n2 * ARE
    df = m1 + m2 - 2
    nc = d * math.sqrt(m1 * m2 / (m1 + m2))
    t = stats.t.ppf(1 - alpha / 2, df)
    power = stats.nct.sf(t, df, nc) + stats.nct.cdf(-t, df, nc)
    return float(power) if np.isfinite(power) else 1.0   # nct gives up only when power is ~1


def corr_power(rho: float, n: int, alpha: float) -> float:
    """Spearman power by Fisher's z, with the 1.06 variance factor for rank correlation."""
    se = math.sqrt(1.06 / (n - 3))
    z = math.atanh(min(rho, 0.9999)) / se
    c = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(z - c) + stats.norm.cdf(-z - c))


def n_needed(power_at_n, target: float, start: int = 6, stop: int = 5000) -> int | None:
    for n in range(start, stop):
        if power_at_n(n) >= target:
            return n
    return None


# ---- simulation, with the pipeline's own tests ------------------------------------------
# the same random draws are reused for every effect size, so power rises smoothly with
# the effect and the smallest detectable effect can be found by bisection

class GroupSim:
    def __init__(self, n1: int, n2: int, sims: int, rng):
        self.a = rng.normal(size=(sims, n1))
        self.b = rng.normal(size=(sims, n2))

    def power(self, d: float, alpha: float) -> float:
        p = stats.mannwhitneyu(self.a + d, self.b, alternative="two-sided", axis=1).pvalue
        return float(np.mean(p < alpha))


class CorrSim:
    def __init__(self, n: int, sims: int, rng):
        self.n = n
        self.x = rng.normal(size=(sims, n))
        self.e = rng.normal(size=(sims, n))

    def power(self, rho: float, alpha: float) -> float:
        n = self.n
        r = 2 * math.sin(math.pi * rho / 6)   # the normal correlation whose Spearman rho is rho
        y = r * self.x + math.sqrt(1 - r * r) * self.e
        rx = stats.rankdata(self.x, axis=1) - (n + 1) / 2
        ry = stats.rankdata(y, axis=1) - (n + 1) / 2
        rs = (rx * ry).sum(1) / np.sqrt((rx * rx).sum(1) * (ry * ry).sum(1))
        t = rs * np.sqrt((n - 2) / np.clip(1 - rs * rs, 1e-12, None))
        p = 2 * stats.t.sf(np.abs(t), n - 2)   # the p-value scipy's spearmanr reports
        return float(np.mean(p < alpha))


def smallest_effect(power_at, target: float, high: float, steps: int = 30) -> float:
    """Bisection for the effect where power_at first reaches target. nan if it never does."""
    if power_at(high) < target:
        return float("nan")
    low = 0.0
    for _ in range(steps):
        mid = (low + high) / 2
        low, high = (mid, high) if power_at(mid) < target else (low, mid)
    return high


# ---- reporting --------------------------------------------------------------------------

def d_label(d: float) -> str:
    if math.isnan(d):
        return "not reachable"
    return "small" if d < 0.5 else "medium" if d < 0.8 else "large" if d < 1.2 else "very large"


def rho_label(r: float) -> str:
    if math.isnan(r):
        return "not reachable"
    return "small" if r < 0.3 else "medium" if r < 0.5 else "large"


def rank_biserial(d: float) -> float:
    """The rank-biserial r the pipeline reports, for groups a normal shift of d SDs apart."""
    return 2 * stats.norm.cdf(d / math.sqrt(2)) - 1


def split(n: int, share: float) -> tuple[int, int]:
    n1 = min(max(int(round(n * share)), 1), n - 1)
    return n1, n - n1


def group_question(title, labels, n1, n2, k, who, args, rng) -> float:
    alpha, target = args.alpha, args.power
    pct = f"{target:.0%}"
    print(f"\n{title}")
    print(f"  n = {n1} {labels[0]} / {n2} {labels[1]}")
    sim = GroupSim(n1, n2, args.sims, rng)
    first = float("nan")
    for name, a in [("unadjusted", alpha), (f"Bonferroni over {k} outcomes", alpha / k)]:
        d = smallest_effect(lambda e: sim.power(e, a), target, 5.0)
        approx = next((e / 100 for e in range(1, 501) if group_power(e / 100, n1, n2, a) >= target),
                      float("nan"))
        first = d if math.isnan(first) else first
        print(f"  {pct} power needs d >= {d:.2f} ({d_label(d)}), rank-biserial r >= "
              f"{rank_biserial(d):.2f}   [{name}, alpha {a:.3g}; closed form says d >= {approx:.2f}]")
    print("  power at benchmark effects, unadjusted:")
    for d in D_BENCH:
        print(f"    d = {d:.1f} ({d_label(d)}, r = {rank_biserial(d):.2f}): {sim.power(d, alpha):.2f}")
    share = n1 / (n1 + n2)
    for d in D_BENCH[:2]:
        need = n_needed(lambda n: group_power(d, *split(n, share), alpha), target)
        print(f"  for {pct} power at d = {d:.1f}: about {need} {who}, in the same proportions")
    return first


def corr_question(title, n, k, args, rng) -> float:
    alpha, target = args.alpha, args.power
    pct = f"{target:.0%}"
    print(f"\n{title}")
    print(f"  n = {n}")
    sim = CorrSim(n, args.sims, rng)
    first = float("nan")
    for name, a in [("unadjusted", alpha), (f"Bonferroni over {k} exposures", alpha / k)]:
        r = smallest_effect(lambda e: sim.power(e, a), target, 0.99)
        approx = next((e / 100 for e in range(1, 100) if corr_power(e / 100, n, a) >= target),
                      float("nan"))
        first = r if math.isnan(first) else first
        print(f"  {pct} power needs |rho| >= {r:.2f} ({rho_label(r)})   "
              f"[{name}, alpha {a:.3g}; closed form says {approx:.2f}]")
    print("  power at benchmark effects, unadjusted:")
    for r in RHO_BENCH:
        print(f"    rho = {r:.1f} ({rho_label(r)}): {sim.power(r, alpha):.2f}")
    for r in RHO_BENCH[:2]:
        print(f"  for {pct} power at rho = {r:.1f}: about "
              f"{n_needed(lambda m: corr_power(r, m, alpha), target)} subjects")
    return first


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=26, help="MSBladder patients with imaging (default 26)")
    ap.add_argument("--do-rate", type=float, default=0.65,
                    help="share with DO on UDS (default 0.65, an assumption)")
    ap.add_argument("--n-active", type=int, default=17, help="patients in the active arm (default 17)")
    ap.add_argument("--responder-rate", type=float, default=0.60,
                    help="share of the active arm that responds (default 0.60: 40%% non-responders "
                         "in the pilot)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--sims", type=int, default=4000, help="simulated studies per estimate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    print(f"Power analysis, {STUDY}: questions 3 to 5")
    print(f"two-sided alpha {args.alpha}, target power {args.power:.0%}, "
          f"{args.sims} simulated studies per estimate")
    n_do, n_no = split(args.n, args.do_rate)
    d3 = group_question(f"Q3. {OUTCOME} by detrusor overactivity (Mann-Whitney)",
                        ("DO", "no DO"), n_do, n_no, N_TESTS["q3"], "patients", args, rng)
    r4 = corr_question(f"Q4. {OUTCOME} vs NBSS total (Spearman)",
                       args.n, N_TESTS["q4"], args, rng)
    n_resp, n_non = split(args.n_active, args.responder_rate)
    d5 = group_question(f"Q5. baseline {OUTCOME}, responders vs non-responders in the active arm "
                        "(Mann-Whitney)", ("responders", "non-responders"), n_resp, n_non,
                        N_TESTS["q5"], "patients in the active arm", args, rng)

    pct = f"{args.power:.0%}"
    print(f"\nIn short, unadjusted alpha {args.alpha}:")
    print(f"  Q3 reaches {pct} only if DO and no-DO patients differ by d >= {d3:.2f} ({d_label(d3)}).")
    print(f"  Q4 reaches {pct} only if |rho| >= {r4:.2f} ({rho_label(r4)}).")
    print(f"  Q5 reaches {pct} only if responders and non-responders differ by d >= {d5:.2f} "
          f"({d_label(d5)}).")
    if min(d3, d5) > 0.5 and r4 > 0.3:
        print(f"  None of the three reaches {pct} for a medium effect (d = 0.5, rho = 0.3) at this n.")


if __name__ == "__main__":
    main()
