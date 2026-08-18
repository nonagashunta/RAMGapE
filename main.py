import argparse
import datetime
import os
import numpy as np
from scipy.stats import beta as beta_dist

import config
import utils
import visualizer


def parse_args():
    p = argparse.ArgumentParser(description="RAMGapE simulation matching the manuscript equations.")
    p.add_argument("--mode", choices=["confidence", "budget"], default=None,
                   help="confidence=RAMGapEc, budget=RAMGapEb")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def select_mode_interactively():
    print("=" * 48)
    print("Select RAMGapE mode")
    print("1: Fixed Confidence (RAMGapEc)")
    print("2: Fixed Budget     (RAMGapEb)")
    print("=" * 48)
    choice = input("Enter 1 or 2: ").strip()
    if choice == "1":
        return "FIXED_CONFIDENCE"
    if choice == "2":
        return "FIXED_BUDGET"
    raise SystemExit("Invalid choice.")


def initialize_two_pulls_each(rng, K):
    counts = np.full(K, 2, dtype=np.int64)
    means = np.zeros(K, dtype=float)
    sq_means = np.zeros(K, dtype=float)

    for i, (a, b) in enumerate(config.PARAM_LIST):
        x = beta_dist.rvs(a, b, size=2, random_state=rng)
        means[i] = float(np.mean(x))
        sq_means[i] = float(np.mean(x * x))

    return counts, means, sq_means


def compute_xi(means, sq_means):
    empirical_var = np.maximum(sq_means - means * means, 0.0)
    # Eq. in Section 2: xi_hat = alpha * (sigma_hat^2 - rho * mu_hat)
    return config.ALPHA * (empirical_var - config.RHO * means)


def sample_and_update(rng, arm, counts, means, sq_means):
    a, b = config.PARAM_LIST[arm]
    x = float(beta_dist.rvs(a, b, random_state=rng))

    n_old = int(counts[arm])
    n_new = n_old + 1
    counts[arm] = n_new
    means[arm] += (x - means[arm]) / n_new
    sq_means[arm] += (x * x - sq_means[arm]) / n_new


def current_state(counts, means, sq_means):
    xis = compute_xi(means, sq_means)
    pareto = utils.empirical_pareto_set(means, xis)
    bounds = [
        utils.calculate_confidence_bounds(counts[i], means[i], xis[i], len(means))
        for i in range(len(means))
    ]
    mt, pt, V = utils.choose_mt_pt(means, xis, bounds, pareto)
    return xis, pareto, bounds, mt, pt, V


def run_simulation(mode, seed, make_plots=True):
    config.MODE = mode
    # Keep alpha synchronized if user changed RHO in config.py.
    config.ALPHA = utils.alpha_from_rho(config.RHO)
    utils.validate_config()

    rng = np.random.default_rng(seed)
    K = config.N_DISTRIBUTIONS

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config.BASE_OUTPUT_DIR, f"{mode}_{stamp}")
    os.makedirs(output_dir, exist_ok=True)

    counts, means, sq_means = initialize_two_pulls_each(rng, K)

    print(f"Mode          : {mode}")
    print(f"rho, alpha    : {config.RHO}, {config.ALPHA}")
    print(f"epsilon       : {config.EPSILON}")
    print(f"seed          : {seed}")
    if mode == "FIXED_CONFIDENCE":
        print(f"delta         : {config.DELTA}")
    else:
        print(f"budget, a     : {config.TOTAL_BUDGET}, {config.A_CONSTANT}")
    print(f"output        : {output_dir}")

    last_plot_total = -1

    while True:
        total = int(np.sum(counts))
        xis, pareto, bounds, mt, pt, V = current_state(counts, means, sq_means)
        Vmax = float(np.max(V))

        # IMPORTANT: the two regimes differ ONLY in stopping rule.
        if mode == "FIXED_BUDGET":
            if total >= config.TOTAL_BUDGET:
                break
        else:
            if Vmax < config.EPSILON:
                break

        if total % config.LOG_EVERY == 0:
            print(
                f"total={total:,}  V={Vmax:.6g}  "
                f"m={mt+1} p={pt+1}  Pareto={[i+1 for i in pareto]}"
            )

        if make_plots and config.PLOT_EVERY > 0:
            bucket = total // config.PLOT_EVERY
            if bucket != last_plot_total and total >= config.PLOT_EVERY:
                visualizer.plot_status(
                    counts, means, xis, bounds, pareto, output_dir,
                    V=V, mt=mt, pt=pt, final=False,
                )
                last_plot_total = bucket

        arm = utils.choose_pull_arm(mt, pt, counts, K)
        sample_and_update(rng, arm, counts, means, sq_means)

    # Recompute AFTER the final update / at the exact stopping state.
    xis, pareto, bounds, mt, pt, V = current_state(counts, means, sq_means)
    total = int(np.sum(counts))
    Vmax = float(np.max(V))

    if make_plots:
        visualizer.plot_status(
            counts, means, xis, bounds, pareto, output_dir,
            V=V, mt=mt, pt=pt, final=True,
        )

    true_mu, true_xi = utils.beta_distribution_truth(config.PARAM_LIST, config.RHO)
    true_pareto = utils.empirical_pareto_set(true_mu, true_xi)

    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Mode: {mode}\n")
        f.write(f"Seed: {seed}\n")
        f.write(f"rho: {config.RHO}\n")
        f.write(f"alpha: {config.ALPHA}\n")
        f.write(f"epsilon: {config.EPSILON}\n")
        f.write(f"delta: {config.DELTA}\n")
        f.write(f"A_CONSTANT: {config.A_CONSTANT}\n")
        f.write(f"Total samples: {total}\n")
        f.write(f"V(t): {Vmax:.12g}\n")
        f.write(f"Counts per arm: {counts.tolist()}\n")
        f.write(f"Returned empirical Pareto arms (1-based): {[i+1 for i in pareto]}\n")
        f.write(f"True Pareto arms (1-based): {[i+1 for i in true_pareto]}\n")
        f.write("\nPer-arm estimates:\n")
        for i in range(K):
            f.write(
                f"arm {i+1}: n={counts[i]}, mu_hat={means[i]:.12g}, "
                f"xi_hat={xis[i]:.12g}, V_i={V[i]:.12g}\n"
            )

    print("\nFinished.")
    print(f"Total samples : {total:,}")
    print(f"V(t)          : {Vmax:.6g}")
    print(f"Returned set  : {[i+1 for i in pareto]}")
    print(f"True set      : {[i+1 for i in true_pareto]}")
    print(f"Summary       : {summary_path}")

    return {
        "counts": counts,
        "means": means,
        "xis": xis,
        "pareto": pareto,
        "V": V,
        "output_dir": output_dir,
    }


def main():
    args = parse_args()
    if args.mode == "confidence":
        mode = "FIXED_CONFIDENCE"
    elif args.mode == "budget":
        mode = "FIXED_BUDGET"
    else:
        mode = select_mode_interactively()

    run_simulation(mode, args.seed, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
