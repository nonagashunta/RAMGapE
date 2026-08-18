import os
import numpy as np
import matplotlib.pyplot as plt
import config
import utils


def plot_status(sample_counts, means, xis, bounds, pareto_set, output_dir,
                V=None, mt=None, pt=None, final=False):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$\xi=\frac{\sigma^2-\rho\mu}{3+\rho}$")

    P = set(pareto_set)
    for i in range(len(means)):
        muL, muU, xiL, xiU = bounds[i]
        xerr = np.array([[means[i] - muL], [muU - means[i]]])
        yerr = np.array([[xis[i] - xiL], [xiU - xis[i]]])
        color = "red" if i in P else "blue"
        ax.errorbar(
            means[i], xis[i], xerr=xerr, yerr=yerr,
            fmt="o", ms=3.5, capsize=3, color=color, ecolor=color,
            alpha=0.9,
        )
        ax.annotate(str(i + 1), (means[i], xis[i]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7)

    if config.PLOT_TRUE_VALUES:
        true_mu, true_xi = utils.beta_distribution_truth(config.PARAM_LIST, config.RHO)
        ax.scatter(true_mu, true_xi, marker="*", s=55, facecolors="none",
                   edgecolors="black", linewidths=0.8, label="true values")

    if mt is not None:
        ax.scatter([means[mt]], [xis[mt]], marker="s", s=75, facecolors="none",
                   edgecolors="black", linewidths=1.2, label=r"$m_t$")
    if pt is not None:
        ax.scatter([means[pt]], [xis[pt]], marker="D", s=55, facecolors="none",
                   edgecolors="black", linewidths=1.2, label=r"$p_t$")

    total = int(np.sum(sample_counts))
    vmax = None if V is None else float(np.max(V))
    title = f"RAMGapE | total={total} | Pareto={sorted(i+1 for i in P)}"
    if vmax is not None:
        title += f" | V={vmax:.5g}"
    ax.set_title(title, fontsize=10)

    if config.AUTO_AXIS:
        all_x = list(means)
        all_y = list(xis)
        if config.PLOT_TRUE_VALUES:
            all_x += list(true_mu)
            all_y += list(true_xi)
        xr = max(all_x) - min(all_x)
        yr = max(all_y) - min(all_y)
        xpad = max(0.03, 0.15 * xr)
        ypad = max(0.01, 0.15 * yr)
        ax.set_xlim(min(all_x) - xpad, max(all_x) + xpad)
        ax.set_ylim(min(all_y) - ypad, max(all_y) + ypad)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        # remove duplicate labels
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys(), fontsize=8, loc="best")

    os.makedirs(output_dir, exist_ok=True)
    suffix = "_final" if final else ""
    path = os.path.join(output_dir, f"sampling_{total}{suffix}.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
