import numpy as np
import config


def alpha_from_rho(rho: float) -> float:
    return 1.0 / (3.0 + float(rho))


def beta_width(n: int, n_dist: int, mode=None) -> float:
    """Eq. (9) confidence half-width beta_i(t).

    Since xi = (sigma^2-rho*mu)/(3+rho), the SAME beta is used for
    both mu and xi, exactly as in Eq. (8) of the manuscript.
    """
    if n < 2:
        return np.inf

    mode = config.MODE if mode is None else mode

    if mode == "FIXED_CONFIDENCE":
        log2n = np.log2(float(n))
        inside = 8.0 * n_dist * (log2n ** 2) / float(config.DELTA)
        return float(np.sqrt((4.0 / n) * np.log(inside)))

    if mode == "FIXED_BUDGET":
        if config.A_CONSTANT <= 0:
            raise ValueError("A_CONSTANT must be positive in fixed-budget mode.")
        return float(np.sqrt(float(config.A_CONSTANT) / n))

    raise ValueError(f"Unknown MODE: {mode}")


def calculate_confidence_bounds(n, mean, xi, n_dist):
    """Return (mu_L, mu_U, xi_L, xi_U) from Eq. (8)."""
    b = beta_width(int(n), int(n_dist))
    return mean - b, mean + b, xi - b, xi + b


def empirical_pareto_set(means, xis):
    """Dhat_t^+ under strict empirical dominance.

    j strictly dominates i iff mu_j > mu_i AND xi_j < xi_i.
    """
    means = np.asarray(means, dtype=float)
    xis = np.asarray(xis, dtype=float)
    K = len(means)
    pareto = []
    for i in range(K):
        dominated = any(
            (j != i) and (means[j] > means[i]) and (xis[j] < xis[i])
            for j in range(K)
        )
        if not dominated:
            pareto.append(i)
    return pareto


def empirical_dominators(i, pareto_set, means, xis):
    """Pareto arms j that empirically strictly dominate i."""
    return [
        j for j in pareto_set
        if (means[j] > means[i]) and (xis[j] < xis[i])
    ]


def compute_v_values(means, xis, bounds, pareto_set):
    """Compute V_i(t) exactly from Eq. (4).

    bounds[i] = (mu_L_i, mu_U_i, xi_L_i, xi_U_i)
    Returns:
      V: np.ndarray shape (K,)
      partner: comparison arm realizing Eq. (7) for each i
    """
    means = np.asarray(means, dtype=float)
    xis = np.asarray(xis, dtype=float)
    K = len(means)
    P = set(pareto_set)

    V = np.empty(K, dtype=float)
    partner = np.full(K, -1, dtype=int)

    for i in range(K):
        muLi, muUi, xiLi, xiUi = bounds[i]

        if i in P:
            # Eq. (4), first case:
            # max_{j != i} min(mu_U_j - mu_L_i, xi_U_i - xi_L_j)
            vals = []
            for j in range(K):
                if j == i:
                    continue
                muLj, muUj, xiLj, xiUj = bounds[j]
                val = min(muUj - muLi, xiUi - xiLj)
                vals.append((val, j))
            if not vals:
                V[i] = -np.inf
            else:
                V[i], partner[i] = max(vals, key=lambda x: x[0])
        else:
            # Eq. (4), second case. The minimization is restricted to
            # empirical Pareto arms that empirically dominate i.
            doms = empirical_dominators(i, pareto_set, means, xis)
            if not doms:
                # Mathematically this should not happen for a non-Pareto arm:
                # following a finite dominance chain reaches a Pareto dominator.
                raise RuntimeError(
                    f"Arm {i} is non-Pareto but no Pareto dominator was found."
                )
            vals = []
            for j in doms:
                muLj, muUj, xiLj, xiUj = bounds[j]
                val = max(muUi - muLj, xiUj - xiLi)
                vals.append((val, j))
            V[i], partner[i] = min(vals, key=lambda x: x[0])

    return V, partner


def choose_mt_pt(means, xis, bounds, pareto_set):
    """Eq. (6)-(7): mt = argmax_i V_i(t), pt = corresponding comparator."""
    V, partner = compute_v_values(means, xis, bounds, pareto_set)
    mt = int(np.argmax(V))
    pt = int(partner[mt])
    if pt < 0:
        raise RuntimeError("Could not determine p_t.")
    return mt, pt, V


def choose_pull_arm(mt, pt, sample_counts, n_dist):
    """Algorithm 1: argmax beta among {mt, pt}.

    For Eq. (9), beta is monotonically decreasing in pull count in the
    relevant range, so this is ordinarily the less-sampled of mt and pt.
    We compare beta explicitly to match the pseudocode.
    """
    b_m = beta_width(int(sample_counts[mt]), n_dist)
    b_p = beta_width(int(sample_counts[pt]), n_dist)
    if b_m > b_p:
        return mt
    if b_p > b_m:
        return pt
    # deterministic tie-break
    return min(mt, pt)


def should_stop_fixed_confidence(V):
    """Algorithm 2 stopping rule: V(t)=max_i V_i(t) < epsilon."""
    return float(np.max(V)) < float(config.EPSILON)


def beta_distribution_truth(param_list, rho):
    """Analytic true (mu, xi) for Beta(a,b) arms."""
    mus, xis = [], []
    alpha = alpha_from_rho(rho)
    for a, b in param_list:
        mu = a / (a + b)
        var = a * b / (((a + b) ** 2) * (a + b + 1.0))
        xi = alpha * (var - rho * mu)
        mus.append(mu)
        xis.append(xi)
    return np.asarray(mus), np.asarray(xis)


def validate_config():
    K = int(config.N_DISTRIBUTIONS)
    if K != len(config.PARAM_LIST):
        raise ValueError("N_DISTRIBUTIONS must equal len(PARAM_LIST).")
    if config.RHO < 0:
        raise ValueError("RHO must be >= 0.")
    if not (0 < config.DELTA < 1):
        raise ValueError("DELTA must be in (0,1).")
    if config.EPSILON < 0:
        raise ValueError("EPSILON must be >= 0.")
    if config.TOTAL_BUDGET < 2 * K:
        raise ValueError("TOTAL_BUDGET must be at least 2K.")

    expected_alpha = alpha_from_rho(config.RHO)
    if not np.isclose(config.ALPHA, expected_alpha):
        raise ValueError(
            f"ALPHA must be 1/(3+RHO)={expected_alpha}, got {config.ALPHA}."
        )

    if config.MODE == "FIXED_BUDGET":
        a_max = ((config.TOTAL_BUDGET - 2 * K) / (16.0 * K)) * (config.EPSILON ** 2)
        if config.AUTO_A_FROM_THEOREM:
            config.A_CONSTANT = a_max
        elif config.EPSILON > 0 and config.A_CONSTANT > a_max:
            print(
                "WARNING: A_CONSTANT exceeds the sufficient range in Theorem 2: "
                f"a <= {a_max:.6g}. Current a={config.A_CONSTANT:.6g}."
            )
