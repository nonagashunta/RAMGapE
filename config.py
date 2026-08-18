import os

# ============================================================
# RAMGapE configuration
# ============================================================

# "FIXED_CONFIDENCE" or "FIXED_BUDGET".
# main.py also allows interactive selection unless --mode is given.
MODE = "FIXED_BUDGET"

# Common parameters
N_DISTRIBUTIONS = 10
RHO = 0.0
EPSILON = 0.01
DELTA = 0.05

# Paper: xi_i = alpha * (sigma_i^2 - rho * mu_i), alpha = 1/(3+rho)
ALPHA = 1.0 / (3.0 + RHO)

# Pattern 46 in Table 3 of the attached manuscript.
PARAM_LIST = [
    (0.1200, 0.0800), (13.5171, 9.8779), (3.8536, 3.0829),
    (0.8722, 0.7631), (0.2983, 0.2854), (1.8504, 1.9345),
    (0.5385, 0.6154), (0.1690, 0.2113), (0.3314, 0.4536),
    (0.9091, 1.3636),
]

# Fixed-budget parameters
TOTAL_BUDGET = 1_000_000  # includes the 2K initialization samples
A_CONSTANT = 0.5

# If True, use the theorem's maximal admissible a:
# a = ((n - 2K)/(16K)) * epsilon^2.
AUTO_A_FROM_THEOREM = False

# Reproducibility / output
SEED = 0
BASE_OUTPUT_DIR = "results"
LOG_EVERY = 10_000
PLOT_EVERY = 100_000

# Visualization
PLOT_TRUE_VALUES = True
AUTO_AXIS = True
