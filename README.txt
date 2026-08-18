RAMGapE complete corrected implementation

Run from this directory:
  python main.py --mode confidence
  python main.py --mode budget

Main corrections versus the uploaded implementation:
1. Uses xi = (variance - rho*mean)/(3+rho), as in the manuscript.
2. Uses identical beta half-widths for mu and xi (Eq. 8-9).
3. Implements V_i(t), m_t, and p_t directly from Eq. 4, 6, and 7.
4. Does not discard negative V_i values.
5. Fixed-confidence stopping is exactly max_i V_i(t) < epsilon.
6. Fixed-budget never terminates early because a candidate list is empty;
   it runs until TOTAL_BUDGET (including 2K initialization pulls).
7. PullArm compares beta_m and beta_p explicitly.
8. Final bounds/state are recomputed exactly at termination.
9. Includes reproducible RNG seed and analytic true Pareto-set diagnostics.
