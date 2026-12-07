import pandas as pd
df = pd.read_csv("results/consistency_sim.csv")
pd.set_option("display.width", 250)
for eps in (1.0, 4.0):
    sub = df[(df.alloc == "A") & (df.eps == eps)]
    for metric in ("zero_rate", "mae_p", "pi_1x", "rmse_count"):
        t = sub.pivot_table(index="scenario", columns="estimator", values=metric)
        print(f"\n== v1 (d=4 placeholder, superseded) A eps={eps:g}: {metric} ==")
        print(t.round(3).to_string())
th = pd.read_csv("results/consistency_sim_theory.csv")
print("\nmax |heuristic - quadrature| =", round((th.heuristic - th.exact).abs().max(), 4),
      " max |MC - quadrature| =", round((th.mc - th.exact).abs().max(), 4))
