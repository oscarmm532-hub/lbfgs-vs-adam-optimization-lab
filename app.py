import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from benchmarks import evaluate_log_contour, get_benchmark_config
from optimizers import run_adam, run_gd, run_lbfgs, run_nesterov

st.set_page_config(
    page_title="L-BFGS vs. Adam Optimization Lab",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Numerical Optimization: L-BFGS vs. Adam, Nesterov & GD")
st.markdown(
    "From-scratch benchmark built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and"
    " **Streamlit**, contrasting **L-BFGS** (two-loop recursion + Armijo line search) against"
    " **Adam**, **Nesterov Momentum**, and **Gradient Descent** on non-convex and ill-conditioned"
    " 2D landscapes."
)

with st.sidebar:
  st.header("Optimizer Controls")
  bench_name = st.selectbox(
      "Objective Landscape",
      ["Rosenbrock Valley", "Ill-Conditioned Quadratic", "Beale Function"],
      index=0,
  )
  cfg = get_benchmark_config(bench_name)

  n_iter = st.slider("Iterations", 30, 250, 120, 10)
  gd_lr = st.number_input("GD / Nesterov Learning Rate (η)", 0.0002, 0.20, float(cfg["default_lr"]), format="%.4f")
  adam_lr = st.slider("Adam Learning Rate (η)", 0.01, 0.30, 0.08, 0.01)
  lbfgs_m = st.slider("L-BFGS Memory Size (m)", 2, 15, 6, 1)
  x0_x = st.slider("Start x₁", float(cfg["bounds"][0]), float(cfg["bounds"][1]), float(cfg["start"][0]), 0.1)
  x0_y = st.slider("Start x₂", float(cfg["bounds"][2]), float(cfg["bounds"][3]), float(cfg["start"][1]), 0.1)

x0 = np.array([x0_x, x0_y], dtype=float)
res_gd = run_gd(cfg["fn"], cfg["grad"], x0, lr=gd_lr, n_iter=n_iter)
res_nag = run_nesterov(cfg["fn"], cfg["grad"], x0, lr=gd_lr, beta=0.9, n_iter=n_iter)
res_adam = run_adam(cfg["fn"], cfg["grad"], x0, lr=adam_lr, n_iter=n_iter)
res_lbfgs = run_lbfgs(cfg["fn"], cfg["grad"], x0, memory=lbfgs_m, n_iter=n_iter)

all_results = [
    (res_gd, "#64748b", ":"),
    (res_nag, "#f59e0b", "--"),
    (res_adam, "#dc2626", "-."),
    (res_lbfgs, "#2563eb", "-"),
]

m1, m2, m3, m4 = st.columns(4)
m1.metric("GD Final Loss", f"{res_gd['losses'][-1]:.2e}")
m2.metric("Nesterov Final Loss", f"{res_nag['losses'][-1]:.2e}")
m3.metric("Adam Final Loss", f"{res_adam['losses'][-1]:.2e}")
m4.metric("L-BFGS Final Loss", f"{res_lbfgs['losses'][-1]:.2e}")

col_map, col_conv = st.columns([1.18, 1.0])

with col_map:
  st.subheader("1. Optimization Trajectories on Log-Contours")
  X, Y, Z = evaluate_log_contour(cfg["fn"], cfg["bounds"])
  fig1, ax1 = plt.subplots(figsize=(6.5, 4.7), dpi=120)
  ax1.contourf(X, Y, Z, levels=22, cmap="Blues_r", alpha=0.55)
  ax1.contour(X, Y, Z, levels=14, colors="#1e293b", linewidths=0.45, alpha=0.45)

  for res, color, ls in all_results:
    p = res["path"]
    ax1.plot(p[:, 0], p[:, 1], color=color, linestyle=ls, linewidth=2.0, label=res["name"])

  ax1.scatter([x0[0]], [x0[1]], color="#111827", s=75, zorder=6, label="Start x₀")
  ax1.scatter([cfg["opt"][0]], [cfg["opt"][1]], color="#10b981", marker="*", s=180, zorder=7, label="Global Optimum")
  ax1.set_xlim(cfg["bounds"][0], cfg["bounds"][1])
  ax1.set_ylim(cfg["bounds"][2], cfg["bounds"][3])
  ax1.set_xlabel("x₁")
  ax1.set_ylabel("x₂")
  ax1.set_title(f"{bench_name} — Trajectory Comparison", fontsize=10.0, fontweight="bold")
  ax1.legend(fontsize=7.3, loc="upper right", ncol=2)
  ax1.grid(True, linestyle="--", alpha=0.25)
  fig1.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_conv:
  st.subheader("2. Loss & Gradient Norm Convergence (Log Scale)")
  fig2, (ax_l, ax_g) = plt.subplots(2, 1, figsize=(5.8, 4.7), dpi=120, sharex=True)
  iters = np.arange(0, n_iter + 1)

  for res, color, ls in all_results:
    ax_l.semilogy(iters, np.maximum(res["losses"], 1e-12), color=color, linestyle=ls, linewidth=1.9, label=res["name"])
    ax_g.semilogy(iters, np.maximum(res["grad_norms"], 1e-12), color=color, linestyle=ls, linewidth=1.9, label=res["name"])

  ax_l.set_ylabel("Objective f(x)")
  ax_l.legend(fontsize=7.2, loc="upper right", ncol=2)
  ax_l.grid(True, which="both", linestyle="--", alpha=0.3)

  ax_g.set_xlabel("Iteration")
  ax_g.set_ylabel("‖∇f(x)‖₂")
  ax_g.grid(True, which="both", linestyle="--", alpha=0.3)

  fig2.subplots_adjust(left=0.15, right=0.97, top=0.93, bottom=0.12, hspace=0.18)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Final Accuracy & Cost Summary")
rows = []
for res, _, _ in all_results:
  dist = float(np.linalg.norm(res["path"][-1] - cfg["opt"]))
  rows.append({
      "Optimizer": res["name"],
      "Final (x₁, x₂)": f"({res['path'][-1, 0]:.4f}, {res['path'][-1, 1]:.4f})",
      "Final f(x)": f"{res['losses'][-1]:.2e}",
      "Final ‖∇f‖₂": f"{res['grad_norms'][-1]:.2e}",
      "Dist. to Optimum": f"{dist:.2e}",
      "Runtime (ms)": round(res["runtime_ms"], 2),
  })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
