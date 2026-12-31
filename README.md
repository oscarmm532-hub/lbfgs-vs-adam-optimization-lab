# Numerical Optimization: L-BFGS vs. Adam, Nesterov & GD

A from-scratch **numerical optimization** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit**, contrasting **L-BFGS** (two-loop recursion + Armijo backtracking line search) against **Adam**, **Nesterov Accelerated Gradient (NAG)**, and **Gradient Descent (GD)** across non-convex and ill-conditioned 2D landscapes.

🚀 **Live Demo:** [Try the L-BFGS vs. Adam Optimization Lab Here](https://oscar-lbfgs-vs-adam.streamlit.app/)

## Modular Optimization Architecture
```mermaid
flowchart LR
    A["2D Objective Landscape<br/>f(x) • Exact Gradient ∇f(x)"] --> B["First-Order Methods<br/>GD • Nesterov • Adam"]
    A --> C["Quasi-Newton Engine<br/>L-BFGS Two-Loop (m)"]
    C --> D["Armijo Line Search<br/>Backtracking Step α"]
    B --> E["Convergence Diagnostics<br/>Loss • ‖∇f‖₂ • Trajectories"]
    D --> E
```

## Project Structure
* `src/optimizers.py` — Implements **Gradient Descent (`run_gd`)**, **Nesterov Momentum (`run_nesterov`)**, **Adam (`run_adam`)**, and **L-BFGS (`run_lbfgs`)** with limited-memory two-loop recursion and **Armijo backtracking line search**.
* `src/benchmarks.py` — Defines three 2D analytical test functions with exact gradients and known global optima (`Rosenbrock Valley`, `Ill-Conditioned Quadratic` with $\kappa=40$, and `Beale Function`), plus a log-contour grid evaluator.
* `app.py` — Interactive Streamlit workstation with controls for objective landscape, iterations, GD/Nesterov learning rate ($\eta$), Adam learning rate, L-BFGS memory size ($m$), and starting point ($x_0$), plotting optimization paths on log-contours, semilog loss/gradient-norm curves, and an accuracy summary table.
* `requirements.txt` — Lightweight project dependencies (`numpy`, `pandas`, `matplotlib`, `streamlit`).

## Key Technical Highlights
* **Curvature-Aware Convergence:** Contrasts first-order gradient methods against **L-BFGS** inverse-Hessian approximation to demonstrate rapid convergence along narrow curved valleys like Rosenbrock.
* **Two-Loop Recursion & Armijo Stability:** Computes descent directions in $O(m \cdot d)$ memory without forming explicit $d \times d$ Hessian matrices, safeguarded by curvature checks ($s^\top y > 10^{-10}$) and Armijo backtracking.
* **Unified Quantitative Benchmarking:** Compares final objective value, gradient norm $\| \nabla f(x) \|_2$, Euclidean distance to the global optimum, and execution time in milliseconds.
<img width="944" height="390" alt="image" src="https://github.com/user-attachments/assets/73c40e46-19d2-44eb-9bb1-98204e4ad92d" />
