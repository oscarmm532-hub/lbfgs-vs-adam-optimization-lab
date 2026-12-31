import numpy as np


def get_benchmark_config(name: str) -> dict:
  """Devuelve función objetivo 2D, gradiente exacto, óptimo global y dominio."""
  if name == "Ill-Conditioned Quadratic":
    # Número de condición κ = 40
    a, b = 1.0, 40.0

    def fn(x: np.ndarray) -> float:
      return float(0.5 * (a * x[0] ** 2 + b * x[1] ** 2))

    def grad(x: np.ndarray) -> np.ndarray:
      return np.array([a * x[0], b * x[1]], dtype=float)

    opt = np.array([0.0, 0.0], dtype=float)
    bounds = (-4.0, 4.0, -2.5, 2.5)
    start = np.array([-3.2, 1.8], dtype=float)
    default_lr = 0.035

  elif name == "Beale Function":
    def fn(x: np.ndarray) -> float:
      u, v = x[0], x[1]
      t1 = 1.5 - u + u * v
      t2 = 2.25 - u + u * v**2
      t3 = 2.625 - u + u * v**3
      return float(t1**2 + t2**2 + t3**2)

    def grad(x: np.ndarray) -> np.ndarray:
      u, v = x[0], x[1]
      t1 = 1.5 - u + u * v
      t2 = 2.25 - u + u * v**2
      t3 = 2.625 - u + u * v**3
      du = 2.0 * (t1 * (v - 1.0) + t2 * (v**2 - 1.0) + t3 * (v**3 - 1.0))
      dv = 2.0 * (t1 * u + t2 * (2.0 * u * v) + t3 * (3.0 * u * v**2))
      return np.array([du, dv], dtype=float)

    opt = np.array([3.0, 0.5], dtype=float)
    bounds = (-1.5, 4.5, -1.5, 2.5)
    start = np.array([-0.8, 1.5], dtype=float)
    default_lr = 0.008

  else:  # "Rosenbrock Valley"
    def fn(x: np.ndarray) -> float:
      u, v = x[0], x[1]
      return float((1.0 - u) ** 2 + 100.0 * (v - u**2) ** 2)

    def grad(x: np.ndarray) -> np.ndarray:
      u, v = x[0], x[1]
      du = -2.0 * (1.0 - u) - 400.0 * u * (v - u**2)
      dv = 200.0 * (v - u**2)
      return np.array([du, dv], dtype=float)

    opt = np.array([1.0, 1.0], dtype=float)
    bounds = (-2.0, 2.0, -1.0, 3.0)
    start = np.array([-1.4, 1.2], dtype=float)
    default_lr = 0.0015

  return {
      "name": name,
      "fn": fn,
      "grad": grad,
      "opt": opt,
      "bounds": bounds,
      "start": start,
      "default_lr": default_lr,
  }


def evaluate_log_contour(fn, bounds: tuple[float, float, float, float], res: int = 110):
  """Evalúa log10(f(x) + eps) en una malla 2D para graficar curvas de nivel."""
  xmin, xmax, ymin, ymax = bounds
  xs = np.linspace(xmin, xmax, res)
  ys = np.linspace(ymin, ymax, res)
  X, Y = np.meshgrid(xs, ys)
  Z = np.zeros_like(X, dtype=float)
  for i in range(res):
    for j in range(res):
      Z[i, j] = fn(np.array([X[i, j], Y[i, j]], dtype=float))
  return X, Y, np.log10(np.maximum(Z, 1e-10) + 1e-6)
