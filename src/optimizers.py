import time
import numpy as np


def _safe_eval(fn, x: np.ndarray) -> float:
  val = float(fn(x))
  return val if np.isfinite(val) else 1e12


def run_gd(
    fn,
    grad_fn,
    x0: np.ndarray,
    lr: float = 0.002,
    n_iter: int = 120,
) -> dict:
  """Gradient Descent (GD) estándar."""
  t0 = time.perf_counter()
  x = x0.copy().astype(float)
  path = [x.copy()]
  losses = [_safe_eval(fn, x)]
  grad_norms = [float(np.linalg.norm(grad_fn(x)))]

  for _ in range(n_iter):
    g = grad_fn(x)
    g = np.clip(g, -1e4, 1e4)
    x = np.clip(x - lr * g, -20.0, 20.0)
    path.append(x.copy())
    losses.append(_safe_eval(fn, x))
    grad_norms.append(float(np.linalg.norm(grad_fn(x))))

  return {
      "name": "Gradient Descent",
      "path": np.array(path, dtype=float),
      "losses": np.array(losses, dtype=float),
      "grad_norms": np.array(grad_norms, dtype=float),
      "runtime_ms": float((time.perf_counter() - t0) * 1000.0),
  }


def run_nesterov(
    fn,
    grad_fn,
    x0: np.ndarray,
    lr: float = 0.002,
    beta: float = 0.9,
    n_iter: int = 120,
) -> dict:
  """Nesterov Accelerated Gradient (NAG)."""
  t0 = time.perf_counter()
  x = x0.copy().astype(float)
  v = np.zeros_like(x)
  path = [x.copy()]
  losses = [_safe_eval(fn, x)]
  grad_norms = [float(np.linalg.norm(grad_fn(x)))]

  for _ in range(n_iter):
    lookahead = np.clip(x - beta * v, -20.0, 20.0)
    g = np.clip(grad_fn(lookahead), -1e4, 1e4)
    v = beta * v + lr * g
    x = np.clip(x - v, -20.0, 20.0)
    path.append(x.copy())
    losses.append(_safe_eval(fn, x))
    grad_norms.append(float(np.linalg.norm(grad_fn(x))))

  return {
      "name": "Nesterov Momentum",
      "path": np.array(path, dtype=float),
      "losses": np.array(losses, dtype=float),
      "grad_norms": np.array(grad_norms, dtype=float),
      "runtime_ms": float((time.perf_counter() - t0) * 1000.0),
  }


def run_adam(
    fn,
    grad_fn,
    x0: np.ndarray,
    lr: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    n_iter: int = 120,
) -> dict:
  """Adam (Adaptive Moment Estimation)."""
  t0 = time.perf_counter()
  x = x0.copy().astype(float)
  m = np.zeros_like(x)
  v = np.zeros_like(x)
  path = [x.copy()]
  losses = [_safe_eval(fn, x)]
  grad_norms = [float(np.linalg.norm(grad_fn(x)))]

  for t in range(1, n_iter + 1):
    g = np.clip(grad_fn(x), -1e4, 1e4)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g**2)
    m_hat = m / (1.0 - beta1**t)
    v_hat = v / (1.0 - beta2**t)
    x = np.clip(x - lr * m_hat / (np.sqrt(v_hat) + eps), -20.0, 20.0)
    path.append(x.copy())
    losses.append(_safe_eval(fn, x))
    grad_norms.append(float(np.linalg.norm(grad_fn(x))))

  return {
      "name": "Adam",
      "path": np.array(path, dtype=float),
      "losses": np.array(losses, dtype=float),
      "grad_norms": np.array(grad_norms, dtype=float),
      "runtime_ms": float((time.perf_counter() - t0) * 1000.0),
  }


def _armijo_line_search(
    fn,
    x: np.ndarray,
    f_val: float,
    g: np.ndarray,
    direction: np.ndarray,
    c1: float = 1e-4,
    rho: float = 0.5,
    max_steps: int = 20,
) -> float:
  """Búsqueda de línea Armijo backtracking."""
  alpha = 1.0
  dg = float(np.dot(g, direction))
  if dg >= 0.0:
    return 1e-3

  for _ in range(max_steps):
    x_new = x + alpha * direction
    if _safe_eval(fn, x_new) <= f_val + c1 * alpha * dg:
      return alpha
    alpha *= rho
  return alpha


def run_lbfgs(
    fn,
    grad_fn,
    x0: np.ndarray,
    memory: int = 6,
    n_iter: int = 120,
    tol: float = 1e-9,
) -> dict:
  """L-BFGS con recursión de dos bucles (two-loop recursion) y Armijo backtracking."""
  t0 = time.perf_counter()
  x = x0.copy().astype(float)
  g = grad_fn(x)
  f_val = _safe_eval(fn, x)

  path = [x.copy()]
  losses = [f_val]
  grad_norms = [float(np.linalg.norm(g))]

  s_list: list[np.ndarray] = []
  y_list: list[np.ndarray] = []
  rho_list: list[float] = []

  for _ in range(n_iter):
    if np.linalg.norm(g) < tol:
      path.append(x.copy())
      losses.append(f_val)
      grad_norms.append(float(np.linalg.norm(g)))
      continue

    # Two-loop recursion
    q = g.copy()
    k = len(s_list)
    alphas = np.zeros(k, dtype=float)
    for i in range(k - 1, -1, -1):
      alphas[i] = rho_list[i] * float(np.dot(s_list[i], q))
      q -= alphas[i] * y_list[i]

    if k > 0:
      sy = float(np.dot(s_list[-1], y_list[-1]))
      yy = float(np.dot(y_list[-1], y_list[-1]))
      gamma = sy / max(yy, 1e-12)
      r = gamma * q
    else:
      r = q.copy()

    for i in range(k):
      beta = rho_list[i] * float(np.dot(y_list[i], r))
      r += s_list[i] * (alphas[i] - beta)

    direction = -r
    if float(np.dot(direction, g)) >= 0.0:
      direction = -g
      s_list.clear()
      y_list.clear()
      rho_list.clear()

    step = _armijo_line_search(fn, x, f_val, g, direction)
    x_new = np.clip(x + step * direction, -20.0, 20.0)
    g_new = grad_fn(x_new)
    f_new = _safe_eval(fn, x_new)

    s = x_new - x
    y = g_new - g
    sy = float(np.dot(s, y))
    if sy > 1e-10:
      if len(s_list) >= memory:
        s_list.pop(0)
        y_list.pop(0)
        rho_list.pop(0)
      s_list.append(s)
      y_list.append(y)
      rho_list.append(1.0 / sy)

    x, g, f_val = x_new, g_new, f_new
    path.append(x.copy())
    losses.append(f_val)
    grad_norms.append(float(np.linalg.norm(g)))

  return {
      "name": f"L-BFGS (m={memory})",
      "path": np.array(path, dtype=float),
      "losses": np.array(losses, dtype=float),
      "grad_norms": np.array(grad_norms, dtype=float),
      "runtime_ms": float((time.perf_counter() - t0) * 1000.0),
  }
