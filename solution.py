"""Численные функции для лабораторной работы по матанализу, вариант 4."""
from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np
from numba import njit

ArrayFn2 = Callable[[np.ndarray, np.ndarray], np.ndarray]
ArrayFn3 = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def midpoint_2d(f: ArrayFn2, x0: float, x1: float,
                y0: float, y1: float, n: int) -> float:
    """Составная формула средних прямоугольников на прямоугольнике."""
    if n <= 0 or x1 <= x0 or y1 <= y0:
        raise ValueError("Требуются n > 0 и возрастающие границы интегрирования")
    hx, hy = (x1 - x0) / n, (y1 - y0) / n
    x = x0 + (np.arange(n) + 0.5) * hx
    y = y0 + (np.arange(n) + 0.5) * hy
    X, Y = np.meshgrid(x, y, indexing="ij")
    return float(hx * hy * np.sum(f(X, Y)))


def trapezoid_2d(f: ArrayFn2, x0: float, x1: float,
                 y0: float, y1: float, n: int) -> float:
    """Составная двумерная формула трапеций с весами узлов."""
    if n <= 0 or x1 <= x0 or y1 <= y0:
        raise ValueError("Требуются n > 0 и возрастающие границы интегрирования")
    hx, hy = (x1 - x0) / n, (y1 - y0) / n
    x = np.linspace(x0, x1, n + 1)
    y = np.linspace(y0, y1, n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    wx = np.ones(n + 1)
    wy = np.ones(n + 1)
    wx[[0, -1]] = 0.5
    wy[[0, -1]] = 0.5
    return float(hx * hy * np.sum(f(X, Y) * wx[:, None] * wy[None, :]))


def midpoint_3d(f: ArrayFn3, bounds: tuple[tuple[float, float], ...], n: int) -> float:
    """Составная формула средних прямоугольников в трёх измерениях."""
    if len(bounds) != 3 or n <= 0:
        raise ValueError("Нужно передать три интервала и n > 0")
    axes, steps = [], []
    for lo, hi in bounds:
        if hi <= lo:
            raise ValueError("Верхняя граница должна быть больше нижней")
        h = (hi - lo) / n
        steps.append(h)
        axes.append(lo + (np.arange(n) + 0.5) * h)
    U, V, W = np.meshgrid(*axes, indexing="ij")
    return float(np.prod(steps) * np.sum(f(U, V, W)))


# Подынтегральные функции разделов 1 и 2.
def f_square(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return x**2 + x*y + y**2


def f_triangle_transformed(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    x = 3.0 * xi
    y = (1.0 - xi) * eta
    jac = 3.0 * (1.0 - xi)
    return (x + y) * jac


def f_rotated(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    return u**2 + v**2 + w**2


def f_cylinder(r: np.ndarray, theta: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (1.0 + r**2 + z) * r


def f_cylinder_volume(r: np.ndarray, theta: np.ndarray, z: np.ndarray) -> np.ndarray:
    return r


def f_sphere(r: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return r**4 * np.cos(phi)**2 * np.sin(phi)


def f_sphere_volume(r: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return r**2 * np.sin(phi)


# Модель динамической системы.
def equilibrium(lam: float, mu: float, u_target: float) -> tuple[float, float]:
    if lam <= 0 or mu <= 0 or not (0 < u_target < 1):
        raise ValueError("Нужны lambda > 0, mu > 0 и 0 < u_target < 1")
    q_eq = u_target / (1.0 - u_target)
    c_eq = lam / (mu * u_target)
    return q_eq, c_eq


def jacobian(lam: float, mu: float, u_target: float, k: float) -> np.ndarray:
    A = lam * (1.0 - u_target)**2 / u_target
    return np.array([[-A, -mu * u_target],
                     [k * A / (mu * u_target), 0.0]], dtype=float)


def finite_difference(f: Callable[[np.ndarray], float], x: np.ndarray,
                       i: int, h: float, central: bool = True) -> float:
    """Частная производная: центральная или односторонняя разность."""
    if h <= 0 or not (0 <= i < len(x)):
        raise ValueError("Недопустимый шаг или индекс координаты")
    e = np.zeros_like(x, dtype=float)
    e[i] = h
    if central:
        return float((f(x + e) - f(x - e)) / (2.0 * h))
    return float((f(x + e) - f(x)) / h)


def delay_function(x: np.ndarray, mu: float) -> float:
    lam, c = float(x[0]), float(x[1])
    slack = mu * c - lam
    if slack <= 0:
        return math.inf
    return 1.0 / slack


def euler_simulation(lam: float, mu: float, u_target: float, k: float,
                     q0: float, c0: float, dt: float,
                     t_end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Метод Эйлера для модели q,c. Возвращает t,q,c."""
    if dt <= 0 or t_end <= 0 or q0 < 0 or c0 <= 0:
        raise ValueError("Некорректные начальные условия или шаг")
    n = int(math.floor(t_end / dt))
    t = np.arange(n + 1, dtype=float) * dt
    q = np.empty(n + 1, dtype=float)
    c = np.empty(n + 1, dtype=float)
    q[0], c[0] = q0, c0
    for j in range(n):
        u = q[j] / (1.0 + q[j])
        q[j + 1] = q[j] + dt * (lam - mu * c[j] * u)
        c[j + 1] = c[j] + dt * k * c[j] * (u / u_target - 1.0)
        if not (math.isfinite(q[j + 1]) and math.isfinite(c[j + 1])):
            raise FloatingPointError("Траектория стала нечисловой")
    return t, q, c


def resource_cost(c1: float, c2: float, lam: float, mu1: float,
                  mu2: float, a: float, b: float) -> float:
    s1, s2 = mu1 * c1 - lam, mu2 * c2 - lam
    if s1 <= 0 or s2 <= 0:
        return math.inf
    return a * (c1 + c2) + b * lam * (1.0 / s1 + 1.0 / s2)


def resource_cost_gradient(c1: float, c2: float, lam: float,
                           mu1: float, mu2: float,
                           a: float, b: float) -> np.ndarray:
    s1, s2 = mu1 * c1 - lam, mu2 * c2 - lam
    if s1 <= 0 or s2 <= 0:
        raise ValueError("Точка вне допустимой области")
    return np.array([a - b * lam * mu1 / s1**2,
                     a - b * lam * mu2 / s2**2], dtype=float)


def gradient_descent_resources(start: Iterable[float], lam: float,
                                mu1: float, mu2: float, a: float, b: float,
                                eta0: float, decreasing: bool,
                                tol: float = 1e-8, max_iter: int = 10000,
                                eps: float = 1e-4) -> dict:
    """Градиентный спуск с численным градиентом и контролем допустимости."""
    x = np.asarray(tuple(start), dtype=float)
    if x.shape != (2,) or eta0 <= 0:
        raise ValueError("Начальная точка должна содержать два значения")
    if mu1*x[0] <= lam or mu2*x[1] <= lam:
        raise ValueError("Начальная точка не удовлетворяет условиям mu_i*c_i > lambda")
    path = [x.copy()]

    def obj(y: np.ndarray) -> float:
        return resource_cost(y[0], y[1], lam, mu1, mu2, a, b)

    for j in range(max_iter):
        g = np.array([
            finite_difference(obj, x, 0, eps, True),
            finite_difference(obj, x, 1, eps, True),
        ])
        eta = eta0 / (1.0 + 0.01*j) if decreasing else eta0
        step = -eta * g
        scale = 1.0
        old_value = obj(x)
        while scale > 1e-8:
            trial = x + scale * step
            if mu1*trial[0] > lam and mu2*trial[1] > lam and obj(trial) <= old_value:
                break
            scale *= 0.5
        if scale <= 1e-8:
            break
        x = trial
        path.append(x.copy())
        if np.linalg.norm(scale * step) < tol:
            break
    return {"point": x, "iterations": len(path)-1,
            "value": obj(x), "path": np.asarray(path)}


# Компилируемое ядро симуляции с задержкой реакции в уравнении регулятора.
@njit
def _delayed_cost_core(u_target: float, k: float, mu: float, lam0: float,
                        a: float, b: float, dt: float, t_sim: float,
                        tau: float, q0: float, c0: float,
                        u_history: float) -> float:
    n = int(round(t_sim / dt))
    m = int(round(tau / dt))
    size = m + 1
    history = np.empty(size, dtype=np.float64)
    for j in range(size):
        history[j] = u_history
    q, c = q0, c0
    L0 = a*c + b*q
    integral_sum = 0.5 * L0

    for j in range(n):
        t = j * dt
        traffic = lam0 * (1.0 + 0.2 * math.sin(2.0 * math.pi * t / t_sim))
        if t >= 0.5*t_sim and t <= 0.5*t_sim + 600.0:
            traffic += 0.5 * lam0

        u_now = q / (1.0 + q)
        history[j % size] = u_now
        if j >= m:
            u_delay = history[(j - m) % size]
        else:
            u_delay = u_history

        q_new = q + dt * (traffic - mu*c*u_now)
        c_new = c + dt * k*c * (u_delay/u_target - 1.0)
        q, c = q_new, c_new

        if (not math.isfinite(q) or not math.isfinite(c) or
                q < 0.0 or c <= 0.0 or q > 1.0e8 or c > 1.0e8):
            return 1.0e99

        load_cost = a*c + b*q
        if j < n - 1:
            integral_sum += load_cost
        else:
            integral_sum += 0.5 * load_cost

    return dt * integral_sum / t_sim


def realistic_average_cost(u_target: float, k: float, *, mu: float = 120.0,
                           lam0: float = 1000.0, a: float = 1.0, b: float = 3.0,
                           dt: float = 0.003, t_sim: float = 86400.0,
                           tau: float = 0.003, q0: float | None = None,
                           c0: float | None = None,
                           u_history: float = 0.625) -> float:
    """Средние затраты за сутки; начальные данные фиксируются между прогонами."""
    if not (0.0 < u_target < 1.0 and k > 0 and dt > 0 and tau >= 0):
        return math.inf
    if q0 is None:
        q0 = u_history / (1.0 - u_history)
    if c0 is None:
        c0 = lam0 / (mu * u_history)
    if abs(tau/dt - round(tau/dt)) > 1e-9:
        raise ValueError("Для целочисленного запаздывания tau должно быть кратно dt")
    return float(_delayed_cost_core(u_target, k, mu, lam0, a, b, dt,
                                    t_sim, tau, q0, c0, u_history))


@njit
def _delayed_trajectory(u_target: float, k: float, mu: float, lam0: float,
                         a: float, b: float, dt: float, t_sim: float,
                         tau: float, q0: float, c0: float,
                         u_history: float, sample_every: int):
    n = int(round(t_sim / dt))
    m = int(round(tau / dt))
    size = m + 1
    history = np.empty(size, dtype=np.float64)
    for j in range(size):
        history[j] = u_history
    count = n // sample_every + 1
    ts = np.empty(count, dtype=np.float64)
    qs = np.empty(count, dtype=np.float64)
    cs = np.empty(count, dtype=np.float64)
    ts[0], qs[0], cs[0] = 0.0, q0, c0
    q, c = q0, c0
    out = 1
    for j in range(n):
        t = j*dt
        traffic = lam0*(1.0 + 0.2*math.sin(2.0*math.pi*t/t_sim))
        if t >= 0.5*t_sim and t <= 0.5*t_sim + 600.0:
            traffic += 0.5*lam0
        u_now = q/(1.0+q)
        history[j % size] = u_now
        if j >= m:
            u_delay = history[(j-m) % size]
        else:
            u_delay = u_history
        qn = q + dt*(traffic-mu*c*u_now)
        cn = c + dt*k*c*(u_delay/u_target-1.0)
        q, c = qn, cn
        if (not math.isfinite(q) or not math.isfinite(c) or
                q < 0.0 or c <= 0.0 or q > 1.0e8 or c > 1.0e8):
            return ts[:out], qs[:out], cs[:out], False
        if (j+1) % sample_every == 0:
            ts[out] = (j+1)*dt
            qs[out] = q
            cs[out] = c
            out += 1
    return ts[:out], qs[:out], cs[:out], True


def realistic_trajectory(u_target: float, k: float, *, mu: float = 120.0,
                          lam0: float = 1000.0, a: float = 1.0, b: float = 3.0,
                          dt: float = 0.003, t_sim: float = 86400.0,
                          tau: float = 0.003, q0: float | None = None,
                          c0: float | None = None, u_history: float = 0.625,
                          sample_every: int = 100000):
    if q0 is None:
        q0 = u_history/(1.0-u_history)
    if c0 is None:
        c0 = lam0/(mu*u_history)
    if sample_every <= 0 or abs(tau/dt-round(tau/dt)) > 1e-9:
        raise ValueError("Некорректный шаг сохранения или отношение tau/dt")
    return _delayed_trajectory(u_target,k,mu,lam0,a,b,dt,t_sim,tau,
                               q0,c0,u_history,sample_every)
