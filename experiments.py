"""Эксперименты и графики для лабораторной работы, вариант 4.
Запуск из папки проекта: python experiments.py
"""
from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
from numba import njit, __version__ as numba_version
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from solution import (
    midpoint_2d, trapezoid_2d, midpoint_3d,
    f_square, f_triangle_transformed, f_rotated,
    f_cylinder, f_cylinder_volume, f_sphere, f_sphere_volume,
    equilibrium, jacobian, finite_difference, delay_function,
    euler_simulation, resource_cost, resource_cost_gradient,
    realistic_average_cost, realistic_trajectory,
)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# Вариант 4: приложение А и приложение Б.
A, B, C = 3.0, 1.0, 2.0
ALPHA = -math.pi / 6.0
R, H = 2.0, 2.0
MU, LAM, C0 = 120.0, 1000.0, 10.0
COST_A, COST_B, PRICE = 1.0, 3.0, 0.02
DELTA_LAM, DELTA_C = 80.0, 0.5
MU2, N_TOTAL = 100.0, 24.0
N2 = [4, 8, 16, 32, 64]
N3 = [8, 16, 32, 64]


def savefig(name: str) -> None:
    plt.savefig(FIG / name, dpi=190, bbox_inches="tight")
    plt.close()


def err_row(n: int, value: float, exact: float) -> dict:
    absolute = abs(value - exact)
    return {"n": n, "value": value, "absolute": absolute,
            "relative": absolute / abs(exact) if exact != 0 else None}


def midpoint3_rows(fn, bounds, exact):
    return [err_row(n, midpoint_3d(fn, bounds, n), exact) for n in N3]


def plot_log_errors(h, series, title, xlabel, filename):
    """Строит график абсолютных ошибок на логарифмических осях.

    Основные деления соответствуют степеням десяти, промежуточная сетка
    остаётся тонкой и не получает числовых подписей.
    """
    fig, ax = plt.subplots(figsize=(7.8, 4.8))

    h = np.asarray(h, dtype=float)
    for label, errors, marker in series:
        errors = np.asarray(errors, dtype=float)
        mask = np.isfinite(h) & np.isfinite(errors) & (h > 0) & (errors > 0)
        if np.any(mask):
            ax.loglog(
                h[mask], errors[mask], marker + "-",
                label=label, linewidth=1.8, markersize=5
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Абсолютная ошибка $\Delta$", labelpad=8)
    ax.set_title(title, pad=10)

    # Основные деления — степени десяти; второстепенные — промежуточные деления.
    ax.xaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    # Основная сетка заметная, второстепенная — лёгкая.
    ax.grid(which="major", linestyle="-", linewidth=0.7, alpha=0.45)
    ax.grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.18)
    ax.tick_params(axis="both", which="major", pad=5, labelsize=9)