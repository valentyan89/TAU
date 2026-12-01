"""Лабораторная № 6. Устойчивость дискретной системы с обратной связью."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.optimize import brentq

VARIANT = 10  # Номер варианта от 1 до 10.

# Таблица 6.1. Усиление k, постоянная времени T и коэффициент затухания ζ.
VARIANTS = {
    1: (2, 1, 0.1),
    2: (2, 0.8, 0.2),
    3: (2, 0.6, 0.4),
    4: (4, 0.8, 0.3),
    5: (4, 0.6, 0.4),
    6: (4, 0.4, 0.5),
    7: (6, 0.4, 0.5),
    8: (6, 0.2, 0.5),
    9: (8, 0.2, 0.6),
    10: (8, 0.1, 0.6),
}
RESULTS = Path(__file__).with_name("results")
PERIOD_STEP = 0.1  # Шаг поиска в долях постоянной времени T.
MAX_STEPS = 200
PLOT_COLORS = ("#2466a8", "#147a6d", "#8055a2", "#b36a19")
BOUNDARY_COLOR = "#526176"
CRITICAL_COLOR = "#b04467"


def poles(k, tau, dt, zeta):
    """Полюса после дискретизации объекта с ZOH и замыкания обратной связи."""
    num, den, _ = signal.cont2discrete(
        ([k], [tau**2, 2 * tau * zeta, 1]), dt, method="zoh"
    )
    return np.roots(den + num[0])


def radius(k, tau, dt, zeta):
    """Возвращает максимальный модуль полюса. Для устойчивой САУ он меньше 1."""
    return float(max(abs(poles(k, tau, dt, zeta))))


def analyze_stability(k, tau, zeta):
    """Возвращает измерения до потери устойчивости и уточнённую границу в секундах.

    Одно измерение содержит номер шага, период, полюсы и их наибольший модуль.
    Если до MAX_STEPS граница не найдена, второе возвращаемое значение — None.
    """
    measurements = []
    for step in range(1, MAX_STEPS + 1):
        period = step * PERIOD_STEP * tau
        roots = poles(k, tau, period, zeta)
        largest_modulus = max(abs(roots))
        measurements.append((step, period, roots, largest_modulus))
        if largest_modulus > 1:
            previous_period = measurements[-2][1] if step > 1 else 0.001 * tau
            boundary = brentq(
                lambda dt: radius(k, tau, dt, zeta) - 1, previous_period, period
            )
            return measurements, boundary
    return measurements, None


def style_axes(ax, title, caption=""):
    """Оформляет оси и легенду в стиле графиков лабораторной № 5."""
    ax.set_facecolor("#f8fafc")
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color="#172638", pad=12)
    ax.set_title(caption, loc="right", fontsize=10, color=BOUNDARY_COLOR, pad=12)
    ax.grid(color="#d7e1eb", linewidth=0.7)
    ax.tick_params(colors="#445368", labelsize=10)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#a9b7c7")
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncols=2, frameon=False, fontsize=9)


def plot_gain_boundary(tau, period, zeta, critical_gain):
    """Показывает, как полюса пересекают единичную окружность при росте k."""
    boundary_index = 200
    gains = critical_gain * np.linspace(0, 1.5, boundary_index * 3 // 2 + 1)
    roots_by_gain = np.array([poles(gain, tau, period, zeta) for gain in gains])
    max_moduli = np.max(abs(roots_by_gain), axis=1)
    critical_poles = poles(critical_gain, tau, period, zeta)

    fig, (modulus_ax, plane_ax) = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained")
    period_label = f"Tи = {period:.3g} с".replace(".", ",")
    fig.suptitle(f"Влияние усиления при {period_label}", fontsize=16,
                 fontweight="bold", color="#172638")
    modulus_ax.plot(gains, max_moduli, color=PLOT_COLORS[0], linewidth=1.8,
                    label="Максимальный модуль полюса")
    modulus_ax.axhline(1, color=BOUNDARY_COLOR, linestyle=":", label="Граница устойчивости")
    modulus_ax.axvline(critical_gain, color=CRITICAL_COLOR, linestyle=":", alpha=0.65)
    modulus_ax.scatter(critical_gain, 1, color=CRITICAL_COLOR, zorder=3,
                       label=f"kгр = {critical_gain:.4f}".replace(".", ","))
    modulus_ax.set(xlabel="Коэффициент усиления k", ylabel="Модуль ρ", xlim=(0, gains[-1]))

    angles = np.linspace(0, 2 * np.pi, 361)
    plane_ax.fill(np.cos(angles), np.sin(angles), color="#eaf3f8", zorder=0)
    plane_ax.plot(np.cos(angles), np.sin(angles), "--", color=BOUNDARY_COLOR,
                  linewidth=0.8, label="|z| = 1")
    # Сортируем сопряжённые полюса по мнимой части, чтобы не соединять ветви.
    ordered_poles = np.take_along_axis(
        roots_by_gain, np.argsort(roots_by_gain.imag, axis=1), axis=1
    )
    for branch in ordered_poles.T:
        inside = branch[:boundary_index + 1]
        outside = branch[boundary_index:]
        plane_ax.plot(inside.real, inside.imag, color=PLOT_COLORS[0], linewidth=1.15)
        plane_ax.plot(outside.real, outside.imag, color=PLOT_COLORS[3], linewidth=1.15)
    plane_ax.plot([], [], color=PLOT_COLORS[0], label="k < kгр", linewidth=1.15)
    plane_ax.plot([], [], color=PLOT_COLORS[3], label="k > kгр", linewidth=1.15)
    plane_ax.scatter(critical_poles.real, critical_poles.imag, facecolor="white",
                     edgecolor=CRITICAL_COLOR, s=27, label="k = kгр", zorder=3)
    plane_ax.scatter(ordered_poles[0].real, ordered_poles[0].imag,
                     color=PLOT_COLORS[0], s=12, zorder=3)
    start = ordered_poles[0, 1]
    plane_ax.annotate("k = 0", (start.real, start.imag), xytext=(-10, -8),
                      textcoords="offset points", ha="right", fontsize=9)
    arrow_start, arrow_end = ordered_poles[[105, 140], 1]
    plane_ax.annotate("", (arrow_end.real, arrow_end.imag),
                      (arrow_start.real, arrow_start.imag),
                      arrowprops={"arrowstyle": "->", "color": PLOT_COLORS[0], "lw": 1})
    plane_ax.annotate("рост k", (arrow_end.real, arrow_end.imag), xytext=(-10, 0),
                      textcoords="offset points", ha="right", fontsize=9)
    plane_ax.set(xlabel="Re(z)", ylabel="Im(z)", aspect="equal",
                 xlim=(-0.12, 1.12), ylim=(-0.85, 0.85))
    style_axes(modulus_ax, "Граница по усилению", f"Вариант {VARIANT}")
    style_axes(plane_ax, "Полюса у границы")
    fig.savefig(RESULTS / "gain_boundary.png", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    """Выполняет четыре опыта и сохраняет результаты поиска границ."""
    base_gain, base_tau, zeta = VARIANTS[VARIANT]
    RESULTS.mkdir(exist_ok=True)
    rows, limits = [], []
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    cases = (
        ("Базовый", base_gain, base_tau),
        ("2k", 2 * base_gain, base_tau),
        ("k/2", base_gain / 2, base_tau),
        ("2T", base_gain, 2 * base_tau),
    )
    for (label, k, tau), color in zip(cases, PLOT_COLORS):
        measurements, critical = analyze_stability(k, tau, zeta)
        for step, period, roots, largest_modulus in measurements:
            rows.append((label, k, tau, step, period, *roots, *abs(roots), largest_modulus))
        ax.plot([row[1] for row in measurements], [row[3] for row in measurements],
                ".-", color=color, linewidth=1.6, markersize=5, label=label)
        if critical is None:
            limits.append((label, k, tau, "", "", "", ""))
            continue
        assert np.isclose(radius(k, tau, critical, zeta), 1)
        first_unstable_period = measurements[-1][1]
        limits.append((label, k, tau, first_unstable_period, critical,
                       *poles(k, tau, critical, zeta)))
        ax.scatter(critical, 1, s=39, facecolor="white", edgecolor=color,
                   linewidth=1.5, zorder=4)

    ax.axhline(1, color=BOUNDARY_COLOR, linestyle=":", label="Граница ρ = 1")
    ax.set(xlabel="Период дискретизации, с", ylabel="Максимальный модуль полюса")
    style_axes(ax, "Устойчивость при изменении периода", f"Вариант {VARIANT}")
    fig.savefig(RESULTS / "stability.png", dpi=300, facecolor="white")

    dt = PERIOD_STEP * base_tau
    k_critical = brentq(lambda k: radius(k, base_tau, dt, zeta) - 1, 0, 1000)
    assert radius(k_critical * 0.999, base_tau, dt, zeta) < 1
    assert radius(k_critical * 1.001, base_tau, dt, zeta) > 1
    critical_poles = poles(k_critical, base_tau, dt, zeta)
    plot_gain_boundary(base_tau, dt, zeta, k_critical)
    (RESULTS / "critical_gain.txt").write_text(
        f"Tи = {dt:.8g} с\nk_гр = {k_critical:.10g}\nПолюса: {critical_poles}\n",
        encoding="utf-8",
    )
    for name, headers, data in [
        ("experiments", ("series","k","T","n","dt","z1","z2","abs_z1","abs_z2","rho"), rows),
        ("boundaries", ("series","k","T","first_unstable_dt","critical_dt","z1","z2"), limits),
    ]:
        with (RESULTS / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(data)
    plt.close(fig)


if __name__ == "__main__":
    main()
