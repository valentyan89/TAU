"""Лабораторная № 8. Оценка мощности белого шума после фильтрации."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.integrate import simpson

SEED = 42
SAMPLE_COUNT = 2**18
WARMUP_COUNT = 512  # Отсчёты для затухания начального переходного процесса.
PLOT_COUNT = 240  # Общий фрагмент для сравнения формы входа и выходов.
FREQUENCY_COUNT = 16385
FILTER_COLORS = ("#2466a8", "#b36a19", "#147a6d")
FILTER_LINE_STYLES = ("-", "--", "-.")
RESULTS = Path(__file__).with_name("results")


def build_filters():
    """Возвращает названия и коэффициенты фильтров в виде каскадов SOS.

    Частоты заданы в долях частоты Найквиста. Для полосового фильтра
    порядок прототипа равен двум, после преобразования порядок равен четырём.
    """
    return [
        ("ФНЧ Баттерворта", signal.butter(4, 0.2, output="sos")),
        ("ФВЧ Чебышева I", signal.cheby1(4, 1, 0.6, "highpass", output="sos")),
        ("Полосовой эллиптический", signal.ellip(2, 1, 45, [0.25, 0.45],
                                               "bandpass", output="sos")),
    ]


def spectral_power(sections, frequencies):
    """Возвращает АЧХ и средний квадрат выхода для белого шума Var[x] = 1."""
    _, response = signal.freqz_sos(sections, worN=frequencies)
    magnitude = abs(response)
    # Односторонняя плотность белого шума на [0, π] равна 1/π.
    power = simpson(magnitude**2, x=frequencies) / np.pi
    return magnitude, power


def style_axes(ax, title):
    """Задаёт общий фон, сетку и заголовки для графиков сигналов и АЧХ."""
    ax.set_facecolor("#f8fafc")
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#172638")
    ax.grid(color="#d7e1eb", linewidth=0.7)
    ax.tick_params(colors="#445368", labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#a9b7c7")


def main():
    """Подаёт один шум на три фильтра и сравнивает расчёт и моделирование."""
    RESULTS.mkdir(exist_ok=True)
    noise = np.random.default_rng(SEED).standard_normal(SAMPLE_COUNT + WARMUP_COUNT)
    input_samples = noise[WARMUP_COUNT:]
    sample_indices = np.arange(PLOT_COUNT)
    frequencies = np.linspace(0, np.pi, FREQUENCY_COUNT)
    filters = build_filters()
    fig, axes = plt.subplots(4, 1, figsize=(6.5, 6), sharex=True, layout="constrained")
    axes[0].plot(sample_indices, input_samples[:PLOT_COUNT], color="#516278", linewidth=0.9)
    style_axes(axes[0], "Входной белый шум")
    fig_freq, ax_freq = plt.subplots(figsize=(6.5, 3.6), layout="constrained")
    with (RESULTS / "power.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filter","theoretical_power","sample_power","sample_mean",
                         "sample_variance","output_to_input_power"))
        input_power = np.mean(input_samples**2)
        writer.writerow(("Вход", 1, input_power, input_samples.mean(), input_samples.var(), 1))
        for ax, (name, sections), color, line_style in zip(
            axes[1:], filters, FILTER_COLORS, FILTER_LINE_STYLES
        ):
            output = signal.sosfilt(sections, noise)[WARMUP_COUNT:]
            magnitude, theoretical_power = spectral_power(sections, frequencies)
            sample_power = np.mean(output**2)
            assert np.isclose(sample_power, theoretical_power, rtol=0.03)
            writer.writerow((name, theoretical_power, sample_power, output.mean(),
                             output.var(), sample_power / input_power))
            ax.plot(sample_indices, output[:PLOT_COUNT], color=color, linewidth=1)
            style_axes(ax, name)
            ax_freq.plot(frequencies / np.pi, magnitude, color=color,
                         linestyle=line_style, linewidth=1.6, label=name)
    for ax in axes:
        ax.set_ylabel("Амплитуда")
        ax.set_ylim(-4, 4)
        ax.set_yticks([-4, -2, 0, 2, 4])
    axes[-1].set_xlabel("Номер отсчёта")
    axes[-1].set_xlim(0, PLOT_COUNT - 1)
    ax_freq.set(xlabel="Нормированная частота ω/π", ylabel="Модуль |H|", xlim=(0, 1))
    style_axes(ax_freq, "Амплитудно-частотные характеристики")
    ax_freq.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncols=2,
                   frameon=False, fontsize=9)
    fig.savefig(RESULTS / "signals.png", dpi=300, facecolor="white")
    fig_freq.savefig(RESULTS / "frequency_response.png", dpi=300, facecolor="white")
    plt.close("all")


if __name__ == "__main__":
    main()
