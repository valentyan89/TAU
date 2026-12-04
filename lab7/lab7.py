"""Лабораторная № 7. Переходные процессы с цифровыми регуляторами."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

VARIANT = 10  # Номер варианта от 1 до 10.

# Таблица 7.1. Параметры k0, T1, T2 и kп*.
VARIANTS = {
    1: (5, 0.2, 0.15, 2),
    2: (5, 0.2, 0.2, 2),
    3: (4, 0.2, 0.25, 2.5),
    4: (4, 0.2, 0.3, 2.5),
    5: (4, 0.15, 0.25, 2.5),
    6: (5, 0.1, 0.3, 2),
    7: (5, 0.2, 0.3, 2),
    8: (5, 0.1, 0.3, 2),
    9: (4, 0.1, 0.4, 2.5),
    10: (4, 0.2, 0.2, 2.5),
}
DT = 0.01
SETTLING_BAND = 0.05
PLOT_COLORS = ("#2466a8", "#147a6d", "#8055a2", "#b36a19")
PLOT_STYLES = ("-", "--", "-.", (0, (5, 1.5, 1, 1.5)))
RESULTS = Path(__file__).with_name("results")


def discretize_plant(gain, time_constant_1, time_constant_2):
    """Возвращает коэффициенты N(z) и D(z) дискретного объекта при ZOH."""
    t1, t2 = time_constant_1, time_constant_2
    continuous_denominator = [t1 * t2, t1 + t2, 1]
    numerator, denominator, _ = signal.cont2discrete(
        ([gain], continuous_denominator), DT, method="zoh"
    )
    return np.trim_zeros(numerator[0], "f"), denominator


def build_controller_series(plant_gain, reference_kp):
    """Задаёт опыты для П-, ПС- и ПР-регуляторов по заданию.

    Каждый опыт содержит подпись, три коэффициента регулятора и
    коэффициенты его числителя и знаменателя по убыванию степеней z.
    """
    return {
        "П": [(f"α={a:g}", a * plant_gain, 0, 0, [a * plant_gain], [1])
              for a in (0.5, 1, 2)],
        # ПС: kп + kс·z/(z−1).
        "ПС": [(f"kс={kc:g}", reference_kp, kc, 0, [reference_kp + kc, -reference_kp], [1, -1])
               for kc in (0.05, 0.1, 0.15, 0.2)],
        # ПР: kп + kр·(z−1)/z.
        "ПР": [(f"kр={kr:g}", reference_kp, 0, kr, [reference_kp + kr, -kr], [1, 0])
               for kr in (1, 3, 6, 8)],
    }


def step_response(numerator, denominator, pole_radius):
    """Моделирует единичный скачок и возвращает время и отсчёты выхода."""
    count = 200
    if 0 < pole_radius < 1:
        # Продлеваем расчёт до затухания самой медленной моды.
        count = max(count, int(np.ceil(np.log(1e-10) / np.log(pole_radius))) + 1)
    time, (output,) = signal.dstep((numerator, denominator, DT), n=count)
    return time, output.ravel()


def quality_metrics(time, output, numerator, denominator):
    """Возвращает установившийся выход, время регулирования, выброс и ошибку."""
    final = np.polyval(numerator, 1) / np.polyval(denominator, 1)
    assert np.isclose(output[-1], final, atol=1e-8)
    # Время регулирования отсчитываем по последнему выходу из полосы ±5%.
    outside = np.flatnonzero(abs(output - final) > SETTLING_BAND * abs(final))
    settling = time[outside[-1] + 1] if outside.size else 0
    overshoot = max(0, 100 * (output.max() - final) / final)
    return final, settling, overshoot, 1 - final


def main():
    """Выполняет серии опытов, сохраняет таблицу 7.2 и графики."""
    plant_gain, t1, t2, reference_kp = VARIANTS[VARIANT]
    RESULTS.mkdir(exist_ok=True)
    plant_num, plant_den = discretize_plant(plant_gain, t1, t2)
    (RESULTS / "plant.txt").write_text(
        f"N(z): {plant_num.tolist()}\nD(z): {plant_den.tolist()}\n", encoding="utf-8"
    )
    assert np.isclose(np.polyval(plant_num, 1) / np.polyval(plant_den, 1), plant_gain)
    series = build_controller_series(plant_gain, reference_kp)
    with (RESULTS / "table_7_2.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("controller","setting","kp","kc","kr","rho","y_inf",
                         "settling_s","overshoot_pct","error_inf"))
        for index, (name, cases) in enumerate(series.items(), 1):
            fig, ax = plt.subplots(figsize=(6.5, 3.65), layout="constrained")
            latest_settling = 0
            for case, color, line_style in zip(cases, PLOT_COLORS, PLOT_STYLES):
                label, kp, kc, kr, controller_num, controller_den = case
                # Для единичной отрицательной обратной связи H = N/(D+N).
                numerator = np.polymul(plant_num, controller_num)
                open_loop_den = np.polymul(plant_den, controller_den)
                denominator = np.polyadd(open_loop_den, numerator)
                rho = max(abs(np.roots(denominator)))
                label = f"{label}, kп={kp:g}" if name == "П" else label
                time, output = step_response(numerator, denominator, rho)
                if rho >= 1:
                    ax.plot(time, output, color=color, linestyle=line_style,
                            linewidth=1.5, label=f"{label} (неуст.)")
                    latest_settling = max(latest_settling, time[-1])
                    writer.writerow((name, label, kp, kc, kr, rho, "", "", "", ""))
                    continue
                metrics = quality_metrics(time, output, numerator, denominator)
                writer.writerow((name, label, kp, kc, kr, rho, *metrics))
                latest_settling = max(latest_settling, metrics[1])
                # Соединяем рассчитанные отсчёты отрезками для читаемости графика.
                ax.plot(time, output, linewidth=1.65, color=color,
                        linestyle=line_style, label=label.replace(".", ","))
            ax.axhline(1, color="#526176", linewidth=1, linestyle=":", label="Задание = 1")
            ax.set(xlabel="Время t, с", ylabel="Выход h(t)",
                   xlim=(0, max(1.0, 1.15 * latest_settling)))
            ax.set_title(f"{name}-регулятор · отклик на единичный скачок", loc="left",
                         fontsize=12, fontweight="bold", color="#172638", pad=9)
            ax.set_title(f"Вариант {VARIANT}", loc="right", fontsize=10,
                         color="#526176", pad=9)
            ax.set_facecolor("#f8fafc")
            ax.set_axisbelow(True)
            ax.grid(color="#d7e1eb", linewidth=0.7)
            ax.tick_params(colors="#445368", labelsize=10)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncols=3,
                      frameon=False, fontsize=9.5, columnspacing=1.2)
            fig.savefig(RESULTS / f"response_{index}.png", dpi=300, facecolor="white")
            plt.close(fig)


if __name__ == "__main__":
    main()
