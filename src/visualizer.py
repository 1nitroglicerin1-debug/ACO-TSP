"""Генерация графиков для отчёта по курсовой работе.

Стиль: чистый академический — белый фон, без сетки-мусора, без тени и
градиентов, шрифт с поддержкой кириллицы, разрешение 300 DPI. Каждый график
сохраняется отдельным PNG-файлом в ``results/``.

Список графиков (требование задания):
    * convergence_berlin52.png   — кривые сходимости AS / MMAS / MMAS+2-opt;
    * route_berlin52.png         — лучший найденный маршрут на координатах;
    * pheromone_heatmap.png      — тепловая карта матрицы феромонов;
    * hyperparams_sensitivity.png— влияние alpha, beta, rho;
    * scaling_complexity.png     — время от N и память от N (теория vs факт).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # headless-рендер, без GUI-окна

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# --------------------------------------------------------------------------- #
# Единый академический стиль
# --------------------------------------------------------------------------- #

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#DCDCDC",
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#BBBBBB",
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

DPI = 300
COLORS = {
    "AS": "#8C8C8C",
    "MMAS": "#2E5FA3",
    "MMAS_2OPT": "#B03A2E",
    "MMAS_CL_2OPT": "#1E7B4F",
}
LABELS = {
    "AS": "Ant System (AS)",
    "MMAS": "Max-Min Ant System (MMAS)",
    "MMAS_2OPT": "MMAS + 2-opt",
    "MMAS_CL_2OPT": "MMAS + списки кандидатов + 2-opt",
}


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# 1. Кривые сходимости
# --------------------------------------------------------------------------- #

def plot_convergence(histories: dict[str, list[float]], optimum: float,
                     out_path: Path, dataset: str = "berlin52") -> Path:
    """Кривые сходимости: длина лучшего маршрута от номера итерации.

    :param histories: {метод: история лучшей длины по итерациям}
    :param optimum: известный оптимум для горизонтальной линии
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.0))

    for method, hist in histories.items():
        if not hist:
            continue
        y = np.asarray(hist, dtype=np.float64)
        x = np.arange(1, y.size + 1)
        ax.plot(x, y, label=LABELS.get(method, method),
                color=COLORS.get(method, "#333333"),
                linewidth=1.8, solid_capstyle="round")

    ax.axhline(optimum, color="#111111", linewidth=1.2, linestyle="--",
               label=f"Известный оптимум ({optimum})")

    ax.set_xlabel("Номер итерации")
    ax.set_ylabel("Длина маршрута")
    ax.set_title(f"Сходимость алгоритмов на экземпляре {dataset}")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.legend(loc="upper right")
    ax.margins(x=0.01)

    return _save(fig, out_path)


# --------------------------------------------------------------------------- #
# 2. Визуализация маршрута
# --------------------------------------------------------------------------- #

def plot_route(coords: np.ndarray, route: np.ndarray, length: float,
               optimum: float, out_path: Path, dataset: str = "berlin52") -> Path:
    """Лучший найденный маршрут на плоскости координат."""
    coords = np.asarray(coords, dtype=np.float64)
    route = np.asarray(route, dtype=np.int64)
    closed = np.append(route, route[0])

    fig, ax = plt.subplots(figsize=(7.2, 6.4))

    xy = coords[closed]
    ax.plot(xy[:, 0], xy[:, 1], color="#2E5FA3", linewidth=1.4, zorder=2)
    ax.scatter(coords[:, 0], coords[:, 1], s=26, color="#B03A2E",
               edgecolor="white", linewidth=0.7, zorder=3)

    ax.set_xlabel("Координата x")
    ax.set_ylabel("Координата y")
    ax.set_title(f"Лучший маршрут на {dataset}: длина {length:.0f} "
                 f"(оптимум {optimum})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(["Маршрут", "Города"], loc="upper left")
    ax.margins(0.04)

    return _save(fig, out_path)


# --------------------------------------------------------------------------- #
# 3. Тепловая карта феромонов
# --------------------------------------------------------------------------- #

def plot_pheromone_heatmap(pheromone: np.ndarray, route: np.ndarray,
                           out_path: Path, dataset: str = "berlin52") -> Path:
    """Тепловая карта матрицы феромонов после обучения MMAS."""
    tau = np.asarray(pheromone, dtype=np.float64)
    n = tau.shape[0]

    # Порядок вершин вдоль лучшего маршрута — так структура обучения видна рельефно.
    perm = np.append(np.asarray(route, dtype=np.int64), route[0])
    tau_ord = tau[np.ix_(perm, perm)]

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(tau_ord, cmap="viridis", origin="upper", aspect="equal",
                   interpolation="nearest")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Концентрация феромона τ")

    ax.set_xlabel("Город (порядок обхода в лучшем маршруте)")
    ax.set_ylabel("Город (порядок обхода в лучшем маршруте)")
    ax.set_title(f"Матрица феромонов MMAS после обучения ({dataset}, n={n})")
    ax.grid(False)

    return _save(fig, out_path)


# --------------------------------------------------------------------------- #
# 4. Чувствительность гиперпараметров
# --------------------------------------------------------------------------- #

def plot_sensitivity(sensitivity: dict, out_path: Path) -> Path:
    """Три панели: влияние alpha, beta и rho на среднюю/лучшую длину."""
    params = sensitivity.get("params", {})
    optimum = sensitivity.get("optimum")

    greek = {"alpha": r"$\alpha$", "beta": r"$\beta$", "rho": r"$\rho$"}
    order = ["alpha", "beta", "rho"]
    order = [p for p in order if p in params]

    fig, axes = plt.subplots(1, len(order), figsize=(4.6 * len(order), 4.3),
                             squeeze=False)

    for ax, param in zip(axes[0], order):
        rows = params[param]
        xs = [r["value"] for r in rows]
        mean = [r["mean"] for r in rows]
        std = [r["std"] for r in rows]
        best = [r["best"] for r in rows]

        ax.errorbar(xs, mean, yerr=std, fmt="o-", color="#2E5FA3",
                    linewidth=1.8, markersize=6, capsize=4,
                    ecolor="#7FA6D9", elinewidth=1.1, label="Среднее ± σ")
        ax.plot(xs, best, "s--", color="#B03A2E", linewidth=1.3,
                markersize=5, label="Лучшее")

        if optimum:
            ax.axhline(optimum, color="#111111", linewidth=1.1, linestyle=":",
                       label=f"Оптимум ({optimum})")

        ax.set_xlabel(f"Значение {greek.get(param, param)}")
        ax.set_ylabel("Длина маршрута")
        ax.set_title(f"Влияние {greek.get(param, param)}")
        ax.set_xticks(xs)
        ax.xaxis.set_major_locator(MaxNLocator(integer=False, nbins=6))
        ax.legend(loc="best")

    fig.suptitle("Чувствительность гиперпараметров "
                 f"(берлинский экземпляр, {sensitivity.get('method', 'MMAS + 2-opt')})",
                 fontsize=12)
    fig.tight_layout()

    return _save(fig, out_path)


# --------------------------------------------------------------------------- #
# 5. Верификация сложности
# --------------------------------------------------------------------------- #


def _r2_log(ns: np.ndarray, y: np.ndarray, k: float, b: float) -> float:
    """Коэффициент детерминации степенной модели C*N^k, посчитанный в лог-лог."""
    ly = np.log(y)
    pred = k * np.log(ns) + b
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def plot_scaling(scaling: dict, out_path: Path) -> Path:
    """Два подграфика: время от N (с аппроксимацией O(n²)) и память от N."""
    rows = scaling.get("rows", [])
    if not rows:
        raise ValueError("Нет данных для графика масштабирования")

    ns = np.array([r["n"] for r in rows], dtype=np.float64)
    t_mmas = np.array([r["time_mmas_sec"] for r in rows], dtype=np.float64)
    t_cl = np.array([r["time_mmas_cl_sec"] for r in rows], dtype=np.float64)
    theory = np.array([r["theoretical_bytes"] for r in rows], dtype=np.float64)
    peak = np.array([r["tracemalloc_peak_bytes"] for r in rows], dtype=np.float64)

    fit = scaling.get("quadratic_fit", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4))

    # --- время ------------------------------------------------------------ #
    ax1.plot(ns, t_mmas, "o-", color="#2E5FA3", linewidth=1.8, markersize=6,
             label="MMAS (замер)")
    ax1.plot(ns, t_cl, "s-", color="#1E7B4F", linewidth=1.8, markersize=6,
             label="MMAS + списки кандидатов (замер)")

    # Аппроксимация строится в лог-лог координатах: показатель степени k
    # показывает фактический порядок роста, R² считается по логарифмам.
    # Для MMAS-CL глобальный фит не строится: на N=20 доминирует фиксированная
    # стоимость построения списков кандидатов, кривая немонотонна и степенная
    # модель её не описывает (R²(лог) <= 0). Рисовать такую линию как
    # «аппроксимацию» — вводить читателя в заблуждение.
    fit_notes = []
    for key, color, label in (("time_mmas_sec", "#2E5FA3", "MMAS"),
                              ("time_mmas_cl_sec", "#1E7B4F", "MMAS-CL")):
        y = t_mmas if key == "time_mmas_sec" else t_cl
        k, b = np.polyfit(np.log(ns), np.log(y), 1)
        r2 = _r2_log(ns, y, k, b)
        if r2 > 0.5 and k > 0:
            ax1.plot(ns, np.exp(b) * ns ** k, linestyle="--", color=color,
                     linewidth=1.2, alpha=0.85,
                     label=f"{label}: фит C·N^{k:.2f}, R²(лог)={r2:.3f}")
        else:
            fit_notes.append(f"{label}: фит неприменим (R²(лог)={r2:.2f})")

    ax1.set_xlabel("Число городов N")
    ax1.set_ylabel("Среднее время работы, с")
    ax1.set_title("Вычислительная сложность (фиксированы T и m)", fontsize=12.5, pad=10)
    ax1.set_xlim(ns.min() - 10, ns.max() + 10)
    ax1.set_ylim(-0.06, max(t_cl.max(), t_mmas.max()) * 1.08)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
               fontsize=8.2, frameon=True, framealpha=1.0,
               facecolor="#ffffff", edgecolor="#dcdfe3", labelcolor="#1f1f1f",
               handlelength=2.0, columnspacing=1.2, borderpad=0.5)

    # --- память ----------------------------------------------------------- #
    ax2.plot(ns, theory / 1024, "o--", color="#B03A2E", linewidth=1.8,
             markersize=6, label="Теория: буферы структур O(n²)")
    ax2.plot(ns, peak / 1024, "s-", color="#6A4C93", linewidth=1.8,
             markersize=6, label="Факт: пик tracemalloc")

    ax2.set_xlabel("Число городов N")
    ax2.set_ylabel("Память, КиБ")
    ax2.set_title("Пространственная сложность (матрицы расстояний и феромонов)",
                  fontsize=12.5, pad=10)
    ax2.set_xlim(ns.min() - 10, ns.max() + 10)
    ax2.set_ylim(-20, max(peak.max(), theory.max()) / 1024 * 1.12)
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
               fontsize=8.2, frameon=True, framealpha=1.0,
               facecolor="#ffffff", edgecolor="#dcdfe3", labelcolor="#1f1f1f",
               handlelength=2.0, columnspacing=1.2, borderpad=0.5)

    if fit_notes:
        ax1.text(0.0, -0.34, "; ".join(fit_notes), transform=ax1.transAxes,
                 fontsize=7.8, color="#555555", ha="left", va="top")
    ax1.text(0.0, -0.40, "R² рассчитан в лог-лог координатах; n = 7 точек",
             transform=ax1.transAxes, fontsize=7.8, color="#555555",
             ha="left", va="top")

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30, top=0.9, wspace=0.22)
    return _save(fig, out_path)


if __name__ == "__main__":  # pragma: no cover - ручная проверка
    print("Визуализатор вызывается из main.py")
