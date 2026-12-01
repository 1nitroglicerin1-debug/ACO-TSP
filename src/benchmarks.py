"""Измерительная часть курсовой работы.

Модуль отвечает за три группы экспериментов:

1. **Сравнение алгоритмов** на реальных экземплярах TSPLIB.
   Для каждого алгоритма выполняется ``RUNS`` независимых запусков с разными
   seed; фиксируются best / mean / std длины маршрута и среднее время.
2. **Анализ чувствительности гиперпараметров** (alpha, beta, rho) на berlin52:
   каждый параметр варьируется при фиксированных остальных.
3. **Верификация сложности** на синтетических графах N = 20..200:
   фактическое время MMAS и MMAS-CL против теоретической оценки O(n^2),
   а также память структур данных (теория O(n^2) против пика tracemalloc).

Все замеры времени выполняются через ``time.perf_counter`` с предварительным
«прогревом» (первый вызов NumPy несёт накладные расходы на инициализацию
внутренних буферов). Пиковая память измеряется через ``tracemalloc``.

Результаты складываются в ``results/metrics.json``; никакие числа в отчёте
не должны вводиться вручную — только браться из этого файла.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np

from src.aco import METHODS, ACOConfig, default_config, solve_aco
from src.baselines import nearest_neighbor, simulated_annealing
from src.parser import build_distance_matrix, load_instance, route_length, validate_tour
from src.structures import (
    FLOAT64_SIZE,
    BOOL_SIZE,
    INT64_SIZE,
    profile_structures,
)

# --------------------------------------------------------------------------- #
# Конфигурация экспериментов
# --------------------------------------------------------------------------- #

SEED = 42                 # базовый seed воспроизводимости
RUNS = 5                  # число независимых запусков стохастических алгоритмов
RESULTS_DIR = Path("results")

# Датасеты: имя файла TSPLIB -> известный оптимум (используется в отчёте).
DATASETS = {
    "eil51": 426,
    "berlin52": 7542,
    "eil76": 538,
    "kroA100": 21282,
}

# Соответствие «человеческое имя -> метод решателя».
ALGORITHM_LABELS = {
    "AS": "Ant System",
    "MMAS": "Max-Min Ant System",
    "MMAS_2OPT": "MMAS + 2-opt",
    "MMAS_CL_2OPT": "MMAS + CL + 2-opt",
    "NEAREST_NEIGHBOR": "Жадный (Nearest Neighbor)",
    "SIMULATED_ANNEALING": "Имитация отжига",
}

# Порог приёмки по berlin52: не хуже +3% от оптимума 7542.
BERLIN52_TOLERANCE = 0.03


# --------------------------------------------------------------------------- #
# Служебные утилиты
# --------------------------------------------------------------------------- #

def _seeds(runs: int = RUNS, base: int = SEED) -> list[int]:
    """Детерминированный набор seed'ов: 42, 43, 44, ..."""
    return [base + i for i in range(runs)]


def _stats(values: list[float]) -> dict:
    """best / mean / std по выборке значений."""
    return {
        "best": float(min(values)),
        "worst": float(max(values)),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "runs": len(values),
    }


def _deviation(length: float, optimum: float) -> float:
    """Отклонение от оптимума в процентах."""
    return float(100.0 * (length / optimum - 1.0))


def system_info() -> dict:
    """Характеристики машины, на которой выполнялись замеры."""
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "cpu_logical_cores": None,
        "cpu_physical_cores": None,
        "ram_total_gb": None,
    }

    # psutil — необязательная зависимость, поэтому оборачиваем в try.
    try:
        import psutil  # type: ignore

        info["cpu_logical_cores"] = psutil.cpu_count(logical=True)
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 1024**3, 2)
    except Exception:  # pragma: no cover - psutil может отсутствовать
        pass

    if info["ram_total_gb"] is None:  # запасной путь через Win32
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                info["ram_total_gb"] = round(stat.ullTotalPhys / 1024**3, 2)
        except Exception:
            pass

    import os

    info["cpu_logical_cores"] = info["cpu_logical_cores"] or os.cpu_count()
    return info


def _measure_memory(fn, *args, **kwargs) -> tuple[object, int]:
    """Выполняет fn под tracemalloc и возвращает (результат, пик в байтах)."""
    tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        result = fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, int(peak)


# --------------------------------------------------------------------------- #
# 1. Сравнение алгоритмов на реальных экземплярах
# --------------------------------------------------------------------------- #

def run_algorithm(
    method: str,
    dist: np.ndarray,
    nn_length: float,
    nn_route: np.ndarray,
    seed: int,
    iterations: int | None = None,
) -> dict:
    """Один запуск одного алгоритма. Возвращает длину, время и, если есть, историю."""
    n = int(dist.shape[0])

    if method == "NEAREST_NEIGHBOR":
        t0 = time.perf_counter()
        route, length = nearest_neighbor(dist)
        elapsed = time.perf_counter() - t0
        return {"length": float(length), "elapsed": elapsed, "history": [float(length)],
                "route": route}

    if method == "SIMULATED_ANNEALING":
        t0 = time.perf_counter()
        res = simulated_annealing(dist, seed=seed, init_route=nn_route)
        elapsed = time.perf_counter() - t0
        return {"length": float(res.best_length), "elapsed": elapsed,
                "history": [float(x) for x in res.history], "route": res.best_route}

    cfg_kwargs: dict = {"seed": seed}
    if iterations is not None:
        cfg_kwargs["iterations"] = iterations
    cfg = default_config(method, **cfg_kwargs)

    t0 = time.perf_counter()
    res = solve_aco(dist, method, cfg, init_tour_length=nn_length, init_route=nn_route)
    elapsed = time.perf_counter() - t0

    validate_tour(res.best_route, n)          # защита от «сломанного» маршрута
    return {"length": float(res.best_length), "elapsed": elapsed,
            "history": [float(x) for x in res.history], "route": res.best_route,
            "ls_calls": res.ls_calls}


def compare_algorithms(datasets: dict[str, int] | None = None,
                       runs: int = RUNS) -> dict:
    """Полная сравнительная таблица: все алгоритмы на всех датасетах."""
    datasets = datasets or DATASETS
    results: dict = {}

    for name, optimum in datasets.items():
        inst, dist = load_instance(name)
        nn_route, nn_length = nearest_neighbor(dist)
        validate_tour(nn_route, inst.n)

        # Прогрев: первый вызов NumPy в процессе дороже последующих.
        solve_aco(dist, "MMAS", ACOConfig(iterations=2, seed=SEED), init_tour_length=nn_length)

        dataset_block: dict = {
            "n": inst.n,
            "optimum": int(optimum),
            "nn_baseline": float(nn_length),
            "algorithms": {},
        }

        for method in (*METHODS, "NEAREST_NEIGHBOR", "SIMULATED_ANNEALING"):
            lengths: list[float] = []
            times: list[float] = []
            for seed in _seeds(runs):
                out = run_algorithm(method, dist, nn_length, nn_route, seed)
                lengths.append(out["length"])
                times.append(out["elapsed"])

            st = _stats(lengths)
            dataset_block["algorithms"][method] = {
                "label": ALGORITHM_LABELS[method],
                **st,
                "best_deviation_pct": _deviation(st["best"], optimum),
                "mean_deviation_pct": _deviation(st["mean"], optimum),
                "mean_time_sec": float(statistics.fmean(times)),
                "std_time_sec": float(statistics.pstdev(times)) if len(times) > 1 else 0.0,
                "total_time_sec": float(sum(times)),
            }

            print(f"  {name:9s} {ALGORITHM_LABELS[method]:24s} "
                  f"best={st['best']:9.1f} mean={st['mean']:9.1f} "
                  f"strd={st['std']:7.2f} dev={_deviation(st['best'], optimum):6.2f}% "
                  f"t={statistics.fmean(times):5.2f}s")

        results[name] = dataset_block

    return results


# --------------------------------------------------------------------------- #
# 2. Чувствительность гиперпараметров (berlin52)
# --------------------------------------------------------------------------- #

PARAM_GRID = {
    "alpha": [0.5, 1.0, 2.0, 4.0],
    "beta": [1.0, 2.0, 5.0],
    "rho": [0.1, 0.3, 0.5, 0.8],
}
SENSITIVITY_METHOD = "MMAS"


def sensitivity_analysis(name: str = "berlin52", runs: int = RUNS,
                         method: str = SENSITIVITY_METHOD,
                         quick: bool = False) -> dict:
    """Влияние alpha, beta и rho на итоговую длину маршрута.

    Варьируется один параметр, остальные фиксированы на значениях по умолчанию
    (alpha=1.0, beta=2.0, rho=0.1). Остальные берутся из ``default_config``,
    чтобы эксперимент соответствовал рабочей конфигурации алгоритма.
    """
    inst, dist = load_instance(name)
    optimum = DATASETS.get(name, inst.optimum or 0)
    _, nn_length = nearest_neighbor(dist)
    nn_route, _ = nearest_neighbor(dist)

    base = default_config(method)
    base_kwargs = {"alpha": base.alpha, "beta": base.beta, "rho": base.rho,
                   "iterations": base.iterations, "k_candidates": base.k_candidates}

    out: dict = {"dataset": name, "optimum": int(optimum), "method": method,
                 "base_params": base_kwargs, "params": {}}

    for param, values in PARAM_GRID.items():
        rows = []
        for value in values:
            kwargs = dict(base_kwargs)
            kwargs[param] = float(value)     # варьируемый параметр
            if quick:                       # ускоренный режим: 1 прогон, меньше итераций
                kwargs["iterations"] = max(20, int(base_kwargs["iterations"]) // 3)
            lengths, times = [], []
            for seed in _seeds(1 if quick else runs):
                cfg = default_config(method, seed=seed, **kwargs)
                t0 = time.perf_counter()
                res = solve_aco(dist, method, cfg, init_tour_length=nn_length,
                                init_route=nn_route)
                times.append(time.perf_counter() - t0)
                lengths.append(float(res.best_length))

            st = _stats(lengths)
            rows.append({
                "value": float(value),
                **st,
                "best_deviation_pct": _deviation(st["best"], optimum),
                "mean_deviation_pct": _deviation(st["mean"], optimum),
                "mean_time_sec": float(statistics.fmean(times)),
            })
            print(f"  {param:6s}={value:<5} best={st['best']:9.1f} "
                  f"mean={st['mean']:9.1f} dev={_deviation(st['mean'], optimum):6.2f}%")

        out["params"][param] = rows

    return out


# --------------------------------------------------------------------------- #
# 3. Верификация вычислительной и пространственной сложности
# --------------------------------------------------------------------------- #

SCALING_N = [20, 40, 60, 80, 100, 150, 200]
SCALING_ITERATIONS = 20      # фиксированное T
SCALING_ANTS = 20            # фиксированное m


def _synthetic_instance(n: int, seed: int = SEED) -> np.ndarray:
    """Синтетические координаты в квадрате 1000x1000 (воспроизводимо по seed)."""
    rng = np.random.default_rng(seed + n)
    coords = rng.uniform(0.0, 1000.0, size=(n, 2))
    return build_distance_matrix(coords)


def scaling_experiment(ns: list[int] | None = None,
                       iterations: int = SCALING_ITERATIONS,
                       n_ants: int = SCALING_ANTS,
                       runs: int = RUNS) -> dict:
    """Время и память MMAS / MMAS-CL на синтетических графах фиксированного T и m."""
    ns = ns or SCALING_N
    rows = []

    for n in ns:
        dist = _synthetic_instance(n)
        _, nn_length = nearest_neighbor(dist)
        nn_route, _ = nearest_neighbor(dist)

        row: dict = {"n": int(n), "iterations": int(iterations), "n_ants": int(n_ants)}

        # --- время работы -------------------------------------------------- #
        for method, key in (("MMAS", "mmas"), ("MMAS_CL_2OPT", "mmas_cl")):
            times = []
            for seed in _seeds(runs):
                cfg = ACOConfig(iterations=iterations, n_ants=n_ants, seed=seed,
                                k_candidates=10, use_2opt=False)
                t0 = time.perf_counter()
                solve_aco(dist, method, cfg, init_tour_length=nn_length,
                          init_route=nn_route)
                times.append(time.perf_counter() - t0)
            row[f"time_{key}_sec"] = float(statistics.fmean(times))
            row[f"time_{key}_std"] = float(statistics.pstdev(times)) if len(times) > 1 else 0.0

        # --- память структур данных --------------------------------------- #
        prof = profile_structures(dist, k=10)
        row["theoretical_bytes"] = int(prof.theoretical_total)
        row["buffer_bytes"] = int(prof.actual_total)

        # Пик tracemalloc при построении структур (включая временные массивы
        # вроде копии матрицы при построении списков кандидатов).
        def _build():
            return profile_structures(dist, k=10)

        _, peak = _measure_memory(_build)
        row["tracemalloc_peak_bytes"] = int(peak)

        # O(n^2): нормируем на n^2, чтобы в отчёте показать устойчивость отношения.
        row["time_per_n2_mmas"] = row["time_mmas_sec"] / (n * n)
        row["time_per_n2_mmas_cl"] = row["time_mmas_cl_sec"] / (n * n)
        row["bytes_per_n2"] = row["theoretical_bytes"] / (n * n)

        rows.append(row)
        print(f"  N={n:4d}  MMAS={row['time_mmas_sec']:7.3f}s  "
              f"MMAS-CL={row['time_mmas_cl_sec']:7.3f}s  "
              f"теория={row['theoretical_bytes']/1024:9.1f} KiB  "
              f"пик={row['tracemalloc_peak_bytes']/1024:9.1f} KiB")

    # Аппроксимация времени зависимостью c * n^2 (МНК через начало координат).
    n_arr = np.array([r["n"] for r in rows], dtype=np.float64)
    fit = {}
    for key in ("time_mmas_sec", "time_mmas_cl_sec"):
        y = np.array([r[key] for r in rows], dtype=np.float64)
        c = float(np.sum(n_arr * n_arr * y) / np.sum(n_arr ** 4))  # МНК для y = c n^2
        pred = c * n_arr ** 2
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        fit[key] = {
            "coef_c": c,
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        }

    return {"rows": rows, "quadratic_fit": fit,
            "config": {"iterations": iterations, "n_ants": n_ants, "runs": runs}}


# --------------------------------------------------------------------------- #
# Критерий приёмки
# --------------------------------------------------------------------------- #

def acceptance_check(comparison: dict, tolerance: float = BERLIN52_TOLERANCE) -> dict:
    """Проверка: на berlin52 MMAS + 2-opt не хуже оптимума * (1 + tolerance)."""
    block = comparison.get("berlin52")
    if block is None:
        return {"checked": False, "reason": "berlin52 отсутствует в результатах"}

    optimum = block["optimum"]
    limit = optimum * (1.0 + tolerance)
    checks = {}

    for method in ("MMAS_2OPT", "MMAS_CL_2OPT"):
        if method not in block["algorithms"]:
            continue
        best = block["algorithms"][method]["best"]
        checks[method] = {
            "best_length": best,
            "limit": round(limit, 2),
            "deviation_pct": _deviation(best, optimum),
            "passed": bool(best <= limit + 1e-9),
        }

    critical = "MMAS_2OPT"
    passed = checks.get(critical, {}).get("passed", False)
    return {
        "checked": True,
        "critical_method": critical,
        "tolerance_pct": tolerance * 100.0,
        "optimum": optimum,
        "per_method": checks,
        "passed": bool(passed),
    }


# --------------------------------------------------------------------------- #
# Точка входа экспериментального блока
# --------------------------------------------------------------------------- #

def run_all(datasets: dict[str, int] | None = None, runs: int = RUNS,
            skip_sensitivity: bool = False, skip_scaling: bool = False,
            results_dir: Path = RESULTS_DIR) -> dict:
    """Выполняет все эксперименты и сохраняет metrics.json."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict = {
        "meta": {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seed": SEED,
            "runs": runs,
            "system": system_info(),
            "datasets": datasets or DATASETS,
        }
    }

    print("\n[1/3] Сравнение алгоритмов на экземплярах TSPLIB")
    metrics["comparison"] = compare_algorithms(datasets, runs)

    print("\n[2/3] Критерий приёмки (berlin52, MMAS + 2-opt)")
    metrics["acceptance"] = acceptance_check(metrics["comparison"])

    if not skip_sensitivity:
        print("\n[3/3] Чувствительность гиперпараметров (berlin52)")
        metrics["sensitivity"] = sensitivity_analysis(runs=runs)
    else:
        metrics["sensitivity"] = {}

    if not skip_scaling:
        print("\n[4/4] Верификация сложности на синтетических графах")
        metrics["scaling"] = scaling_experiment(runs=runs)
    else:
        metrics["scaling"] = {}

    payload = _make_json_safe(metrics)
    out_path = results_dir / "metrics.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nМетрики сохранены: {out_path}")
    return payload


def _make_json_safe(obj):
    """Рекурсивно приводит NumPy-типы к встроенным типам Python."""
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


if __name__ == "__main__":  # pragma: no cover - ручной запуск
    run_all(runs=2)
