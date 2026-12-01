"""Единая точка входа: воспроизведение всех экспериментов курсовой работы.

Тема: «Исследование и программная реализация муравьиных алгоритмов
для решения задачи коммивояжёра».

Запуск:
    python main.py                # полный прогон (все эксперименты + графики)
    python main.py --quick        # быстрый прогон с урезанной сеткой параметров
    python main.py --skip-scaling # пропустить синтетический эксперимент масштабируемости

Результаты сохраняются в results/: metrics.json и пять PNG-графиков (300 DPI).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    # Запуск как «python main.py» — добавляем корень проекта в sys.path,
    # чтобы работали импорты вида «from src.parser import ...».
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import benchmarks as bench
from src import visualizer as viz
from src.aco import ACOConfig, default_config, solve_aco
from src.baselines import nearest_neighbor
from src.parser import load_instance

RESULTS_DIR = Path("results")
DATASET_NAMES = list(bench.DATASETS.keys())


def _hr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _fmt_dev(dev: float) -> str:
    return f"{dev:+6.2f}%"


def print_comparison_table(comparison: dict) -> None:
    """Печатает сводную таблицу «алгоритм × датасет» в консоль."""
    _hr("СРАВНЕНИЕ АЛГОРИТМОВ")
    header = (f"{'Датасет':9s} {'Алгоритм':14s} {'n':>4s} {'Оптимум':>8s} "
              f"{'Best':>10s} {'Mean±Std':>18s} {'Откл.':>7s} {'Время, с':>9s}")
    print(header)
    print("-" * len(header))
    for ds, payload in comparison.items():
        for method, row in payload["algorithms"].items():
            mean_std = f"{row['mean']:.1f}±{row['std']:.1f}"
            print(f"{ds:9s} {bench.ALGORITHM_LABELS.get(method, method):14s} "
                  f"{payload['n']:4d} {payload['optimum']:8d} "
                  f"{row['best']:10.1f} {mean_std:>18s} "
                  f"{_fmt_dev(row['best_deviation_pct']):>7s} {row['mean_time_sec']:9.2f}")
        print("-" * len(header))


def _stage(tag: str, fn, args, t_start: float):
    """Выполняет этап эксперимента с кэшированием результата в results/_stage_*.json.

    Кэш нужен, чтобы длинные эксперименты можно было считать по частям
    (каждый этап — отдельный запуск), не теряя уже полученные цифры.
    Флаг --no-cache принудительно пересчитывает всё заново.
    """
    cache = RESULTS_DIR / f"_stage_{tag}.json"
    if cache.exists() and not getattr(args, "no_cache", False):
        print(f"  [кэш] {cache.name} — этап уже посчитан, переиспользую")
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    result = fn()
    print(f"  [этап {tag}] выполнено за {time.perf_counter() - t0:.1f} c")
    cache.write_text(json.dumps(bench._make_json_safe(result),
                                ensure_ascii=False), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Эксперименты по муравьиным алгоритмам для TSP")
    parser.add_argument("--quick", action="store_true",
                        help="быстрый режим: меньше запусков и урезанная сетка гиперпараметров")
    parser.add_argument("--skip-scaling", action="store_true",
                        help="не выполнять синтетический эксперимент масштабируемости")
    parser.add_argument("--no-cache", action="store_true",
                        help="игнорировать кэш этапов и пересчитать всё заново")
    parser.add_argument("--runs", type=int, default=None,
                        help="число независимых запусков стохастических алгоритмов")
    args = parser.parse_args(argv)

    runs = args.runs or (2 if args.quick else bench.RUNS)
    t_start = time.perf_counter()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 0. Данные и окружение
    # ------------------------------------------------------------------ #
    _hr("ЗАГРУЗКА ДАТАСЕТОВ TSPLIB")
    instances: dict[str, object] = {}
    distances: dict[str, np.ndarray] = {}
    nn_results: dict[str, tuple[np.ndarray, float]] = {}
    for name in DATASET_NAMES:
        inst, dist = load_instance(name)
        instances[name] = inst
        distances[name] = dist
        nn_route, nn_len = nearest_neighbor(dist)
        nn_results[name] = (nn_route, nn_len)
        print(f"  {name:9s} n={inst.n:4d}  optimum={inst.optimum:6d}  "
              f"NN={nn_len:9.1f}  source={Path(inst.source).name}")

    print("\nОкружение:")
    sysinfo = bench.system_info()
    for key in ("platform", "python", "processor", "cpu_cores_logical",
                "cpu_cores_physical", "ram_total_gb", "numpy"):
        if key in sysinfo:
            print(f"  {key:20s}: {sysinfo[key]}")

    comparison = _stage("comparison_"+str(runs)+("_q" if args.quick else ""),
                        lambda: bench.compare_algorithms(runs=runs), args, t_start)
    print_comparison_table(comparison)

    # ------------------------------------------------------------------ #
    # 2. Критерий приёмки на berlin52
    # ------------------------------------------------------------------ #
    _hr("КРИТЕРИЙ ПРИЁМКИ: MMAS + 2-opt на berlin52 не хуже +3% от оптимума 7542")
    verdict = bench.acceptance_check(comparison)
    print(f"  Порог: {verdict['optimum'] * (1 + verdict['tolerance_pct'] / 100.0):.1f} "
          f"(оптимум {verdict['optimum']} + {verdict['tolerance_pct']:.0f}%)")
    for method, row in verdict["per_method"].items():
        mark = "OK " if row["passed"] else "FAIL"
        print(f"  [{mark}] {bench.ALGORITHM_LABELS.get(method, method):22s} "
              f"best={row['best_length']:9.1f}  "
              f"отклонение={_fmt_dev(row['deviation_pct'])}  "
              f"лимит={row['limit']:.1f}")
    if not verdict["passed"]:
        print("\n  КРИТЕРИЙ НЕ ВЫПОЛНЕН — ищем баг в расстояниях / феромоне / 2-opt.")
    else:
        print("\n  Критерий выполнен.")

    # ------------------------------------------------------------------ #
    # 3. Чувствительность гиперпараметров на berlin52
    # ------------------------------------------------------------------ #
    _hr("ЭКСПЕРИМЕНТ 2: ЧУВСТВИТЕЛЬНОСТЬ ГИПЕРПАРАМЕТРОВ (berlin52)")
    sensitivity = _stage(
        "sensitivity_" + str(max(2, runs - 1) if args.quick else runs) + ("_q" if args.quick else ""),
        lambda: bench.sensitivity_analysis(
            "berlin52", runs=max(2, runs - 1) if args.quick else runs,
            quick=args.quick),
        args, t_start)
    for param, rows in sensitivity["params"].items():
        points = ", ".join(f"{r['value']:g}→{r['mean_deviation_pct']:.2f}%"
                           for r in rows)
        best = min(rows, key=lambda r: r["mean"])
        print(f"  {param:5s} (метод {sensitivity['method']}): {points}")
        print(f"        лучшее значение {best['value']:g} "
              f"(отклонение {best['mean_deviation_pct']:.2f}%)")

    # ------------------------------------------------------------------ #
    # 4. Верификация сложности на синтетических графах
    # ------------------------------------------------------------------ #
    scaling = None
    if not args.skip_scaling:
        _hr("ЭКСПЕРИМЕНТ 3: ВЕРИФИКАЦИЯ ВЫЧИСЛИТЕЛЬНОЙ И ПРОСТРАНСТВЕННОЙ СЛОЖНОСТИ")
        ns = [20, 40, 60] if args.quick else bench.SCALING_N
        scaling = _stage(
            "scaling_" + ("q" if args.quick else "full"),
            lambda: bench.scaling_experiment(
                ns=ns,
                iterations=8 if args.quick else 25,
                n_ants=15 if args.quick else 25,
                runs=1 if args.quick else 3),
            args, t_start)
        print(f"{'n':>5s} {'MMAS, с':>10s} {'MMAS-CL, с':>12s} {'Ускорение':>11s} "
              f"{'Теория, МБ':>11s} {'tracemalloc, МБ':>16s}")
        for row in scaling["rows"]:
            sp = row['time_mmas_sec'] / max(row['time_mmas_cl_sec'], 1e-9)
            print(f"{row['n']:5d} {row['time_mmas_sec']:10.4f} {row['time_mmas_cl_sec']:12.4f} "
                  f"{sp:10.2f}x {row['theoretical_bytes'] / 2**20:11.2f} "
                  f"{row['tracemalloc_peak_bytes'] / 2**20:16.2f}")
        for key in ("mma_label", "mmas_cl_label", "memory_label", "label_mmas", "label_mmas_cl"):
            if key in scaling:
                print(f"  {key}: {scaling[key]}")
        for k, v in scaling.items():
            if isinstance(v, dict) and "label" in v:
                print(f"  аппроксимация {k}: {v['label']}")

    # ------------------------------------------------------------------ #
    # 5. Графики
    # ------------------------------------------------------------------ #
    _hr("ПОСТРОЕНИЕ ГРАФИКОВ (300 DPI)")
    charts: dict[str, str] = {}

    # 5.1 Кривые сходимости на berlin52 (AS / MMAS / MMAS+2opt)
    inst, dist = instances["berlin52"], distances["berlin52"]
    nn_route, nn_len = nn_results["berlin52"]
    conv: dict[str, list[float]] = {}
    for method in ("AS", "MMAS", "MMAS_2OPT"):
        res = solve_aco(dist, method,
                        default_config(method, iterations=120 if args.quick else 200, seed=42),
                        init_tour_length=nn_len, init_route=nn_route)
        conv[method] = list(res.history)
        print(f"  сходимость {method:12s}: best={res.best_length:9.1f} "
              f"({res.elapsed:.2f} c, {len(res.history)} итераций)")
    charts["convergence"] = str(viz.plot_convergence(
        conv, optimum=int(inst.optimum), dataset="berlin52",
        out_path=RESULTS_DIR / "convergence_berlin52.png"))

    # 5.2 Лучший маршрут на координатах
    best_method = "MMAS_2OPT"
    best_res = solve_aco(dist, best_method,
                         default_config(best_method, iterations=150, seed=42),
                         init_tour_length=nn_len, init_route=nn_route)
    charts["route"] = str(viz.plot_route(
        inst.coords, best_res.best_route, dataset="berlin52",
        length=best_res.best_length, optimum=int(inst.optimum),
        out_path=RESULTS_DIR / "route_berlin52.png"))

    # 5.3 Тепловая карта феромонов после обучения MMAS
    charts["pheromone"] = str(viz.plot_pheromone_heatmap(
        best_res.pheromone, best_res.best_route, dataset="berlin52",
        out_path=RESULTS_DIR / "pheromone_heatmap.png"))

    # 5.4 Чувствительность гиперпараметров
    charts["sensitivity"] = str(viz.plot_sensitivity(
        sensitivity, out_path=RESULTS_DIR / "hyperparams_sensitivity.png"))

    # 5.5 Масштабируемость
    if scaling is not None:
        charts["scaling"] = str(viz.plot_scaling(
            scaling, out_path=RESULTS_DIR / "scaling_complexity.png"))

    for key, path in charts.items():
        p = Path(path)
        print(f"  {key:12s}: {p}  ({p.stat().st_size / 1024:.0f} КБ)")

    # ------------------------------------------------------------------ #
    # 6. metrics.json
    # ------------------------------------------------------------------ #
    _hr("СОХРАНЕНИЕ metrics.json")
    elapsed = time.perf_counter() - t_start
    metrics = {
        "meta": {
            "project": "aco-tsp-coursework",
            "topic": "Исследование и программная реализация муравьиных алгоритмов "
                     "для решения задачи коммивояжёра",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "random_seed": bench.SEED,
            "runs_per_algorithm": runs,
            "total_elapsed_sec": round(elapsed, 2),
            "quick_mode": bool(args.quick),
        },
        "system": sysinfo,
        "datasets": {
            name: {
                "n": instances[name].n,
                "optimum": instances[name].optimum,
                "comment": instances[name].comment,
                "source_file": Path(instances[name].source).name,
                "edge_weight_type": instances[name].edge_weight_type,
                "nearest_neighbor_length": nn_results[name][1],
            }
            for name in DATASET_NAMES
        },
        "comparison": comparison,
        "acceptance_berlin52": verdict,
        "sensitivity": sensitivity,
        "scaling": scaling,
        "charts": {k: str(Path(v).as_posix()) for k, v in charts.items()},
    }
    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(bench._make_json_safe(metrics),
                                       ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {metrics_path}  ({metrics_path.stat().st_size / 1024:.0f} КБ)")

    # ------------------------------------------------------------------ #
    # 7. Итоговая сводка
    # ------------------------------------------------------------------ #
    _hr("ИТОГОВАЯ СВОДКА")
    print(f"  Всего итераций/экспериментов: {len(comparison)} датасетов × "
          f"{sum(len(v['algorithms']) for v in comparison.values())} алгоритмов")
    print(f"  Общее время прогона: {elapsed:.1f} c")
    print()
    print(f"  {'Датасет':9s} {'Оптимум':>8s} | лучший алгоритм и результат")
    for ds, payload in comparison.items():
        rows = payload["algorithms"]
        winner = min(rows.items(), key=lambda kv: kv[1]["best"])
        print(f"  {ds:9s} {payload['optimum']:8d} | "
              f"{bench.ALGORITHM_LABELS.get(winner[0], winner[0])} = "
              f"{winner[1]['best']:.0f} ({_fmt_dev(winner[1]['best_deviation_pct'])})")
    print()
    print(f"  Критерий приёмки на berlin52: "
          f"{'ВЫПОЛНЕН' if verdict['passed'] else 'НЕ ВЫПОЛНЕН'}")
    print(f"  Файлов в results/: {len(list(RESULTS_DIR.iterdir()))}")

    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
