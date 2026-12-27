import json
import sys
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch

from optimization.generators import generate_problem_data
from optimization.losses import make_quadratic_loss
from optimization.optimizers.collinear import CollinearGradients
from optimization.optimizers.fletcher_reeves import FletcherReeves
from optimization.runner import run_optimization

N_VALUES = [1000, 4000, 6000, 8000, 10000]
KAPPA_VALUES = (50, 10)
SEED_U0 = 3
R = 5.0
TOL_DIST = 0.05
MAX_TIME_PER_TASK = 2  # секунды на одну задачу с одной начальной точкой
PROGRESS_INTERVAL = 10.0  # секунды между сообщениями внутри задачи
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Для Adam каждая пара betas сочетается с каждым lr.
METHODS = {
    "Adam": (torch.optim.Adam, 3000, {
        "lr": (0.001, 0.005, 0.01, 0.05, 0.1),
        "betas": tuple(product((0.6, 0.7, 0.75, 0.8, 0.9, 0.99), (0.8, 0.9, 0.999, 0.9999))),
    }),
    "Метод Нестерова": (torch.optim.SGD, 3000, {
        "lr": (0.001, 0.005, 0.008, 0.01, 0.015, 0.05, 0.08, 0.1, 0.2, 0.05),
        "momentum": (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 0.999),
        "nesterov": (True,),
    }),
    "Метод коллинеарных градиентов": (CollinearGradients, 50, {
        "c1": (1e-5, 1e-6, 1e-7, 1e-8, 5e-9, 8e-9, 1e-9, 5e-9, 1e-10, 1e-11),
        "c2": (1.0, 2.0, 4.0),
        "lr": (1.0,),
        "delta0": (1e-5, 1e-3, 1e-7),
        "h0": (1e-8,),
        "record_history": (False,),
    }),
    "Метод сопряженных градиентов": (FletcherReeves, 3000, {
        "lr": (0.01, 0.05, 0.1, 0.5),
        "c1": (1e-6, 1e-5, 1e-3),
        "c2": (0.01, 0.05, 0.1),
        "max_line_search": (25, 10, 50),
    }),
}


def iter_tasks(n_values, kappa_values):
    """Одна матрица и одна начальная точка для всех настроек."""
    for n, kappa in product(n_values, kappa_values):
        print(f"Подготовка матрицы n={n}, κ={kappa}", file=sys.stderr, flush=True)
        data = generate_problem_data(n, kappa, seed_A=1, seed_b=2, seed_u0=SEED_U0, R=R)
        u_star = data["u_star"]
        loss_fn = make_quadratic_loss(data.pop("A"), data["b"])
        yield n, kappa, SEED_U0, data["u0"], u_star, loss_fn


def choose_hyperparameters(n_values=N_VALUES, kappa_values=KAPPA_VALUES, max_time_per_task=MAX_TIME_PER_TASK):
    """Сохранить лидеров по задачам в JSONL и вернуть лучшие настройки по сумме времени."""
    n_values, kappa_values = tuple(n_values), tuple(kappa_values)
    if not n_values or not kappa_values:
        raise ValueError("Для подбора нужна хотя бы одна задача")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", buffering=1, dir=RESULTS_DIR,
        prefix="hyperparameter_task_winners_", suffix=".jsonl", delete=False,
    ) as results_file:
        print(f"Лидеры по задачам сохраняются в {results_file.name}", file=sys.stderr, flush=True)
        return _search(n_values, kappa_values, max_time_per_task, results_file)


def _search(n_values, kappa_values, max_time_per_task, results_file):
    totals = {
        name: dict.fromkeys(product(*grid.values()), 0.0)
        for name, (_, _, grid) in METHODS.items()
    }
    task_count = len(n_values) * len(kappa_values)
    grid_sizes = {name: len(active) for name, active in totals.items()}
    print(f"Задач: {task_count}. Комбинаций по методам: {grid_sizes}", file=sys.stderr, flush=True)
    tasks = iter_tasks(n_values, kappa_values)
    for task_number, (n, kappa, seed, u0, u_star, loss_fn) in enumerate(tasks, start=1):
        print(f"[{task_number}/{task_count}] n={n}, κ={kappa}, seed_u0={seed}",
              file=sys.stderr, flush=True)
        target_dist = TOL_DIST * np.linalg.norm(u0 - u_star)
        for name, (optimizer, num_iters, grid) in METHODS.items():
            active = totals[name]
            if not active:
                continue
            candidates = list(active)
            task_winner = None
            next_update = monotonic() + PROGRESS_INTERVAL
            for checked, values in enumerate(candidates, start=1):
                params = dict(zip(grid, values))
                try:
                    _, hist = run_optimization(
                        optimizer, u0, loss_fn, u_star_np=u_star, num_iters=num_iters,
                        tol_dist=TOL_DIST, max_time=max_time_per_task, **params,
                    )
                except RuntimeError as exc:
                    if "сильным условиям Вольфе" not in str(exc):
                        raise
                    del active[values]
                else:
                    elapsed = hist["time"]
                    solved = bool(hist["dist"]) and hist["dist"][-1] < target_dist
                    if solved and elapsed < max_time_per_task:
                        active[values] += elapsed
                        if task_winner is None or elapsed < task_winner["time"]:
                            task_winner = {
                                "method": name,
                                "n": n,
                                "kappa": kappa,
                                "seed_u0": seed,
                                "params": params,
                                "time": elapsed,
                                "total_evals": hist["f_evals"] + hist["grad_evals"],
                            }
                    else:
                        del active[values]

                now = monotonic()
                if now >= next_update and checked < len(candidates):
                    print(f"  {name} — проверено {checked}/{len(candidates)} на этой задаче",
                          file=sys.stderr, flush=True)
                    next_update = now + PROGRESS_INTERVAL

            if task_winner is not None:
                results_file.write(json.dumps(task_winner, ensure_ascii=False, allow_nan=False) + "\n")

            summary = f"  {name} — осталось {len(active)}/{grid_sizes[name]}"
            if active:
                leader = min(active, key=active.get)
                params = dict(zip(grid, leader))
                summary += f", лидер по пройденным задачам: {active[leader]:.3f} с, {params}"
            print(summary, file=sys.stderr, flush=True)
        if not any(totals.values()):
            print("Все комбинации выбыли.", file=sys.stderr, flush=True)
            break

    winners = {}
    for name, (_, _, grid) in METHODS.items():
        active = totals[name]
        winners[name] = dict(zip(grid, min(active, key=active.get))) if active else None
    return winners


if __name__ == "__main__":
    winners = choose_hyperparameters()
    print(json.dumps(winners, ensure_ascii=False, indent=2))
