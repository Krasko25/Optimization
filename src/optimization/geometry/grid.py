"""Равномерная сетка для тестовых функций."""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from math import prod

import numpy as np
import psutil

BLOCK = 65536


def available_ram():
    return psutil.virtual_memory().available


def memory_plan(shape):
    '''Оценка того, сколько потребуется памяти для расчётов
    Shape - размеры сетки по каждой оси'''
    size = prod(shape) #Перемножение всех чисел массива
    # Память, нужная для значения функции в каждом узле
    values = size * np.dtype(np.float64).itemsize
    # Координаты, временные блоки, смещения соседей и возможные индексы минимумов.
    work = 8 * sum(shape) + 32 * 3 ** len(shape) + 192 * min(size, BLOCK) + 8 * size
    return values, values + work


def memory_text(size):
    '''Перевод объёма памяти в текст интерфейса'''
    for unit in ("Б", "КБ", "МБ", "ГБ", "ТБ"):
        if size < 999.995:
            number = f"{size:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            return f"{number} {unit}"
        if unit == "ТБ":
            return f"{size:.3e} ТБ".replace(".", ",")
        size /= 1000

# frozen=True после создания нельзя присвоить полю новое значение
@dataclass(frozen=True)
class Function:
    name: str
    formula: str
    evaluate: Callable
    fixed: bool = True # Зафиксированно ли значение переменных


    supports_batch: bool = False


def vectorized_function(name, formula, evaluate, fixed=True):
    """Формула принимает массивы параметров и возвращает значение для каждого узла."""
    return Function(name, formula, evaluate, fixed, supports_batch=True)


# Каждая функция получает все параметры одного узла.
FUNCTIONS = [
    vectorized_function(
        "Розенброка",
        "(1 − x)² + 100(y − x²)²",
        lambda x, y: (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    ),
    vectorized_function(
        "Химмельблау",
        "(x² + y − 11)² + (x + y² − 7)²",
        lambda x, y: (x * x + y - 11) ** 2 + (x + y * y - 7) ** 2,
    ),
    vectorized_function("Сфера", "Σ xᵢ²", lambda *point: sum(x * x for x in point), False),
    vectorized_function(
        "Бута",
        "(x + 2y − 7)² + (2x + y − 5)²",
        lambda x, y: (x + 2 * y - 7) ** 2 + (2 * x + y - 5) ** 2,
    ),
    vectorized_function(
        "Матьяса",
        "0,26(x² + y²) − 0,48xy",
        lambda x, y: 0.26 * (x * x + y * y) - 0.48 * x * y,
    ),
    vectorized_function(
        "Квадратичная с перекрёстным членом",
        "1,5x² + 2y² + xy",
        lambda x, y: 1.5 * x * x + 2 * y * y + x * y,
    ),
    vectorized_function(
        "Трёхгорбый верблюд",
        "2x² − 1,05x⁴ + x⁶/6 + xy + y²",
        lambda x, y: 2 * x * x - 1.05 * x**4 + x**6 / 6 + x * y + y * y,
    ),
    vectorized_function(
        "Растригина",
        "10n + Σ (xᵢ² − 10 cos(2πxᵢ))",
        lambda *point: sum(x * x + 10 * (1 - np.cos(2 * np.pi * x)) for x in point),
        False,
    ),
    vectorized_function("Взвешенная сфера", "Σ i xᵢ²", lambda *point: sum(i * x * x for i, x in enumerate(point, 1)), False),
    vectorized_function("Сумма четвёртых степеней", "Σ xᵢ⁴", lambda *point: sum(x**4 for x in point), False),
    vectorized_function("Двойная яма", "Σ (xᵢ² − 1)²", lambda *point: sum((x * x - 1) ** 2 for x in point), False),
    vectorized_function("Сумма модулей", "Σ |xᵢ|", lambda *point: sum(map(abs, point)), False),
    vectorized_function(
        "Эллипсоид",
        "Σ 10<sup>6(i−1)/(n−1)</sup> xᵢ²",
        lambda *point: sum(
            10 ** (6 * i / (len(point) - 1)) * x * x for i, x in enumerate(point)
        ),
        False,
    ),
]


@dataclass
class Result:
    axes: list  # список осей. Для каждой переменной хранится массив её координат
    # Многомерный массив значений функции. Каждый индекс задаёт позицию по своей оси.
    values: np.ndarray
    # Номер одного узла с наименьшим значением в развёрнутом массиве, с нуля.
    best: int
    # Число узлов с наименьшим значением по всей сетке.
    count: int
    # Индексы внутренних узлов со значением не больше, чем у любого соседа.
    candidates: np.ndarray
    # Индексы узлов на границе с наименьшим значением по всей сетке.
    boundary_best: np.ndarray

    def point(self, index):
        """Возвращает координаты (значения весов) узла по его номеру в развёрнутом массиве"""
        # даёт индексы по которых находится нужный узел в многомерном массиве
        axis_indices = np.unravel_index(index, self.values.shape)
        #находим координаты (значения весов) для нужного узла
        coordinates = []
        for axis, axis_index in zip(self.axes, axis_indices):
            coordinate = axis[axis_index]
            coordinates.append(coordinate)
        return tuple(coordinates)

    def export(self, path, labels):
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(["№", *labels, "f"])
            strings = [
                [str(float(x)).replace(".", ",") for x in axis] for axis in self.axes
            ]
            for i, (p, v) in enumerate(zip(product(*strings), self.values.flat), 1):
                writer.writerow((i, *p, str(float(v)).replace(".", ",")))


def evaluate_batch(fn, axes, strides, start, count):
    """Вычисляет значения сразу для нескольких последовательных узлов."""
    indices = np.arange(start, start + count, dtype=np.intp)
    parameters = []
    for axis, stride in zip(axes, strides):
        positions = (indices // stride) % len(axis)
        parameters.append(axis[positions])
    return fn.evaluate(*parameters)


def calculate(
    fn,
    bounds,
    progress: Callable[[int], None] | None = None, # передача прогресса расчёта
    cancelled: Callable[[], bool] | None = None, # проверка, отменены ли вычисления
):
    # Записываем количество узлов по каждой оси
    shape = tuple(m for a, b, m in bounds)
    # Число осей
    n = len(shape)

    if n < 2 or (fn.fixed and n != 2) or any(a >= b or m < 3 for a, b, m in bounds):
        raise ValueError("Проверьте размерность, границы и число узлов.")
    _, required = memory_plan(shape)
    free = available_ram()
    if required > free:
        raise MemoryError(
            f"Недостаточно доступной ОЗУ для сетки. Требуется около {memory_text(required)}."
        )

    # Для пакета резервируем по массиву на ось и запас на индексы и вычисления.
    batch_size = 1
    if getattr(fn, "supports_batch", False):
        bytes_per_node = (n + 12) * np.dtype(np.float64).itemsize
        batch_size = max(1, min(BLOCK, (free - required) // bytes_per_node))

    # Нужно для шкалы прогресса
    # Одна единица работы — узел, проверка значения или пара соседей
    total = 2 * prod(shape) + prod(m - 2 for m in shape) * ((3**n - 1) // 2)
    done = 0
    last = -1


    def advance(amount):
        '''Проверка, нужно ли обновлять шкалу прогресса. Обновляется если добавился 1% или больше'''
        nonlocal done, last
        if cancelled and cancelled():
            raise InterruptedError
        done += amount
        percent = min(99, done * 100 // total)
        if progress is not None and percent != last:
            progress(percent)
            last = percent

    # Выводим 0%
    advance(0)

    # Координаты (веса) узлов записываем в axes
    axes = [np.linspace(*axis) for axis in bounds]
    # Проверяем, что соседние координаты после округления являются разными
    for axis in axes:
        for i in range(0, len(axis) - 1, BLOCK):
            if np.any(np.diff(axis[i : i + BLOCK + 1]) <= 0):
                raise ValueError("Недостаточно точности для разделения узлов.")

    # Заполняем многомерный массив значений функций пустыми значениями
    z = np.empty(shape, dtype=np.float64)
    # Одномерный массив значений функций, который будет обновляться одновременно с многомерным
    flat = z.ravel()
    #Хранение размера шагов по каждой оси
    strides = tuple(step // z.itemsize for step in z.strides)
    best = 0

    # Размер блока определяет то, насколько часто проверяется отмена, обновление прогресса и прочее
    for start in range(0, z.size, BLOCK):
        # срез массива flat для этого блока. Сюда запишутся значения функций
        part = flat[start : start + BLOCK]

        # передаём максимум узлов за раз в целевую функцию, чтобы минимализировать вызовы функции и время вычислений
        # При нехватке памяти уменьшаем пакет
        offset = 0
        # offset - сколько уже узлов посчитали
        while offset < len(part):
            # Число узлов для следующего пакета
            count_nodes = min(batch_size, len(part) - offset)
            node_index = start + offset
            if count_nodes == 1:
                parameters = []
                #Собираем вместе все параметры и передаём их функции
                for axis, stride in zip(axes, strides):
                    axis_index = (node_index // stride) % len(axis)
                    parameters.append(axis[axis_index])
                part[offset] = fn.evaluate(*parameters)
            else:
                try:
                    part[offset : offset + count_nodes] = evaluate_batch(
                        fn, axes, strides, node_index, count_nodes
                    )
                # Если ошибка, то уменьшаем пакет в 2 раза и пробуем снова
                except MemoryError:
                    batch_size = count_nodes // 2
                    continue
            offset += count_nodes
        # Значение функции не должно быть бесконечным
        if not np.isfinite(part).all():
            raise ValueError("Слишком большие значения функции.")

        #Находится минимальное значение в текущем блоке, обновляем best если нужно
        local = start + int(part.argmin())
        if flat[local] < flat[best]:
            best = local
        # Продвижение счётчика прогресса
        advance(len(part))

    # matches - массив индексов на кандидов в локальные минимумы
    matches = np.empty(z.size, dtype=np.intp)
    # количество кандидатов, которые находятся на границе
    boundary = 0
    # Количество узлов с глобальным минимумом
    count = 0
    # Режет сетку на блоки. Нужно для подсчёта количества глобальных минимумов
    for i in range(0, z.size, BLOCK):
        part = flat[i : i + BLOCK]

        # hits - массив индексов узлов со значением, равном минимальному
        hits = np.flatnonzero(part == flat[best]) + i
        count += len(hits)

        # Если найден хотя бы 1 hit, то считаем, сколько из них граничные
        if len(hits):
            edge = np.zeros(len(hits), bool)
            for width, stride in zip(shape, strides):
                coord = (hits // stride) % width
                edge |= (coord == 0) | (coord == width - 1)
            hits = hits[edge]
            matches[boundary : boundary + len(hits)] = hits
            boundary += len(hits)
        # Снова обновляем прогресс
        advance(len(part))

    # Список смещений для попадения к соседям
    offsets = np.array([0], dtype=np.intp)

    # strides - хранит по одному числу на ось, на сколько сдвинется плоский
    for step in strides:
        # в offset получаются всё направления к узлам на расстоянии 1, то есть
        # если две оси, то на первой итерации будет 3 элемента offset, а на 2 последней будет 9 элементов
        offsets = np.concatenate((offsets - step, offsets, offsets + step))
    # Фильтрация массива, оставляем только положительные. После для положительных просто будем брать минус
    offsets = offsets[offsets > 0]
    # оставляем только внутренние узлы
    inner = tuple(m - 2 for m in shape)
    # matches - индексы кандидатов, добавляем к ним внутренни
    matches.resize(boundary + prod(inner), refcheck=False)
    found = 0
    # Block - шаг
    for start in range(0, prod(inner), BLOCK):
        # Преобразуем номера внутренних узлов в индексы полного массива.
        # Какие внутренние точки сейчас обрабатываются
        pos = np.arange(start, min(start + BLOCK, prod(inner)), dtype=np.intp) # intp хранить числа как целые индексы платформы
        # создаём новый массив из нулей той же формы и длины
        indices = np.zeros_like(pos)
        for width, stride in zip(reversed(inner), reversed(strides)):
            indices += (pos % width + 1) * stride
            pos //= width
        # center значения функции в тех внутренних узлах, которые сейчас проверяются
        center = flat[indices]
        # массив флагов, подходит ли узел в локальные минимумы
        mask = np.ones(len(indices), bool)
        # сколько пар противоположных соседей проверять за раз
        # берётся блок, сколько направлений (по паре с каждой стороны от узла) для каждого внутреннего узла брать
        batch = max(1, BLOCK // len(indices))
        for j in range(0, len(offsets), batch):
            h = offsets[j : j + batch, None]
            left, right = flat[indices - h], flat[indices + h]
            mask &= np.all((center <= left) & (center <= right), axis=0)
            # Обновляем прогресс
            advance(len(h) * len(indices))
        #hits для этого блока, matches всего
        hits = indices[mask]
        matches[boundary + found : boundary + found + len(hits)] = hits
        found += len(hits)
    # Обрезаем неиспользованную часть массива
    matches.resize(boundary + found, refcheck=False)
    if progress is not None:
        progress(100)
    return Result(axes, z, best, count, matches[boundary:], matches[:boundary])
