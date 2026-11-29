import math

import torch


def _interpolate(lo, value_lo, slope_lo, hi, value_hi):
    """Минимум параболы по двум значениям функции и производной в lo.
    lo, hi - концы интервала по длине шага вдоль прямой
    slope - производная в точке lo
    lo - значение шага
    lo_value - значение функции при этом шаге
    """
    width = hi - lo
    # прогноз изменения значения функции по линейному сценарию
    linear = slope_lo * width

    # насколько значение hi отличается от линейного прогноза
    curvature = value_hi - value_lo - linear

    # если значение положительно, значит есть минимум внутри и можно найти более умный шаг, чем середина
    if math.isfinite(curvature) and curvature > 0:
        fraction = min(0.99, max(0.01, -0.5 * linear / curvature))
    else:
        fraction = 0.5
    return lo + fraction * width


def strong_wolfe(params, direction, value0, slope0, alpha, evaluate_loss, flat_grad,
                 *, c1, c2, max_line_search):
    """Подобрать длину шага вдоль направления по условию Wolfe"""
    # Каждая проба строится от x_k. Границы интервала хранят только скаляры.
    origin = [p.clone() for p in params]
    original_grads = [p.grad for p in params]

    # Куски вектора направления по размеру каждого параметра
    # каждый параметр может быть составным: например, вес, смещение
    pieces = direction.split([p.numel() for p in params])

    directions = [piece.view_as(p) for p, piece in zip(params, pieces)]
    lo, value_lo, slope_lo = 0.0, value0, slope0
    hi, value_hi = None, None
    try:
        #подбираем подходящий шаг
        for _ in range(max_line_search):

            # Ставим новое управление
            for p, x, d in zip(params, origin, directions):
                torch.add(x, d, alpha=alpha, out=p)
            loss = evaluate_loss()
            value = loss.item()

            # 1-е условие Вольфе
            armijo = value0 + c1 * alpha * slope0
            if not math.isfinite(value) or value > armijo or value > value_lo:
                hi, value_hi = alpha, value
                del loss  # освобождаем граф отвергнутой точки до следующего forward
            else:
                # Для objective_fn обратный проход нужен только после проверки Армихо.
                grad = flat_grad(loss)

                # Скалярное произведение, говорящее насколько функция растёт или убывает
                slope = grad.dot(direction).item()

                # Если 2-е условие удовлетворено, то шаг найден
                if abs(slope) <= -c2 * slope0:
                    return loss.detach(), alpha

                # уменьшаем диапазон дальше
                if not math.isfinite(slope):
                    hi, value_hi = alpha, value
                else:
                    # если направление отрицательное и hi неизвестен, значит двигаться нужно в обратном направлении
                    if hi is None and slope < 0:
                        # Экстраполяция по производным, пока минимум впереди.
                        delta = alpha - lo
                        factor = 2.0
                        if slope > slope_lo:
                            factor = min(10.0, max(1.0, -slope / (slope - slope_lo)))
                        lo, value_lo, slope_lo = alpha, value, slope
                        alpha += factor * delta
                        continue
                    # Если производная сменила знак, минимум уже заключён в интервале.
                    if hi is None or slope * (hi - lo) >= 0:
                        hi, value_hi = lo, value_lo
                    lo, value_lo, slope_lo = alpha, value, slope

            alpha = _interpolate(lo, value_lo, slope_lo, hi, value_hi)
            if alpha == lo or alpha == hi:
                break

        raise RuntimeError("Не удалось подобрать шаг, удовлетворяющий сильным условиям Вольфе")
    except BaseException:
        # параметры откатываются к прошлым значениям
        for p, x, grad in zip(params, origin, original_grads):
            p.copy_(x)
            p.grad = grad
        raise
