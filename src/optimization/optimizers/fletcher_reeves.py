import math

import torch
from torch.optim.optimizer import Optimizer


class FletcherReeves(Optimizer):
    """Метод сопряжённых градиентов Флетчера–Ривса с сильными условиями Вольфе.

    Параметры
    ---------
    lr : float
        Первая проба длины шага. Далее поиск начинается с предыдущего
        принятого шага. Изменение lr задаёт новую начальную пробу
    objective_fn : callable
        Детерминированная скалярная функция от параметров в порядке их передачи.
        Вместо неё можно передать в step обычный PyTorch closure с backward()
    c1, c2 : float
        Коэффициенты достаточного убывания и кривизны, 0 < c1 < c2 < 1/2
    max_line_search : int
        Общее число допустимых проб при расширении и сужении интервала

    M. Al-Baali (1985), https://doi.org/10.1093/imanum/5.1.121
    """

    def __init__(self, params, lr=1.0, objective_fn=None,
                 c1=1e-4, c2=0.1, max_line_search=25):
        defaults = dict(lr=lr, c1=c1, c2=c2, max_line_search=max_line_search)
        super().__init__(params, defaults)
        self.objective_fn = objective_fn
        self.f_evals = 0
        self.grad_evals = 0

    def add_param_group(self, param_group):
        """Зарегистрировать параметры и проверить настройки поиска для Wolfe"""
        if self.param_groups:
            raise ValueError("Для общего направления Флетчера–Ривса нужна одна группа параметров")
        super().add_param_group(param_group)

        # создаёт список групп параметров оптимизатора, берёт только первую группу
        group = self.param_groups[0]


        if not math.isfinite(group["lr"]) or group["lr"] <= 0:
            raise ValueError("Начальная длина шага lr должна быть положительной и конечной")
        if not 0 < group["c1"] < group["c2"] < 0.5:
            raise ValueError("Для метода Флетчера–Ривса требуется 0 < c1 < c2 < 0.5")

        # isinstance - проверка, что число целое
        if not isinstance(group["max_line_search"], int) or group["max_line_search"] < 1:
            raise ValueError("max_line_search должен быть положительным целым числом")
        params = group["params"]

        # .strided - используются индексы для поиска в тензоре, то есть тензор плотный
        # p.device != params[0].device то ли же используется устройство для всех парамтеров, что и для первого
        if not params or any(not p.requires_grad or not p.is_floating_point()
                             or p.layout != torch.strided or p.device != params[0].device
                             or p.dtype != params[0].dtype for p in params):
            raise ValueError("Нужны обучаемые вещественные тензоры без специальных схем одного типа и устройства")

    # Временно включаем запись вычислений, чтобы после посчитать производные
    @torch.enable_grad()
    def _eval_loss(self, params, closure):
        self.f_evals += 1

        # closure вызывается, если передавать значение функции явно
        if closure is None:
            # вычисление значения функции потерь
            return self.objective_fn(*params)

        # очищаем прошлые градиенты
        self.zero_grad(set_to_none=True)

        # вызывание closure приводит к подсчёту градиента
        loss = closure()
        self.grad_evals += 1
        return loss

    def _flat_grad(self, params, loss=None):
        """Склеивает все градиенты в один вектор градиента"""

        # при closure (передача функции явно) градиент вычисляется сам в _eval_loss, иначе тут через backward
        if loss is not None:
            self.zero_grad(set_to_none=True)
            loss.backward(inputs=params)
            self.grad_evals += 1
        if all(p.grad is None for p in params):
            raise RuntimeError("Градиенты не найдены. Проверьте зависимость loss от параметров и backward()")
        # Неиспользованный параметр занимает своё место в общем векторе.
        parts = [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                 for p in params]

        # Если только 1 блок параметров (только веса, а не веса и смещения), то записываем напрямую в grad
        grad = parts[0] if len(parts) == 1 else torch.cat(parts)
        # Для FP16/BF16 считаем скалярные произведения и направление в FP32.
        return grad.float() if grad.dtype in (torch.float16, torch.bfloat16) else grad


    # статистический метод - это обычная функция без self, которая лежит внутри класса
    @staticmethod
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

    def _line_search(self, params, closure, direction, value0, slope0, alpha, group):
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
            for _ in range(group["max_line_search"]):

                # Ставим новое управление
                for p, x, d in zip(params, origin, directions):
                    torch.add(x, d, alpha=alpha, out=p)
                loss = self._eval_loss(params, closure)
                value = loss.item()

                # 1-е условие Вольфе
                armijo = value0 + group["c1"] * alpha * slope0
                if not math.isfinite(value) or value > armijo or value > value_lo:
                    hi, value_hi = alpha, value
                    del loss  # освобождаем граф отвергнутой точки до следующего forward
                else:
                    # Для objective_fn обратный проход нужен только после проверки Армихо.
                    grad = self._flat_grad(params, loss if closure is None else None)

                    # Скалярное произведение, говорящее насколько функция растёт или убывает
                    slope = grad.dot(direction).item()

                    # Если 2-е условие удовлетворено, то шаг найден
                    if abs(slope) <= -group["c2"] * slope0:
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

                alpha = self._interpolate(lo, value_lo, slope_lo, hi, value_hi)
                if alpha == lo or alpha == hi:
                    break

            raise RuntimeError("Не удалось подобрать шаг, удовлетворяющий сильным условиям Вольфе")
        except BaseException:
            # параметры откатываются к прошлым значениям
            for p, x, grad in zip(params, origin, original_grads):
                p.copy_(x)
                p.grad = grad
            raise

    # Декоратор отключает автоград
    # Декоратор - функция-обёртка, которая меняет поведение другой функции, не трогая её код
    @torch.no_grad()
    def step(self, closure=None, *, current_loss=None):
        """Один внешний шаг. Возвращает loss и .grad в новой точке

        current_loss позволяет использовать уже вычисленные loss и .grad в x_k
        В частности, результат step можно передать в следующий вызов, если
        функция, параметры и градиенты с момента возврата не изменились
        """
        if closure is None and self.objective_fn is None:
            raise RuntimeError("Передайте objective_fn в конструктор или closure в step")
        group = self.param_groups[0]
        params = group["params"]

        if current_loss is None:

            #если значения не переданы, то считаем значения функции и градиент
            current_loss = self._eval_loss(params, closure)
            grad = self._flat_grad(params, current_loss if closure is None else None)
        else:
            #если значение функции есть, то предполагаем, что и градиент есть и записываем его
            grad = self._flat_grad(params)


        value = current_loss.item()
        grad_norm_sq = grad.dot(grad).item()

        if not math.isfinite(value) or not math.isfinite(grad_norm_sq):
            raise ValueError("В начальной точке нужны конечные значение функции и норма градиента")

        # берём сохранённую историю прошлых итераций
        state = self.state[params[0]]
        #если норма нулевая, то конец
        if grad_norm_sq == 0:
            state.clear()

            # возвращаем значение, а не управление, так как параметры сохраняются pytorch
            return current_loss.detach()

        if "direction" in state:

            # β_k = ||g_k||² / ||g_{k-1}||². История меняется только после принятия шага.
            beta = grad_norm_sq / state["grad_norm_sq"]

            #сохраняем полученное значение
            # направление = -градиент + бета * предыдущий градиент
            direction = state["direction"].to(grad).mul(beta).sub_(grad)

            #скалярное произведение нового направления, скорость роста при новом направлении
            slope = grad.dot(direction).item()
        else:
            #инициализация
            direction, slope = -grad, -grad_norm_sq
        #если новое направление бесконечно или не даёт спуска, отбрасываем его
        if not math.isfinite(slope) or slope >= 0:
            direction, slope = -grad, -grad_norm_sq

        lr = float(group["lr"])
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("Начальная длина шага lr должна быть положительной и конечной")

        #берём длину шага с прошлого направления, если оно есть
        alpha = state["step_size"] if state.get("lr") == lr else lr

        # поиск по условию Wolfe
        loss, alpha = self._line_search(params, closure, direction, value, slope, alpha, group)
        state.update(direction=direction, grad_norm_sq=grad_norm_sq, step_size=alpha, lr=lr)
        return loss
