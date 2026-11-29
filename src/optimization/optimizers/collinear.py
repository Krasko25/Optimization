import math
import torch
from torch.optim import Optimizer

from ._wolfe import strong_wolfe


class CollinearGradients(Optimizer):
    """
    Параметры
    ---------
    objective_fn :
        loss_fn(u). Если None — нужно передать closure
    lr : float
        Множитель шага, в этом методе он не нужен, так что это просто заглушка
    c1 : float
        Точность коллинеарности (по умолчанию 1e-8)
    c2 : float
        Параметр ограничения числа подитераций (по умолчанию 4.0)
    delta0 : float
        Начальный радиус окрестности (по умолчанию 1e-5)
    h0 : float
        Шаг конечных разностей (по умолчанию 1e-8)
    l_max_cap : int
        Жёсткий потолок на число CG-подитераций (по умолчанию 1000)
    record_history : bool
        Сохранять диагностику внешних и внутренних шагов (по умолчанию True)

    https://tolstykh.com/docs/%D0%9F%D1%83%D0%B1%D0%BB%D0%B8%D0%BA%D0%B0%D1%86%D0%B8%D0%B8/Collinear%20Gradients%20Method%20for%20Minimizing%20Smooth%20Functions.pdf
    """

    def __init__(self, params, lr=1.0, objective_fn=None,
                 c1=1e-8, c2=4.0, delta0=1e-5,
                 h0=1e-8, l_max_cap=1000, *, record_history=True):
        if lr < 0.0:
            raise ValueError(f"Шаговый множитель не может быть отрицательным {lr}")
        if not math.isfinite(h0) or h0 <= 0:
            raise ValueError("Шаг конечных разностей h0 должен быть положительным и конечным")
        defaults = dict(lr=lr)

        # возвращает прокси на родительский класс, чтобы были param_groups, state, zero_grad
        super().__init__(params, defaults)

        self.debug_history = []
        self.record_history = record_history
        self.objective_fn = objective_fn
        self.c1 = c1
        self.c2 = c2
        self.delta0 = delta0
        # Адаптивный радиус окрестности
        self.delta_k = delta0
        # Норма градиента в предыдущей внешней итерации
        self.prev_grad_norm = None

        self.h0 = h0
        self.l_max_cap = l_max_cap

        # Счётчики в дополнение к счётчикам runner'а
        self.f_evals = 0
        self.grad_evals = 0

    def step_from_loss(self, loss, objective_fn):
        """Использовать готовые loss и .grad. Вернуть loss новой точки, если уже вычислен её градиент."""
        if self.objective_fn is None:
            self.objective_fn = objective_fn
        return self.step(current_loss=loss)

    # сплющивание всех параметров в один плоский список
    # нужен так как pytorch работает с группами параметров, а МКГ с одним вектором u
    def _params_list(self):
        result = []
        # разные группы нужны, когда, например, разный lr к разным слоям нейросети
        for group in self.param_groups:  # одна группа (словарь)
            for param in group['params']:  # один тензор из этой группы
                result.append(param)
        return result

    # Превращение списка тензоров в вектор чисел
    def _get_flat(self, params):
        result = []
        # проходим по плоскому списку всех тензоров, который вернул _params_list
        for param in params:
            # .reshape(-1) — вытягиваем тензор любой формы (матрицу, куб) в одномерный вектор
            flat_param = param.data.reshape(-1)
            result.append(flat_param)
        # torch.cat cклеивает список одномерных векторов в один вектор u
        return torch.cat(result)

    # раскладывание плоского вектора u обратно по тензорам
    # flat куда попадает аргумент при вызове
    def _set_flat(self, flat, params):
        if len(params) == 1:
            params[0].copy_(flat.view_as(params[0]))
            return
        offset = 0  # текущая позиция (сдвиг) в плоском векторе
        for param in params:
            numEl = param.numel()  # сколько элементов в этом конкретном тензоре

            # flat[offset : offset + numel] — вырезаем из плоского вектора кусок нужной длины
            # .view_as(param) — превращаем этот одномерный кусок обратно в матрицу/тензор нужной формы
            # .copy_() — копируем значения прямо в param.data, не создавая новый тензор
            param.data.copy_(flat[offset: offset + numEl].view_as(param))

            offset += numEl  # сдвигаем позицию для следующего тензора

    # склеивание всех градиентов в один плоский вектор
    def _get_flat_grad(self, params, grads):
        if len(grads) == 1 and grads[0] is not None:
            return grads[0].reshape(-1)
        # Если список градиентов пустой или ни один параметр не получил градиент,
        # без градиента МКГ не может сделать шаг, поэтому выбрасываем ошибку
        if all(g is None for g in grads):
            raise RuntimeError("Градиенты не найдены — вызовите backward()")
        result = []
        for param, grad in zip(params, grads):
            # если градиент для этого тензора еще не вычислен ,
            # то оставляем на его месте нули, чтобы сохранить размерность вектора
            if grad is not None:
                # param.grad — это тензор градиента той же формы, что и param
                # .reshape(-1) — вытягиваем его в одномерный вектор
                flat_grad = grad.reshape(-1)
                result.append(flat_grad)
            else:
                result.append(torch.zeros_like(param).reshape(-1))

        # torch.cat — склеивает все одномерные вектора градиентов в один
        return torch.cat(result)

    # вычисление градиента в произвольной точке u_flat
    def _eval_grad(self, u_flat, params, closure):
        """Вычислить ∇J в u_flat. Считает f_evals и grad_evals."""

        # ставим параметры pytorch в нужную точку u_flat
        # внутри _set_flat происходит копирование значений
        self._set_flat(u_flat, params)
        loss = self._eval_loss(params, closure)
        grads = self._loss_grads(loss, params, closure)

        # возвращаем градиент в виде плоского вектора
        return self._get_flat_grad(params, grads)

    def _eval_loss(self, params, closure):
        # включаем режим autograd
        # нужен так как метод step() внутри которого вызывается МКГ обернут в @torch.no_grad(),
        # чтобы не строить граф для математических операций. Но для вычисления градиента
        # функции потерь граф нужен, поэтому мы принудительно его включаем
        with torch.enable_grad():
            if closure is not None:
                self.zero_grad(set_to_none=True)
            # вычисляем значение функции потерь
            loss = self.objective_fn(*params)
        self.f_evals += 1
        if closure is not None and any(p.grad is not None for p in params):
            self.grad_evals += 1  # closure уже выполнил backward()
        return loss

    def _loss_grads(self, loss, params, closure):
        if closure is not None and any(p.grad is not None for p in params):
            return tuple(p.grad for p in params)
        # используем torch.autograd.grad, а не loss.backward()
        # так как история градиента тут не нужна и избавление от записи ускорит метод
        self.grad_evals += 1
        return torch.autograd.grad(loss, params, allow_unused=True)

    # вычисление невязки коллинеарности r(u) (формула 6 из статьи)
    def _residue(self, u_flat, grad_k, grad_k_unit, params, closure):
        """
        Возвращает (∇J(u), r(u)) — градиент и невязку коллинеарности.

        grad_k_unit = grad_k / ||grad_k|| передаётся снаружи: это инвариант
        относительно точки u, поэтому вычисляется один раз в step(),
        а не на каждом вызове _residue.
        """
        grad_u = self._eval_grad(u_flat, params, closure)

        # .item() здесь всё равно нужен — ниже проверяем на 0 (Python-bool)
        gn_val = grad_u.norm().item()

        # защита от деления на ноль
        if gn_val < 1e-300:
            # torch.zeros_like создаёт такой же тензор, но заполненный нулями
            return grad_u, torch.zeros_like(grad_u)

        # вычисляем знак скалярного произведения двух градиентов
        # s = 1, если градиенты сонаправлены (угол < 90 градусов)
        # s = -1, если градиенты противоположно направлены (угол > 90 градусов)
        # что важно для поиска прямой, проходящей через оптимум
        s = 1.0 if torch.dot(grad_u, grad_k).item() >= 0 else -1.0

        # формула (6) из статьи:
        # r(u) = s * grad_u / ||grad_u|| - grad_k / ||grad_k||
        # если градиенты коллинеарны (сонаправлены или противоположны), то r = 0
        # если они перпендикулярны, то ||r|| = sqrt(2)
        scalar = s / gn_val
        r = grad_u * scalar - grad_k_unit

        return grad_u, r

    # ------------------------------------------------------------------
    # Внешний шаг
    # ------------------------------------------------------------------
    # отключает построение вычисл графа autograd для операций внутри след. функции
    @torch.no_grad()    # Публичный метод, который вызывается извне (например, из runner.py)
    def step(self, closure=None, *, current_loss=None):
        """Это "обертка" над _step_impl, которая решает вопросы совместимости и безопасности.

        current_loss и .grad относятся к исходной точке. Если поиск Вольфе
        вычислил loss и градиент в принятой точке, вернём loss для runner.
        """
        # защита от отсутствия функции
        if self.objective_fn is None and closure is None:
            raise RuntimeError(
                "МКГ требует objective_fn (в __init__) "
                "или closure (в step)"
            )
        original_fn = self.objective_fn
        # получаем список тензоров один раз для всех проб внешнего шага
        params = self._params_list()
        # берем текущую точку u^k в виде плоского вектора
        u_k = self._get_flat(params)
        initial_grads = tuple(p.grad for p in params)

        # МКГ внутри _eval_grad ожидает функцию,
        # которая принимает аргументы (*args). closure() обычно аргументов не принимает
        # lambda *args: closure() позволяет игнорировать аргументы и просто вызвать closure
        if closure is not None and original_fn is None:
            self.objective_fn = lambda *args: closure()
        else:
            closure = None

        accepted_loss = None
        try:
            accepted_loss = self._step_implementation(u_k, params, closure, current_loss)  # вся математика МКГ
        except BaseException:
            self._set_flat(u_k, params)
            raise
        finally:
            if closure is not None and accepted_loss is None:
                for p, grad in zip(params, initial_grads):
                    p.grad = grad
            # возвращаем objective_fn в исходное состояние.
            self.objective_fn = original_fn
        return accepted_loss


    def _step_implementation(self, u_k, params, closure, current_loss):
        """
        Основная математика МКГ: одна внешняя итерация
        Состоит из двух этапов:
        1) Поиск точки u_k_star в окрестности u_k, где градиент коллинеарен исходному
        2) Вычисление направления d_k и шага b_k, ведущих к оптимуму, и обновление параметров
        """
        debug_start_f = self.f_evals
        debug_start_grad = self.grad_evals

        outer_iteration = len(self.debug_history) + 1

        grads = tuple(p.grad for p in params)
        base_loss = current_loss
        if (closure is not None and current_loss is None) or all(g is None for g in grads):
            base_loss = self._eval_loss(params, closure)
            grads = self._loss_grads(base_loss, params, closure)
        grad_k = self._get_flat_grad(params, grads)
        grad_k_norm = grad_k.norm()
        grad_k_norm_val = grad_k_norm.item()

        if grad_k_norm_val < 1e-30:
            return

        # grad_k_unit — инвариант относительно точки u
        # Вычисляем один раз здесь, чтобы не делать grad_k / grad_k_norm
        # на каждом вызове _residue
        grad_k_unit = grad_k / grad_k_norm

        n = u_k.numel()

        eps = torch.finfo(u_k.dtype).eps
        delta_m = 1e5 * eps * self.delta0

        # Адаптация радиуса между внешними итерациями (формула 11)
        delta_k = self.delta_k
        if self.prev_grad_norm is not None:
            ratio = grad_k_norm_val / self.prev_grad_norm

            delta_k = max(
                min(self.delta_k * ratio, self.delta0),
                delta_m
            )

        u_k_l = torch.sign(grad_k).mul_(delta_k / math.sqrt(n)).add_(u_k)

        # Начальная невязка
        # _residue возвращает градиент и невязку
        grad_k_l, r_l = self._residue(u_k_l, grad_k, grad_k_unit, params, closure)

        # храним квадрат нормы невязки
        # torch.dot быстрее (a * b).sum() — без промежуточного тензора
        r_l_norm_sq = torch.dot(r_l, r_l)

        # начальное направление CG — антиградиент невязки
        p_cg = -r_l

        # Настройка лимитов

        # ограничение числа подитераций по формуле: l_max = c2 * ln(n) * |ln(c1)|
        # При n=1 достаточно проверить коллинеарность в первой точке.
        # При c1=0 используем потолок, чтобы не вычислять ln(0).
        # l_max_cap страховка от экстремальных настроек
        l_max = self.l_max_cap
        if self.c1 > 0:
            l_max = min(l_max, max(1, int(self.c2 * math.log(n) * abs(math.log(self.c1)))))

        # порог остановки по точности коллинеарности — константа, не зависит от итерации,
        # поэтому вычисляем один раз до цикла
        c1_sqrt2 = self.c1 * math.sqrt(2)

        u_k_star = u_k_l
        grad_k_star = grad_k_l


        # поиск коллинеарной точки
        residual_history = []

        stop_reason = "Достигнут лимит подитераций l_max"
        inner_iterations = 0
        successful_iterations = 0
        r_norm = math.sqrt(r_l_norm_sq.item())
        previous_norm = None
        probe_length = self.h0

        # цикл метода сопряженных градиентов на невязке r(u)
        for l in range(1, l_max + 1):

            inner_iterations = l

            # УСЛОВИЕ ОСТАНОВКИ 1: достигли нужной точности коллинеарности
            # ||r|| <= c1 * sqrt(2)
            if r_norm <= c1_sqrt2:
                stop_reason = "Достигнута точность коллинеарности"
                break
            if l == l_max:
                break
            if previous_norm is not None and abs(r_norm - previous_norm) <= self.c1 * r_norm:
                stop_reason = "Стагнация нормы невязки"
                break

            # УСЛОВИЕ ОСТАНОВКИ 2: вышли за минимальный радиус окрестности
            if (u_k_l - u_k).norm().item() < delta_m:
                stop_reason = "Достигнут минимальный радиус"
                break

            # УСЛОВИЕ ОСТАНОВКИ 3: направление МКГ выродилось (почти нулевое)
            p_norm_val = p_cg.norm().item()
            if p_norm_val < 1e-30:
                stop_reason = "Выродилось направление МКГ"
                break

            # формула 9
            last_probe = None
            while True:
                h = probe_length / p_norm_val
                u_pert = torch.add(u_k_l, p_cg, alpha=h)
                if last_probe is None or not torch.equal(u_pert, last_probe):
                    _, r_pert = self._residue(u_pert, grad_k, grad_k_unit, params, closure)
                    # скалярное произведение <p, Hp>
                    pHp = torch.dot(p_cg, r_pert.sub_(r_l)).item() / h
                    if pHp != 0:
                        break
                    last_probe = u_pert
                # защита от деления на ноль
                # GetDirection повторяет разность с десятикратным шагом.
                # Ограничиваем рост h, если невязка постоянна во всей окрестности.
                max_probe = max(delta_k, 10 * self.h0)
                if probe_length >= max_probe:
                    break
                probe_length = min(10 * probe_length, max_probe)
            if pHp == 0:
                stop_reason = "Нулевая кривизна невязки"
                break

            # шаг МКШ (формула 8)
            # τ - длина шага
            tau = r_l_norm_sq / pHp  # оптимальный шаг МКГ
            u_k_l = torch.addcmul(u_k_l, p_cg, tau)

            # новая невязка
            grad_k_l, r_l_new = self._residue(u_k_l, grad_k, grad_k_unit, params, closure)
            r_l_new_norm_sq = torch.dot(r_l_new, r_l_new)

            # сохраняем эту точку как "лучшую"
            u_k_star = u_k_l
            grad_k_star = grad_k_l

            # Обновление направления МКГ (формула Флетчера-Ривса)
            # рестарт каждые n итераций (защита от потери сопряженности из-за шума конечных разностей)
            if (l + 1) % n == 0:
                p_cg = -r_l_new  # сброс на обычный градиентный спуск
            else:
                beta_tensor = r_l_new_norm_sq / r_l_norm_sq.clamp_min(1e-300)
                p_cg.mul_(beta_tensor).sub_(r_l_new)

            r_l = r_l_new  # обновляем невязку
            r_l_norm_sq = r_l_new_norm_sq

            previous_norm, r_norm = r_norm, math.sqrt(r_l_norm_sq.item())
            if self.record_history:
                residual_history.append(r_norm)

            successful_iterations += 1

        # Сохраняем диагностику
        debug = {
            "outer_iteration": outer_iteration,
            "inner_iterations": inner_iterations,
            "successful_iterations": successful_iterations,
            "f_evals": self.f_evals - debug_start_f,
            "grad_evals": self.grad_evals - debug_start_grad,
            "residual": r_norm,
            "stop_reason": stop_reason,
            "l_max": l_max,
            "residual_history": residual_history,
        }

        # Направление и шаг

        # направление d_k — это вектор из текущей точки в найденную коллинеарную точку
        d_k = u_k_star - u_k

        # если точка не сдвинулась (направление нулевое)
        d_norm = d_k.norm().item()

        # Вычисление оптимального шага b_k (формула 5)
        # b_k = 1 / (1 - <∇J(u^k_star), d^k> / <∇J(u^k), d^k>)
        # это минимум параболы f(u^k + b*d^k) вдоль направления d_k
        num = torch.dot(grad_k, d_k).item()
        curvature = torch.dot(grad_k_star - grad_k, d_k).item()

        # защита от деления на ноль
        if d_norm < 1e-30 or curvature == 0 or num == 0:
            self._set_flat(u_k, params)
            if self.record_history:
                self.debug_history.append(debug)
            return

        b_k = -num / curvature

        # внешний множитель шага
        lr = self.param_groups[0]['lr']
        step_size = lr * b_k
        grad_step_dot = step_size * num
        final_size = step_size
        accepted_loss = None

        # ПРОЦЕДУРА GETSTEP (принудительный спуск)
        # проверяем, что мы движемся в сторону УБЫВАНИЯ функции
        # скалярное произведение <-grad_k, step_vec> должно быть положительным (угол < 90 градусов)
        if grad_step_dot > 0:
            # если мы движемся в гору — переворачиваем направление
            self._set_flat(u_k, params)
            if base_loss is None:
                base_loss = self._eval_loss(params, closure)
            accepted_grads = None

            def flat_grad(loss):
                nonlocal accepted_grads
                accepted_grads = self._loss_grads(loss, params, closure)
                return self._get_flat_grad(params, accepted_grads)

            loss, alpha = strong_wolfe(
                params, -step_size * d_k, base_loss.item(), -grad_step_dot, 1.0,
                lambda: self._eval_loss(params, closure), flat_grad,
                c1=1e-4, c2=0.1, max_line_search=25,
            )
            final_size = -step_size * alpha
            if current_loss is not None:
                accepted_loss = loss
                for p, grad in zip(params, accepted_grads):
                    p.grad = grad
        else:
            # обновление параметров
            # u^{k+1} = u^k + b^k * d^k
            u_new = torch.add(u_k, d_k, alpha=step_size)

            # раскладываем плоский вектор обратно по pytorch-тензорам
            self._set_flat(u_new, params)

        if self.record_history:
            debug["outer_step"] = {
                "grad_k_norm": grad_k_norm_val,
                "grad_k_star_norm": grad_k_star.norm().item(),
                "d_k_norm": d_norm,
                "num": num,
                "den": torch.dot(grad_k_star, d_k).item(),
                "b_k": b_k,
                "step_norm": abs(step_size) * d_norm,
                "grad_step_dot": grad_step_dot,
                "final_step_norm": abs(final_size) * d_norm,
                "final_grad_step_dot": final_size * num,
            }
            debug.update(f_evals=self.f_evals - debug_start_f, grad_evals=self.grad_evals - debug_start_grad)
            self.debug_history.append(debug)

        # Сохраняем норму градиента текущей внешней точки
        # для адаптации delta на следующей внешней итерации
        self.prev_grad_norm = grad_k_norm_val
        self.delta_k = delta_k
        return accepted_loss
