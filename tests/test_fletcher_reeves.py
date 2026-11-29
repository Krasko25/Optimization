import copy
import unittest

import numpy as np
import torch

from optimization.optimizers.fletcher_reeves import FletcherReeves
from optimization.runner import run_optimization


class FletcherReevesTest(unittest.TestCase):
    # Проверяет направление Флетчера–Ривса, сильные условия Вольфе и сходимость на функции Розенброка
    def test_rosenbrock_directions_and_wolfe_conditions(self):
        # Функция Розенброка с известным минимумом в точке (1, 1)
        def objective(x):
            return (1 - x[0]).square() + 100 * (x[1] - x[0].square()).square()

        # Аналитический градиент для независимой проверки результата backward()
        def gradient(x):
            residual = x[1] - x[0].square()
            return torch.stack((2 * (x[0] - 1) - 400 * x[0] * residual, 200 * residual))

        x = torch.tensor([-1.2, 1.0], dtype=torch.float64, requires_grad=True)
        optimizer = FletcherReeves([x], objective_fn=objective)
        group = optimizer.param_groups[0]
        loss = None
        old_grad = None
        for _ in range(200):
            # step меняет x на месте, поэтому сохраняем исходную точку
            start = x.detach().clone()
            grad = gradient(start)

            # На первом шаге берём антиградиент, далее используем формулу Флетчера–Ривса
            if old_grad is None:
                direction = -grad
            else:
                beta = grad.dot(grad) / old_grad.dot(old_grad)
                direction = beta * direction - grad
            loss = optimizer.step(current_loss=loss)
            alpha = optimizer.state[x]["step_size"]

            # Отрицательное скалярное произведение означает спуск вдоль направления
            slope = grad.dot(direction).item()
            self.assertLess(slope, 0)
            torch.testing.assert_close(x, start + alpha * direction)

            # Проверяем достаточное убывание (Армихо) и сильное условие кривизны Вольфе
            self.assertLessEqual(loss.item(), objective(start).item() + group["c1"] * alpha * slope)
            new_grad = gradient(x.detach())
            self.assertLessEqual(abs(new_grad.dot(direction).item()), -group["c2"] * slope)

            # В x.grad должен остаться градиент принятой точки
            torch.testing.assert_close(x.grad, new_grad)
            if new_grad.norm() < 1e-8:
                break
            old_grad = grad

        torch.testing.assert_close(x, torch.ones_like(x), atol=1e-7, rtol=0)
        self.assertLess(optimizer.grad_evals, optimizer.f_evals)

    # Проверяет достижение минимума квадратичной функции через runner и точность его счётчиков
    def test_runner_reuses_gradient_on_quadratic(self):
        # Считаем фактические вызовы независимо от счётчиков оптимизатора и runner
        calls = {"f": 0, "grad": 0}
        weights = torch.tensor([2.0, 5.0], dtype=torch.float64)

        def count_grad(grad):
            calls["grad"] += 1

        def objective(x):
            calls["f"] += 1
            loss = 0.5 * x.dot(weights * x)
            # Обработчик срабатывает, когда обратный проход достигает loss
            loss.register_hook(count_grad)
            return loss

        x, hist = run_optimization(
            FletcherReeves, np.array([2., -1.]), objective, u_star_np=np.zeros(2),
            tol_dist=1e-12, num_iters=5, c1=8e-9, c2=0.1, max_line_search=25,
        )
        # Для этой квадратичной задачи ожидаем минимум в нуле за два шага
        np.testing.assert_allclose(x, 0, atol=1e-12)
        self.assertEqual(hist["iters"], 2)
        self.assertEqual((hist["f_evals"], hist["grad_evals"]), (calls["f"], calls["grad"]))
        # Часть проб можно отклонить по значению функции до вызова backward()
        self.assertLess(calls["grad"], calls["f"])

    # Проверяет, что поиск через closure увеличивает шаг и корректно обрабатывает несколько тензоров
    def test_closure_expands_step_and_handles_multiple_tensors(self):
        x = torch.tensor([2.0], requires_grad=True)
        y = torch.tensor(-3.0, requires_grad=True)
        # Параметр без градиента ставим между используемыми, чтобы проверить их порядок
        unused = torch.tensor(4.0, requires_grad=True)
        optimizer = FletcherReeves([x, unused, y], lr=0.01)

        def closure():
            optimizer.zero_grad()
            loss = 0.5 * (x.square().sum() + y.square())
            loss.backward()
            return loss

        loss = optimizer.step(closure)
        # Стартовая проба мала, поэтому поиск должен увеличить шаг
        self.assertGreater(optimizer.state[x]["step_size"], 0.01)
        self.assertLessEqual(loss.item(), 0.065)
        self.assertEqual(unused.item(), 4.0)
        self.assertIsNone(unused.grad)
        # Для суммы квадратов с коэффициентом 1/2 градиенты равны самим параметрам
        torch.testing.assert_close(x.grad, x)
        torch.testing.assert_close(y.grad, y)
        # В этом closure каждый вызов функции включает backward()
        self.assertEqual(optimizer.f_evals, optimizer.grad_evals)

    # Проверяет откат после неудачного поиска и продолжение работы из сохранённого состояния
    def test_rollback_and_checkpoint(self):
        weights = torch.tensor([2., 5.], dtype=torch.float64)

        def objective(x):
            return 0.5 * x.dot(weights * x)

        x = torch.tensor([2., -1.], dtype=torch.float64, requires_grad=True)
        optimizer = FletcherReeves([x], objective_fn=objective)
        loss = optimizer.step()
        # Копируем параметры, градиент и историю после успешного шага для проверки отката
        start, grad = x.detach().clone(), x.grad.clone()
        checkpoint = copy.deepcopy(optimizer.state_dict())

        # Слишком большая проба при лимите в одну попытку вызывает ошибку поиска
        optimizer.param_groups[0].update(lr=1000., max_line_search=1)
        with self.assertRaisesRegex(RuntimeError, "Вольфе"):
            optimizer.step(current_loss=loss)
        torch.testing.assert_close(x, start)
        torch.testing.assert_close(x.grad, grad)
        torch.testing.assert_close(optimizer.state[x], checkpoint["state"][0])

        # Следующий шаг сравниваем с шагом нового оптимизатора из сохранённого состояния
        y = start.clone().requires_grad_()
        restored = FletcherReeves([y], objective_fn=objective)
        restored.load_state_dict(checkpoint)
        optimizer.param_groups[0].update(lr=1., max_line_search=25)
        torch.testing.assert_close(optimizer.step(current_loss=loss), restored.step())
        torch.testing.assert_close(x, y)

    # Проверяет, что в точке с нулевым градиентом оптимизатор пропускает поиск шага
    def test_stationary_point(self):
        # В минимуме x^2 градиент нулевой, поэтому поиск шага не требуется
        x = torch.tensor(0.0, requires_grad=True)
        optimizer = FletcherReeves([x], objective_fn=torch.square)
        self.assertEqual(optimizer.step().item(), 0.0)
        self.assertEqual((optimizer.f_evals, optimizer.grad_evals), (1, 1))
        self.assertFalse(optimizer.state[x])
