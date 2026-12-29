import csv

import pytest

from optimization.geometry.grid import FUNCTIONS, calculate, memory_text


def test_sphere_csv(tmp_path):
    result = calculate(FUNCTIONS[2], [(-1, 1, 3), (-2, 2, 5), (-1, 1, 3)])
    assert result.values.shape == (3, 5, 3)
    assert result.point(result.best) == (0, 0, 0)
    assert result.candidates.tolist() == [result.best]
    path = tmp_path / "sphere.csv"
    result.export(path, ["x", "y", "z"])
    with path.open(encoding="utf-8-sig") as file:
        rows = list(csv.reader(file, delimiter=";"))
    assert len(rows) == 46
    assert rows[-1] == ["45", "1,0", "2,0", "1,0", "6,0"]


def test_double_well():
    result = calculate(
        next(f for f in FUNCTIONS if f.name == "Двойная яма"), [(-2, 2, 5)] * 2
    )
    assert result.count == len(result.candidates) == 4


def test_large_grid():
    r = calculate(FUNCTIONS[2], [(-1, 1, 1001)] * 2)
    assert r.values.size == 1_002_001
    assert r.candidates.tolist() == [501000]


def test_grid_limits(monkeypatch):
    monkeypatch.setattr("optimization.geometry.grid.available_ram", lambda: 100)
    with pytest.raises(MemoryError):
        calculate(FUNCTIONS[2], [(-1, 1, 5)] * 2)
    with pytest.raises(ValueError):
        calculate(FUNCTIONS[0], [(-1, 1, 3)] * 3)


def test_progress_and_memory_units():
    updates = []
    calculate(FUNCTIONS[2], [(-1, 1, 501)] * 2, progress=updates.append)
    assert updates[0] == 0 and updates[-1] == 100
    assert len(updates) > 2 and updates == sorted(set(updates))
    assert memory_text(1_500_000_000) == "1,5 ГБ"
    assert memory_text(2_000_000_000_000) == "2 ТБ"
    assert memory_text(10**15) == "1,000e+03 ТБ"
    assert memory_text(10**30) == "1,000e+18 ТБ"


def test_boundary_minima():
    result = calculate(FUNCTIONS[2], [(0, 2, 3), (-3, 3, 4)])
    assert result.boundary_best.tolist() == [1, 2]
    assert not result.candidates.size


def test_cancel_after_progress():
    updates = []
    with pytest.raises(InterruptedError):
        calculate(
            FUNCTIONS[2],
            [(-1, 1, 501)] * 2,
            progress=updates.append,
            cancelled=lambda: any(updates),
        )
    assert 0 < updates[-1] < 100
