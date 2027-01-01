"""Настольный интерфейс анализа геометрии."""

from functools import partial
from math import prod

from PySide6.QtCore import (
    QAbstractListModel,
    QAbstractTableModel,
    QRectF,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from optimization.geometry.grid import (
    FUNCTIONS,
    available_ram,
    calculate,
    memory_plan,
    memory_text,
)
from optimization.gui.styles.theme import STYLE, logo_icon


def label(text, style=""):
    w = QLabel(text)
    w.setObjectName(style)
    return w


def button(text, callback=None, style=""):
    b = QPushButton(text)
    b.setObjectName(style)
    if callback:
        b.clicked.connect(callback)
    return b


def panel(parent, name="card", horizontal=False):
    w = QWidget()
    w.setObjectName(name)
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(w)
    layout.setContentsMargins(22, 14, 22, 14)
    layout.setSpacing(11)
    parent.addWidget(w)
    return layout


class GridProgressBar(QProgressBar):
    def paintEvent(self, event):
        track = QRectF(self.rect())
        radius = track.height() / 2
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#dedbf8"))
            painter.drawRoundedRect(track, radius, radius)
            if self.value() > 0:
                # На первых процентах заливка начинается с круга.
                track.setWidth(max(track.height(), track.width() * self.value() / 100))
                painter.setBrush(QColor("#5046c9"))
                painter.drawRoundedRect(track, radius, radius)


class FunctionSelector(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(QColor("#485572"), 1.5))
            x, y = self.width() - 18, self.height() // 2
            painter.drawLine(x - 4, y - 2, x, y + 2)
            painter.drawLine(x, y + 2, x + 4, y - 2)


class BoundSpinBox(QDoubleSpinBox):
    def textFromValue(self, value):
        return (
            super()
            .textFromValue(value)
            .rstrip("0")
            .removesuffix(self.locale().decimalPoint())
        )


def number(value, integer=False):
    w = QSpinBox() if integer else BoundSpinBox()
    if integer:
        w.setRange(3, 2_147_483_647)
    else:
        w.setDecimals(10)
        w.setRange(-1e10, 1e10)
    w.setValue(value)
    w.setButtonSymbols(QAbstractSpinBox.NoButtons)
    w.setMinimumWidth(80)
    w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    return w


def fmt(v):
    return f"{v:.10g}".replace(".", ",")


class Worker(QThread):
    progress = Signal(int)

    def __init__(self, fn, parent, track=False):
        self.track = track
        super().__init__(parent)
        self.fn = fn
        self.error = None

    def run(self):
        try:
            self.result = (
                self.fn(
                    progress=self.progress.emit, cancelled=self.isInterruptionRequested
                )
                if self.track
                else self.fn()
            )
        except InterruptedError:
            if not self.track:
                self.error = "Запись прервана"
        except (ArithmeticError, ValueError, OSError, MemoryError, RuntimeError) as exc:
            self.error = str(exc)


# Ограничиваем высоту таблицы в пикселях пределами int в Qt.
ROW_WINDOW = 10_000_000


class Values(QAbstractTableModel):
    def __init__(self, result, names):
        super().__init__()
        self.r = result
        self.labels = ["№", *names, "f"]
        self.flat = result.values.ravel()
        self.offset = 0

    def rowCount(self, parent=None):
        return min(ROW_WINDOW, self.flat.size - self.offset)

    def columnCount(self, parent=None):
        return len(self.labels)

    def headerData(self, i, orientation, role):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.labels[i]

    def data(self, index, role):
        i, j = index.row() + self.offset, index.column()
        if role == Qt.BackgroundRole and self.flat[i] == self.flat[self.r.best]:
            return QColor("#e6e3ff")
        if role == Qt.TextAlignmentRole:
            return Qt.AlignCenter
        if role == Qt.DisplayRole:
            if j == 0:
                return str(i + 1)
            return fmt(
                self.flat[i] if j == len(self.labels) - 1 else self.r.point(i)[j - 1]
            )


class Minima(QAbstractListModel):
    result = None

    def reset_result(self, result):
        self.beginResetModel()
        self.result = result
        self.endResetModel()

    def rowCount(self, parent=None):
        if self.result is None or (parent and parent.isValid()):
            return 0
        return len(self.result.candidates) + len(self.result.boundary_best)

    def node(self, row):
        r = self.result
        if row < len(r.boundary_best):
            return int(r.boundary_best[row])
        return int(r.candidates[row - len(r.boundary_best)])

    def data(self, index, role):
        if index.isValid() and role in (Qt.DisplayRole, Qt.ToolTipRole):
            r = self.result
            i = self.node(index.row())
            kind = (
                "Минимум сетки"
                if r.values.flat[i] == r.values.flat[r.best]
                else "Локальный кандидат"
            )
            def format_number(number):
                return f"{number:.4f}".rstrip("0").rstrip(".").replace(".", ",")

            point = "; ".join(map(format_number, r.point(i)))
            value = f"{r.values.flat[i]:.4f}".replace(".", ",")
            return f"{kind}: f({point}) = {value}"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Optimization — Анализ геометрии")
        # Qt reports the work area in logical pixels, excluding the taskbar.
        area = self.screen().availableGeometry()
        height = min(880, area.height() - 56)
        width = min(area.width() - 48, max(960, round(height * 1.25)))
        self.resize(width, height)
        self.move(area.center() - self.rect().center())
        self.setStyleSheet(STYLE)
        self.worker = None
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        # Dynamic side margins must not lock the window to the previous screen width.
        layout.setSizeConstraint(QLayout.SetNoConstraint)
        self.setMinimumSize(680, 480)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = panel(layout, "bar", True)
        bar.setContentsMargins(0, 0, 0, 0)
        self.brand = bar
        icon = logo_icon()
        self.setWindowIcon(icon)
        mark = label("")
        mark.setPixmap(icon.pixmap(74, 74))
        mark.setFixedSize(37, 37)
        mark.setScaledContents(True)
        bar.addWidget(mark)
        bar.addWidget(label("Optimization", "logo"))
        bar.addStretch()
        self.optimization = button("Optimization")
        self.optimization.setEnabled(False)
        self.optimization.setToolTip("Раздел в разработке")
        modes = panel(bar, "modes", True)
        modes.setContentsMargins(4, 4, 4, 4)
        modes.setSpacing(2)
        modes.parentWidget().setFixedHeight(46)
        modes.addWidget(self.optimization)
        active = button("Анализ геометрии", style="active")
        active.setFocusPolicy(Qt.NoFocus)
        modes.addWidget(active)
        self.nav = panel(layout, "bar", True)
        self.nav.addWidget(label("Равномерная сетка", "tab"))
        self.nav.addStretch()
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        scroll.setWidget(body)
        self.pages.addWidget(scroll)
        form = QVBoxLayout(body)
        self.form = form
        form.setContentsMargins(46, 24, 46, 16)
        form.setSpacing(5)
        self.intro = label("Вычисление значений функции на равномерной сетке", "muted")
        form.addWidget(self.intro)
        card = self.card = panel(form)
        top = QHBoxLayout()
        top.setSpacing(24)
        card.addLayout(top)
        left = QVBoxLayout()
        left.setSpacing(6)
        top.addLayout(left, 4)
        self.function = FunctionSelector()
        self.function.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.function.addItems(
            [f.name + (" (n = 2)" if f.fixed else "") for f in FUNCTIONS]
        )
        self.function.setCurrentIndex(2)
        left.addWidget(label("Целевая функция"))
        left.addWidget(self.function)
        self.dimension = QSpinBox()
        self.dimension.setRange(2, 2_147_483_647)
        self.dimension.setButtonSymbols(QAbstractSpinBox.NoButtons)
        left.addSpacing(6)
        left.addWidget(label("Размерность"))
        left.addWidget(self.dimension)
        self.dim_note = label("", "muted")
        self.dim_note.setWordWrap(True)
        left.addWidget(self.dim_note)
        preview = panel(top, "preview")
        top.setStretch(1, 5)
        preview.addWidget(label("Формула функции", "caption"))
        self.formula = label("", "formula")
        self.formula.setAlignment(Qt.AlignCenter)
        self.formula.setWordWrap(True)
        preview.addWidget(self.formula, 1)
        line = label("", "divider")
        self.divider = line
        line.setFixedHeight(1)
        card.addWidget(line)
        card.addWidget(label("Границы по каждой переменной", "heading"))
        card.addWidget(
            label(
                "Общие значения применяются ко всем осям. Обе границы входят в сетку.",
                "muted",
            )
        )
        fields = QGridLayout()
        fields.setHorizontalSpacing(14)
        card.addLayout(fields)
        self.common = [number(-5), number(5), number(101, True)]
        for j, (text, w) in enumerate(
            zip(
                ["Нижняя граница", "Верхняя граница", "Узлов на каждой оси"],
                self.common,
            )
        ):
            fields.addWidget(label(text), 0, j)
            fields.addWidget(w, 1, j)
            fields.setColumnStretch(j, 1)
            w.valueChanged.connect(partial(self.apply_all, j))
        self.toggle = button("", style="toggle")
        self.expand_text = (
            "   Задать границы и число узлов отдельно для каждой переменной"
        )
        self.toggle.setText("▸" + self.expand_text)
        self.toggle.setCheckable(True)
        card.addWidget(self.toggle)
        self.axes = QWidget()
        self.axes.setObjectName("axes")
        self.axis_grid = QGridLayout(self.axes)
        self.rows = []
        card.addWidget(self.axes)
        self.axes.hide()
        self.toggle.toggled.connect(self.expand)
        self.note = label("", "note")
        self.note.setWordWrap(True)
        card.addWidget(self.note)
        form.addStretch()
        self.make_results()
        footer = panel(layout, "bar", True)
        self.footer = footer
        footer.parentWidget().setObjectName("footer")
        self.progress = GridProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(12)
        self.progress.setMinimumWidth(180)
        self.progress.setMaximumWidth(360)
        self.progress.hide()
        footer.addWidget(self.progress, 2)
        self.percent = label("")
        self.percent.hide()
        footer.addWidget(self.percent)
        self.progress.valueChanged.connect(
            lambda value: self.percent.setText(f"{value} %")
        )
        footer.addStretch()
        self.ram_timer = QTimer(self)
        self.ram_timer.timeout.connect(self.refresh_ram)
        self.ram_timer.start(2000)
        self.run_button = button("Рассчитать", self.start, "primary")
        footer.addWidget(self.run_button)
        self.function.currentIndexChanged.connect(self.configure)
        self.dimension.valueChanged.connect(self.configure)
        self.configure()
        self.pages.currentChanged.connect(self.update_layout)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_layout()

    def update_layout(self):
        compact = self.height() < 800
        form_width = 880 if compact else 980
        margin = round(self.width() * 0.04)
        form_pad = max(margin, (self.width() - form_width) // 2)
        result_pad = max(margin, (self.width() - 1230) // 2)
        pad = result_pad if self.pages.currentIndex() else form_pad
        for bar in (self.brand, self.nav, self.footer):
            bar.setContentsMargins(pad, 0, pad, 0)
        self.brand.parentWidget().setFixedHeight(58 if compact else 74)
        self.nav.parentWidget().setFixedHeight(35 if compact else 49)
        self.footer.parentWidget().setFixedHeight(62 if compact else 76)
        self.intro.setVisible(not compact)
        self.divider.setVisible(not compact)
        if self.height() < 650:
            gap, spacing = 6, 5
        elif compact:
            gap, spacing = 14, 10
        else:
            gap, spacing = 16, 13
        self.form.setSpacing(gap)
        self.form.setContentsMargins(form_pad, gap, form_pad, gap)
        self.card.setContentsMargins(20, gap, 20, gap)
        self.card.setSpacing(spacing)
        self.result_layout.setContentsMargins(result_pad, gap, result_pad, gap)
        self.result_layout.setSpacing(gap)

    def expand(self, on):
        self.axes.setVisible(on)
        self.toggle.setText(("▾" if on else "▸") + self.expand_text)

    def configure(self):
        self.fn = FUNCTIONS[self.function.currentIndex()]
        self.dim_note.setText(
            "Размерность фиксирована." if self.fn.fixed else "От 2 переменных."
        )
        self.dimension.setEnabled(not self.fn.fixed)
        if self.fn.fixed:
            self.dimension.setValue(2)
        n = self.dimension.value()
        # Даже минимальная сетка имеет 3**n узлов. Проверяем размерность
        # до создания полей и вычисления потенциально огромных степеней.
        if n >= available_ram().bit_length():
            self.toggle.setEnabled(False)
            self.axes.hide()
            self.estimate()
            return
        self.toggle.setEnabled(True)
        self.axes.setVisible(self.toggle.isChecked())
        while len(self.rows) < n:
            row = len(self.rows)
            widgets = [label(""), number(self.common[0].value()),
                       number(self.common[1].value()), number(self.common[2].value(), True)]
            self.rows.append(widgets)
            for column, widget in enumerate(widgets):
                self.axis_grid.addWidget(widget, row, column)
                if column:
                    widget.valueChanged.connect(self.estimate)
        self.names = (
            ["x", "y"]
            if self.fn.fixed
            else [
                "x" + str(i + 1).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
                for i in range(n)
            ]
        )
        expr = self.fn.formula.replace("Σ", "∑<sub>i=1</sub><sup>n</sup>")
        prefix = "f(x, y)" if self.fn.fixed else "f(x₁, …, xₙ)"
        self.formula.setText(prefix + " = " + expr)
        for i, widgets in enumerate(self.rows):
            if i < n:
                widgets[0].setText(self.names[i])
            for w in widgets:
                w.setVisible(i < n)
        self.estimate()

    def apply_all(self, j, value):
        for widgets in self.rows:
            widgets[j + 1].setValue(value)
        self.estimate()

    def refresh_ram(self):
        if not self.worker and not self.pages.currentIndex():
            self.estimate()

    def estimate(self):
        if self.dimension.value() > len(self.rows):
            self.bounds = []
            self.run_button.setEnabled(False)
            self.note.setText(
                '<b style="color:#bf1527">Недостаточно ОЗУ даже для трёх узлов на каждой оси. '
                'Уменьшите размерность.</b>'
            )
            return
        self.bounds = [
            tuple(w.value() for w in row[1:])
            for row in self.rows[: self.dimension.value()]
        ]
        total = prod(m for a, b, m in self.bounds)
        bad = next(
            (self.names[i] for i, (a, b, _) in enumerate(self.bounds) if a >= b), None
        )
        size, required = memory_plan(tuple(m for _, _, m in self.bounds))
        free = available_ram()
        quantity = f"{total:,}".replace(",", " ") if total < 10**13 else f"{total:.3e}"
        msg = f"{quantity} узлов · Для расчёта требуется ~ {memory_text(required)} · Доступно {memory_text(free)}"
        if bad:
            msg = f"{bad} — нижняя граница должна быть меньше верхней."
        elif required > free:
            msg += (
                '<br><b style="color:#bf1527">Недостаточно ОЗУ для '
                + ("массива значений." if size > free else "массива и рабочих данных.")
                + " Уменьшите сетку или освободите память.</b>"
            )
        self.note.setText(msg)
        self.run_button.setEnabled(not bad and required <= free)
        return total, msg

    def make_results(self):
        view = QWidget()
        self.pages.addWidget(view)
        box = QVBoxLayout(view)
        self.result_layout = box
        box.setContentsMargins(26, 18, 26, 18)
        box.setSpacing(14)
        bar = QHBoxLayout()
        box.addLayout(bar)
        self.heading = label("", "heading")
        self.heading.setWordWrap(True)
        bar.addWidget(self.heading)
        bar.addStretch()
        bar.addWidget(button("К минимуму", self.jump))
        bar.addWidget(button("Сохранить CSV", self.export))
        self.summary = label("", "note")
        self.summary.setWordWrap(True)
        box.addWidget(self.summary)
        self.analysis = label("", "muted")
        self.analysis.setWordWrap(True)
        box.addWidget(self.analysis)
        self.minima = FunctionSelector()
        self.minima_model = Minima(self.minima)
        self.minima.setModel(self.minima_model)
        self.minima.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.minima.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.minima.activated.connect(
            lambda row: self.go_to(self.minima_model.node(row))
        )
        box.addWidget(self.minima)
        self.table = QTableView()
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setMinimumSectionSize(115)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollPerItem)
        self.table.verticalScrollBar().valueChanged.connect(self.scroll_window)
        box.addWidget(self.table, 1)

    def scroll_window(self, value):
        model = self.table.model()
        if not model or model.flat.size <= ROW_WINDOW:
            return
        bar = self.table.verticalScrollBar()
        if (value == 0 and model.offset) or (
            value == bar.maximum() and model.offset + ROW_WINDOW < model.flat.size
        ):
            self.move_window(model.offset + value)

    def move_window(self, node):
        model = self.model
        offset = max(0, min(node - ROW_WINDOW // 2, model.flat.size - ROW_WINDOW))
        if offset != model.offset:
            bar = self.table.verticalScrollBar()
            bar.valueChanged.disconnect(self.scroll_window)
            try:
                model.beginResetModel()
                model.offset = offset
                model.endResetModel()
                bar.setValue(node - offset)
            finally:
                bar.valueChanged.connect(self.scroll_window)

    def jump(self):
        self.go_to(self.result.best)

    def go_to(self, node):
        self.move_window(node)
        i = node - self.model.offset
        self.table.selectRow(i)
        self.table.scrollTo(self.model.index(i, 0), QAbstractItemView.PositionAtCenter)

    def export(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить все узлы",
            f"{self.fn.name}_{len(self.names)}D.csv",
            "CSV (*.csv)",
        )
        if path:
            self.work(partial(self.result.export, path, self.names))

    def start(self):
        if self.worker:
            if self.worker.track:
                self.worker.cancelled = True
                self.worker.requestInterruption()
                self.run_button.setEnabled(False)
            return
        if self.pages.currentIndex():
            self.table.setModel(None)
            self.minima_model.reset_result(None)
            self.model = self.result = None
            self.pages.setCurrentIndex(0)
            self.run_button.setText("Рассчитать")
            self.estimate()
            return
        self.estimate()
        if self.run_button.isEnabled():
            self.work(partial(calculate, self.fn, self.bounds), track=True)

    def work(self, fn, track=False):
        self.pages.setEnabled(False)
        self.worker = Worker(fn, self, track)
        self.worker.cancelled = False
        self.run_button.setEnabled(track)
        if track:
            self.run_button.setText("Отменить")
            self.progress.setValue(0)
            self.progress.show()
            self.percent.show()
            self.worker.progress.connect(self.progress.setValue)
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def finished(self):
        w = self.worker
        self.worker = None
        self.progress.hide()
        self.percent.hide()
        w.deleteLater()
        self.pages.setEnabled(True)
        self.run_button.setEnabled(True)
        if w.track:
            self.run_button.setText("Рассчитать")
        if w.cancelled or w.error is not None:
            if w.track:
                self.estimate()
            if not w.cancelled:
                QMessageBox.warning(self, "Ошибка", w.error)
            return
        if not w.track:
            return
        r = self.result = w.result
        self.model = Values(r, self.names)
        self.table.setModel(self.model)
        self.heading.setText(f"{self.fn.name}  ·  n = {len(self.names)}")
        point = "; ".join(map(fmt, r.point(r.best)))
        self.summary.setText(
            f"Минимум на сетке   {fmt(r.values.flat[r.best])}    ·    Узлов с этим значением   {r.count}\nОдин из лучших узлов   ({point})"
        )
        text = f"Внутренних кандидатов в локальные минимумы по всем соседям — {len(r.candidates)}."
        self.analysis.setText(text)
        self.minima_model.reset_result(r)
        self.minima.setPlaceholderText(
            f"Все минимумы и кандидаты · {self.minima.count()}"
        )
        self.minima.setCurrentIndex(-1)
        self.pages.setCurrentIndex(1)
        self.run_button.setText("Очистить")

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
        else:
            super().closeEvent(event)
