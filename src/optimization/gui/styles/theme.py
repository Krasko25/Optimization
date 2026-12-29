"""Визуальная тема настольного приложения."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer


def logo_icon():
    svg = b"""<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
    <rect width="40" height="40" rx="11" fill="#5147cd"/>
    <g stroke="white" fill="none" transform="rotate(-35 20 20)" stroke-width="1.7">
    <ellipse cx="20" cy="20" rx="16" ry="10"/><ellipse cx="20" cy="20" rx="11" ry="6.5"/>
    <ellipse cx="20" cy="20" rx="5.5" ry="3"/></g></svg>"""
    image = QPixmap(148, 148)
    image.fill(Qt.transparent)
    with QPainter(image) as painter:
        QSvgRenderer(svg).render(painter)
    return QIcon(image)


STYLE = """
QWidget {font:15px "Segoe UI";color:#1b263b;background:#f5f7fb}
QLabel, QLineEdit {background:transparent}
QWidget#bar,QWidget#footer,QWidget#card,QWidget#axes {background:white}
QWidget#bar {border-bottom:1px solid #dce1ec}
QWidget#footer {border-top:1px solid #dce1ec}
QWidget#card {border:1px solid #dce1ec;border-radius:13px}
QLabel#logo {font-size:21px;font-weight:700}
QLabel#title {font-size:26px;font-weight:700}
QLabel#heading {font-size:19px;font-weight:650}
QLabel#muted {color:#586880;font-size:14px}
QLabel#divider {background:#dce1ec}
QLabel#tab {font-size:14px;font-weight:600;color:#5046c9;border-bottom:3px solid #5046c9}
QLabel#note {color:#41389a;background:#edecff;border-radius:9px;padding:13px 16px}
QWidget#preview {background:#f6f5ff;border:1px solid #e6e3fc;border-radius:12px}
QLabel#caption {font-size:13px;color:#5046c9;font-weight:600}
QLabel#formula {font:italic 24px "Cambria";color:#1b263b}
QPushButton,QSpinBox,QDoubleSpinBox,QComboBox {background:white;border:1px solid #cfd6e3;border-radius:8px;padding:8px 13px;min-height:23px}
QPushButton {font-weight:600;color:#5046c9}
QPushButton#toggle {color:#1b263b;text-align:left;padding:13px 20px;border-radius:11px}
QPushButton:hover,QPushButton#toggle:hover {background:#f1f0ff;border-color:#b9b3ed}
QPushButton#primary {background:#5046c9;color:white;padding:11px 26px;border:0}
QPushButton#primary:hover {background:#39329f}
QPushButton#primary:disabled,QSpinBox:disabled {background:#eef1f6;color:#67758c}
QWidget#modes {background:#eef1f7;border-radius:10px}
QWidget#modes QPushButton {border:none;font-size:14px;min-height:21px}
QWidget#modes QPushButton:disabled {background:transparent;color:#7a8497}
QPushButton#active {background:white;color:#5046c9}
QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus {border-color:#6053cd}
QComboBox QAbstractItemView,QTableView {background:white;selection-background-color:#5549c9;selection-color:white}
QComboBox QAbstractItemView::item {min-height:30px}
QTableView {border:1px solid #dde2ed;alternate-background-color:#f8f9fd}
QHeaderView::section {background:#ecf0f8;border:0;padding:9px;font-weight:600}
QComboBox::drop-down {width:30px;border:0;background:transparent}
QComboBox::down-arrow {image:none;border:0;width:0;height:0}
QTableView::item:selected {background:#dedaff;color:#32278b;border:0}
QScrollBar:vertical {width:12px;background:#f3f5fa;border:0}
QScrollBar::handle:vertical {background:#bcc3d4;border-radius:4px;min-height:32px;margin:2px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent}
QScrollArea {border:0}
"""
