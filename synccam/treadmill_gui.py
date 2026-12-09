"""Treadmill explorer window: every input of the treadmill's NI boards live, output pulses to find
the reward trigger, and snapshots to share. the Treadmill tab in SyncCam."""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QPushButton, QScrollArea, QFrame, QSizePolicy,
                               QVBoxLayout, QWidget)

from .treadmill import AI_RANGE, BELT_CM, LAP_LINE, QUAD_A, QUAD_B, REWARD_LINE, REWARD_MS, DaqError, NIBackend, SimBackend, TreadmillDaq

WINDOW_S = 5.0
COLORS = ["#2f46d9", "#d0342c", "#1f9d55", "#d08a12", "#7a4cff", "#0f8fa8", "#b0487a", "#5d6b80"]


class TraceView(QWidget):
    """One analog channel: min/max envelope per pixel over the last WINDOW_S, auto or fixed scale."""
    MIN_SPAN = 1.0                 # V: auto scale never zooms in further than this

    def __init__(self, title: str, color: str, parent=None, unit: str = "V", min_span: Optional[float] = None,
                 fmt: str = "{:+.3f}"):
        super().__init__(parent)
        self.title, self.color = title, QColor(color)
        self.unit, self.fmt = unit, fmt
        if min_span is not None:
            self.MIN_SPAN = min_span
        self.t = np.zeros(0)
        self.y = np.zeros(0)
        self.auto = True
        self.window = WINDOW_S
        self.compact = False           # title and value in one line above a full-width graph
        self.setMinimumSize(260, 62)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_data(self, t: np.ndarray, y: np.ndarray) -> None:
        self.t, self.y = t, y
        self.update()

    def stats(self):
        if len(self.y) == 0:
            return None
        return float(self.y[-1]), float(self.y.min()), float(self.y.max())

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#ffffff"))
        p.setPen(QPen(QColor("#e3e7f0"), 1))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        W, H = self.width(), self.height()
        x0, top, bot = (8, 24, H - 5) if self.compact else (150, 6, H - 6)
        st = self.stats()
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#1b2433"))
        p.drawText(8, 18, self.title)
        tw_ = p.fontMetrics().horizontalAdvance(self.title)
        f.setBold(False)
        p.setFont(f)
        if st is None:
            p.setPen(QColor("#8a93ad"))
            p.drawText(*((16 + tw_, 18) if self.compact else (8, 36)), "no data")
            p.end()
            return
        now, lo, hi = st
        moving = hi - lo > 0.05 or self.unit != "V"
        p.setPen(QColor(self.color) if moving else QColor("#8a93ad"))
        if self.compact:
            p.drawText(16 + tw_, 18, self.fmt.format(now) + f" {self.unit}")
        else:
            p.drawText(8, 36, self.fmt.format(now) + f" {self.unit}")
            p.setPen(QColor("#5a6482"))
            p.drawText(8, 52, f"{lo:+.2f} … {hi:+.2f} {self.unit}")
        if self.auto:
            span = max(hi - lo, self.MIN_SPAN)            # noise on a flat channel stays flat
            mid = (hi + lo) / 2
            vmin, vmax = mid - span * 0.55, mid + span * 0.55
        elif self.unit == "V":
            vmin, vmax = -AI_RANGE, AI_RANGE
        else:
            span = max(hi - lo, self.MIN_SPAN)
            vmin, vmax = lo - span * 0.05, lo + span * 1.05
        wpx = max(10, W - x0 - 8)
        t1 = self.t[-1]
        t0 = t1 - self.window
        cols = np.clip(((self.t - t0) / self.window * wpx).astype(int), 0, wpx - 1)
        mn = np.full(wpx, np.nan)
        mx = np.full(wpx, np.nan)
        np.fmin.at(mn, cols, self.y)
        np.fmax.at(mx, cols, self.y)

        def Y(v):
            return bot - (v - vmin) / (vmax - vmin) * (bot - top)
        if vmin < 0 < vmax:
            p.setPen(QPen(QColor("#eef1f6"), 1))
            p.drawLine(QPointF(x0, Y(0)), QPointF(W - 8, Y(0)))
        p.setPen(QPen(self.color if moving else QColor("#b7bfd0"), 1.2))
        prev = None
        for i in range(wpx):
            if np.isnan(mn[i]):
                prev = None
                continue
            x = x0 + i
            p.drawLine(QPointF(x, Y(mn[i])), QPointF(x, Y(mx[i])))
            if prev is not None:
                p.drawLine(QPointF(x - 1, Y(prev)), QPointF(x, Y(mn[i])))
            prev = mx[i]
        p.end()


class BeltView(QWidget):
    """The belt as a strip (0 at the tape) with a little mouse at the current position. The mouse is
    head-fixed, so it always faces forward: when the belt runs backwards it walks backwards (its legs
    follow the distance run). A drop shows after a reward."""
    MOUSE_SCALE = 1.7

    def __init__(self, parent=None):
        super().__init__(parent)
        self.belt_cm = BELT_CM
        self.pos: Optional[float] = None
        self.speed = 0.0
        self.distance = 0.0
        self.facing = 1
        self.reward_t = -1e9
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_state(self, pos: Optional[float], speed: Optional[float], distance: Optional[float], belt_cm: float):
        self.pos, self.belt_cm = pos, belt_cm
        self.speed = speed or 0.0
        self.distance = distance or 0.0
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        x0, x1 = 30.0, W - 30.0
        belt_y, belt_h = H - 30.0, 14.0
        # belt
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#3a4152"))
        p.drawRoundedRect(QRectF(x0 - 12, belt_y, x1 - x0 + 24, belt_h), 7, 7)
        p.setBrush(QColor("#5d6577"))
        for r in (x0 - 5, x1 + 5):                         # rollers
            p.drawEllipse(QPointF(r, belt_y + belt_h / 2), 6, 6)
        # texture stripes move with the belt
        p.setPen(QPen(QColor("#4b5366"), 2))
        shift = (-self.distance * (x1 - x0) / max(self.belt_cm, 1)) % 16
        x = x0 + shift
        while x < x1:
            p.drawLine(QPointF(x, belt_y + 3), QPointF(x - 4, belt_y + belt_h - 3))
            x += 16
        # ticks every 10 cm, labels at 0 / middle / end
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.5))
        p.setFont(f)
        p.setPen(QPen(QColor("#9aa3b8"), 1))
        n = int(self.belt_cm // 10)
        for i in range(n + 1):
            xx = x0 + (i * 10) / self.belt_cm * (x1 - x0)
            p.drawLine(QPointF(xx, belt_y + belt_h + 2), QPointF(xx, belt_y + belt_h + 6))
        p.setPen(QColor("#5a6482"))
        for cm in (0, self.belt_cm / 2, self.belt_cm):
            xx = x0 + cm / self.belt_cm * (x1 - x0)
            p.drawText(QRectF(xx - 30, belt_y + belt_h + 6, 60, 14), int(Qt.AlignmentFlag.AlignHCenter),
                       f"{cm:g} cm")
        # tape mark at 0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#f5f5f0"))
        p.drawRect(QRectF(x0 - 2, belt_y + 1, 5, belt_h - 2))
        if self.pos is None:
            p.setPen(QColor("#8a93ad"))
            p.drawText(QRectF(0, 0, W, belt_y - 4), int(Qt.AlignmentFlag.AlignCenter),
                       "Run one full lap to place the mouse")
            p.end()
            return
        mx = x0 + (self.pos % self.belt_cm) / self.belt_cm * (x1 - x0)
        self._mouse(p, mx, belt_y)
        if time.perf_counter() - self.reward_t < 1.2:      # a drop for a reward
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#3aa0ff"))
            k = self.MOUSE_SCALE
            dx, dy = mx + 26 * k * self.facing, belt_y - 34 * k
            p.drawEllipse(QPointF(dx, dy), 6, 6)
            poly = QPolygonF([QPointF(dx - 5.6, dy - 2), QPointF(dx + 5.6, dy - 2), QPointF(dx, dy - 13)])
            p.drawPolygon(poly)
        p.end()

    def _mouse(self, p: QPainter, x: float, ground: float) -> None:
        """An original cartoon mouse standing on the belt at x, facing self.facing."""
        p.save()
        p.translate(x, ground)
        p.scale(self.facing * self.MOUSE_SCALE, self.MOUSE_SCALE)
        moving = abs(self.speed) > 1.0
        phase = (self.distance / 1.5) * math.pi if moving else 0.0     # one step per 1.5 cm
        bob = -abs(math.sin(phase)) * 1.5 if moving else 0.0
        body = QColor("#a39589")
        dark = QColor("#7d7067")
        pink = QColor("#f2a7b5")
        # tail
        p.setPen(QPen(pink, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        wag = math.sin(phase * 0.5) * 3 if moving else 0
        path = QPainterPath(QPointF(-15, -11 + bob))
        path.cubicTo(QPointF(-26, -10 + wag), QPointF(-30, -22 - wag), QPointF(-38, -16 + wag))
        p.drawPath(path)
        # legs
        p.setPen(QPen(dark, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for base, off in ((-8.0, 0.0), (7.0, math.pi)):
            sw = math.sin(phase + off) * 3.5 if moving else 0.0
            p.drawLine(QPointF(base, -6 + bob), QPointF(base + sw, -0.5))
            p.drawLine(QPointF(base + 3, -6 + bob), QPointF(base + 3 - sw, -0.5))
        # body
        p.setPen(QPen(dark, 1))
        p.setBrush(body)
        p.drawEllipse(QRectF(-17, -20 + bob, 30, 16))
        # head
        p.drawEllipse(QRectF(6, -24 + bob, 16, 13))
        poly = QPolygonF([QPointF(19, -21 + bob), QPointF(28, -15.5 + bob), QPointF(19, -12 + bob)])
        p.drawPolygon(poly)
        # ear
        p.setBrush(pink)
        p.drawEllipse(QRectF(7, -31 + bob, 10, 10))
        p.setBrush(body)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QRectF(9.5, -28.5 + bob, 5, 5))
        p.setBrush(pink)
        p.drawEllipse(QRectF(10.5, -27.5 + bob, 3, 3))
        # eye, nose, whiskers
        p.setBrush(QColor("#1b1b1b"))
        p.drawEllipse(QPointF(18.5, -19 + bob), 1.6, 1.6)
        p.setBrush(pink)
        p.drawEllipse(QPointF(28, -15.5 + bob), 2.0, 2.0)
        p.setPen(QPen(QColor("#6b6b6b"), 0.8))
        for dy in (-1.5, 1.0):
            p.drawLine(QPointF(25, -15.5 + bob), QPointF(33, -15.5 + bob + dy * 2))
        p.restore()


class LineLeds(QWidget):
    """Digital lines as small lamps: green = high (1)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.states: List[tuple] = []          # (label, state, role)
        self.setMinimumHeight(40)

    def set_states(self, states: List[tuple]) -> None:
        self.states = states
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x = 6
        f = QFont(self.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() - 1.5))
        p.setFont(f)
        for label, on, role in self.states:
            p.setPen(QPen(QColor("#9aa3b8"), 1))
            p.setBrush(QColor("#2ee59d") if on else QColor("#e6e9f0"))
            p.drawEllipse(QPointF(x + 7, 12), 6, 6)
            p.setPen(QColor("#1b2433") if role else QColor("#5a6482"))
            text = label + (f" ({role})" if role else "")
            p.drawText(x, 34, text)
            x += max(46, p.fontMetrics().horizontalAdvance(text) + 12)
        p.end()


class TreadmillWindow(QWidget):
    """Explorer for the LN treadmill's NI USB-6001 boards."""
    status_changed = Signal(str)
    _pulse_done = Signal(str, str)          # (channel, error or "") from the pulse thread

    def __init__(self, parent=None, backend=None, save_dir: Optional[str] = None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Treadmill (NI)")
        self._forced_backend = backend
        self.daq: Optional[TreadmillDaq] = None
        self.save_dir = save_dir or str(Path.home())
        self.traces: Dict[str, List[TraceView]] = {}
        self.leds: Dict[str, LineLeds] = {}
        self.ctr_labels: Dict[str, QLabel] = {}
        self._build()
        self._pulse_done.connect(self._on_pulse_done)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.anim = QTimer(self)                     # the mouse moves at 30 frames/s
        self.anim.timeout.connect(self._animate)
        self.resize(1100, 820)

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.setMinimumWidth(110)
        self.start_btn.clicked.connect(self.toggle)
        top.addWidget(self.start_btn)
        self.sim_chk = QCheckBox("Simulate (no hardware)")
        self.sim_chk.setToolTip("Two fake USB-6001 boards, to try the window without the treadmill")
        top.addWidget(self.sim_chk)
        self.fixed_chk = QCheckBox("Fixed ±10 V scale")
        self.fixed_chk.toggled.connect(self._scale_changed)
        top.addWidget(self.fixed_chk)
        top.addStretch(1)
        self.snap_btn = QPushButton("Save snapshot (last 20 s)...")
        self.snap_btn.clicked.connect(lambda _checked=False: self.save_snapshot())
        self.snap_btn.setEnabled(False)
        top.addWidget(self.snap_btn)
        v.addLayout(top)
        self.status = QLabel("Press Start to read the treadmill boxes (NI USB-6001, via NI-DAQmx).")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        v.addWidget(self.status)
        help_ = QLabel("Move the belt, touch the lick spout, trigger a reward, and watch which channel "
                       "changes. Channels that move are coloured; flat ones are grey. Then save a snapshot and "
                       "send it.")
        help_.setWordWrap(True)
        help_.setStyleSheet("color: #5a6482;")
        v.addWidget(help_)
        # ---- treadmill summary
        tb = QGroupBox("Treadmill")
        tg = QGridLayout(tb)
        self.big = QLabel("Start to read the treadmill.")
        self.big.setTextFormat(Qt.TextFormat.RichText)
        self.big.setStyleSheet("font-size: 15px;")
        tg.addWidget(self.big, 0, 0, 1, 4)
        self.calib = QLabel("")
        self.calib.setWordWrap(True)
        self.calib.setStyleSheet("color: #5a6482;")
        tg.addWidget(self.calib, 1, 0, 1, 4)
        tg.addWidget(QLabel("Belt length"), 2, 0)
        self.belt_spin = QDoubleSpinBox()
        self.belt_spin.setRange(10, 1000)
        self.belt_spin.setDecimals(1)
        self.belt_spin.setSuffix(" cm")
        self.belt_spin.setValue(BELT_CM)
        self.belt_spin.setToolTip("Measure the belt: one lap mark to the next is this distance")
        self.belt_spin.valueChanged.connect(self._belt_changed)
        tg.addWidget(self.belt_spin, 2, 1)
        self.reverse_chk = QCheckBox("Reverse direction")
        self.reverse_chk.setToolTip("Tick if the mouse runs the wrong way (e.g. the encoder wired the other way round)")
        self.reverse_chk.toggled.connect(self._reverse_changed)
        tg.addWidget(self.reverse_chk, 2, 2)
        self.recal_btn = QPushButton("Recalibrate")
        self.recal_btn.setToolTip("Forget the measured and remembered lap length; run forward for at least one full lap again")
        self.recal_btn.clicked.connect(self._recalibrate)
        tg.addWidget(self.recal_btn, 2, 3)
        self.reward_btn = QPushButton("Give reward")
        self.reward_btn.setObjectName("primary")
        self.reward_btn.setToolTip(f"Pulses {REWARD_LINE} (the reward dispenser) for the time set")
        self.reward_btn.setEnabled(False)
        self.reward_btn.clicked.connect(self.give_reward)
        tg.addWidget(self.reward_btn, 4, 0)
        self.reward_ms = QDoubleSpinBox()
        self.reward_ms.setRange(5, 5000)
        self.reward_ms.setDecimals(0)
        self.reward_ms.setValue(REWARD_MS)
        self.reward_ms.setSuffix(" ms")
        self.reward_ms.setToolTip("How long the dispenser line stays high")
        tg.addWidget(self.reward_ms, 4, 1)
        self.reward_label = QLabel("Rewards: 0")
        tg.addWidget(self.reward_label, 4, 2)
        self.lap_reward_chk = QCheckBox("Reward at the tape")
        self.lap_reward_chk.setToolTip("Give a reward (for the time set) every time the tape passes the sensor. "
                                       "If the sensor misses the tape, the reward comes when the belt has gone "
                                       "a lap past the last tape.")
        self.lap_reward_chk.toggled.connect(self._lap_reward_changed)
        tg.addWidget(self.lap_reward_chk, 4, 3)
        # licks: Dev2/ai0 jumps (as in the L&N lab script)
        self.lick_label = QLabel("Licks: -")
        self.lick_label.setTextFormat(Qt.TextFormat.RichText)
        tg.addWidget(self.lick_label, 5, 0)
        self.lick_thr = QDoubleSpinBox()
        self.lick_thr.setRange(0.005, 5.0)
        self.lick_thr.setDecimals(3)
        self.lick_thr.setSingleStep(0.005)
        self.lick_thr.setPrefix("lick jump > ")
        self.lick_thr.setSuffix(" V")
        self.lick_thr.setValue(0.04)
        self.lick_thr.setToolTip("A lick is a jump of the spout voltage (Dev2/ai0) by more than this within 10 ms. "
                                 "0.04 V is what the L&N lab script used. Raise it if licks are counted while "
                                 "nobody touches the spout; lower it if touches are missed.")
        self.lick_thr.valueChanged.connect(self._lick_settings_changed)
        tg.addWidget(self.lick_thr, 5, 1)
        self.lick_reward_chk = QCheckBox("Reward on lick")
        self.lick_reward_chk.setToolTip("A lick gives a reward (for the time set), at most once every 2 s")
        self.lick_reward_chk.toggled.connect(self._lick_settings_changed)
        tg.addWidget(self.lick_reward_chk, 5, 2)
        self.lick_readout_chk = QCheckBox("Lick pulses on the readout BNC")
        self.lick_readout_chk.setChecked(True)
        self.lick_readout_chk.setToolTip("A 10 ms pulse on \"readout lick sensor\" (Dev2 P0.7) at every lick, and the "
                                         "\"readout dispenser\" BNC (P0.6) is high while a reward is given, so the "
                                         "Neuropixels can record both")
        self.lick_readout_chk.toggled.connect(self._lick_settings_changed)
        tg.addWidget(self.lick_readout_chk, 5, 3)
        self.reward_ms.valueChanged.connect(self._lap_reward_changed)
        self.belt_view = BeltView()
        tg.addWidget(self.belt_view, 6, 0, 1, 4)
        self.pos_trace = TraceView("Position", "#2f46d9", unit="cm", min_span=10, fmt="{:.1f}")
        self.speed_trace = TraceView("Speed", "#1f9d55", unit="cm/s", min_span=5, fmt="{:+.1f}")
        for tv in (self.pos_trace, self.speed_trace):
            tv.window = 10.0
            tv.setMinimumHeight(70)
        tg.addWidget(self.pos_trace, 7, 0, 1, 2)
        tg.addWidget(self.speed_trace, 7, 2, 1, 2)
        v.addWidget(tb)
        self.body = QWidget()
        self.body_l = QVBoxLayout(self.body)
        self.body_l.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidget(self.body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        v.addWidget(scroll, 1)

    def _populate(self) -> None:
        while self.body_l.count():
            w = self.body_l.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.traces, self.ctr_labels, self.leds = {}, {}, {}
        for d in self.daq.devices:
            box = QGroupBox(d.label)
            g = QGridLayout(box)
            g.setSpacing(4)
            tr = []
            for i, chan in enumerate(d.ai if d.name in self.daq.streams else []):
                tv = TraceView(chan.split("/")[-1], COLORS[i % len(COLORS)])
                tv.auto = not self.fixed_chk.isChecked()
                g.addWidget(tv, i // 2, i % 2)
                tr.append(tv)
            self.traces[d.name] = tr
            row = (len(tr) + 1) // 2
            leds = LineLeds()
            leds.setToolTip("Digital lines, polled. Green = high.")
            g.addWidget(QLabel("Digital lines:"), row, 0, 1, 2)
            row += 1
            g.addWidget(leds, row, 0, 1, 2)
            self.leds[d.name] = leds
            row += 1
            for c in [c for c in d.ci if c in self.daq.counters]:
                lab = QLabel(f"{c.split('/')[-1]}: -")
                lab.setToolTip("Edge counter (input on PFI0). If it counts up while the belt moves, the "
                               "position sensor sends pulses.")
                g.addWidget(lab, row, 0, 1, 2)
                self.ctr_labels[c] = lab
                row += 1
            out = QHBoxLayout()
            out.addWidget(QLabel("Pulse output:"))
            combo = QComboBox()
            for line in d.do:
                combo.addItem(line.split("/", 1)[1] + "  (digital, 5 V)", ("do", line))
            for a in d.ao:
                combo.addItem(a.split("/", 1)[1] + "  (analog)", ("ao", a))
            out.addWidget(combo, 1)
            volts = QDoubleSpinBox()
            volts.setRange(-10, 10)
            volts.setValue(5.0)
            volts.setSuffix(" V")
            volts.setToolTip("Analog outputs only")
            out.addWidget(volts)
            ms = QDoubleSpinBox()
            ms.setRange(1, 5000)
            ms.setValue(100)
            ms.setDecimals(0)
            ms.setSuffix(" ms")
            out.addWidget(ms)
            btn = QPushButton("Pulse")
            btn.setToolTip("Sets the output high for the given time, then back to 0. Only if it is safe for "
                           "the reward pump to run.")
            btn.clicked.connect(lambda _=False, c=combo, vv=volts, m=ms: self._pulse(c, vv, m))
            out.addWidget(btn)
            g.addLayout(out, row, 0, 1, 2)
            self.body_l.addWidget(box)
            box.setObjectName(f"box_{d.name}")
            setattr(self, f"pulse_combo_{d.name}", combo)
            setattr(self, f"pulse_btn_{d.name}", btn)
            setattr(self, f"pulse_ms_{d.name}", ms)
        self.body_l.addStretch(1)

    # ------------------------------------------------------------------ start / stop
    def _backend(self):
        if self._forced_backend is not None:
            return self._forced_backend
        return SimBackend() if self.sim_chk.isChecked() else NIBackend()

    def toggle(self) -> None:
        if self.daq is not None:
            self.stop()
        else:
            self.start()

    def start(self) -> bool:
        try:
            daq = TreadmillDaq(self._backend(), belt_cm=self.belt_spin.value())
            if self.reverse_chk.isChecked():
                daq.tracker.reverse = True
            cpl = self._saved_cpl()
            if cpl and not isinstance(daq.backend, SimBackend):
                daq.tracker.prior_counts_per_lap = cpl

            daq.start()
        except DaqError as exc:
            self._set_status(f"<span style='color:#b3261e'>{exc}</span>")
            return False
        self.daq = daq
        self._lap_reward_changed()
        self._lick_settings_changed()
        self._populate()
        names = ", ".join(f"{d.label}" for d in daq.devices)
        msg = f"Reading {names} at {daq.rate:.0f} Hz per channel ({daq.backend.name})."
        if daq.errors:
            msg += "<br><span style='color:#b3261e'>" + "<br>".join(daq.errors) + "</span>"
        self._set_status(msg)
        self.start_btn.setText("Stop")
        self.reward_btn.setEnabled(any(REWARD_LINE in d.do for d in daq.devices))
        self.sim_chk.setEnabled(False)
        self.snap_btn.setEnabled(True)
        self.timer.start(100)
        self.anim.start(33)
        return True

    def stop(self) -> None:
        self.timer.stop()
        self.anim.stop()
        if self.daq is not None:
            self.daq.stop()
            self.daq = None
        self.start_btn.setText("Start")
        self.reward_btn.setEnabled(False)
        self.sim_chk.setEnabled(True)
        self.snap_btn.setEnabled(False)
        self._set_status("Stopped.")

    def closeEvent(self, ev) -> None:
        self.stop()
        super().closeEvent(ev)

    def _set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status_changed.emit(text)

    def _scale_changed(self, fixed: bool) -> None:
        for tr in self.traces.values():
            for tv in tr:
                tv.auto = not fixed
                tv.update()

    # ------------------------------------------------------------------ live
    def _refresh(self) -> None:
        if self.daq is None:
            return
        for name, tr in self.traces.items():
            s = self.daq.streams.get(name)
            if s is None:
                continue
            if s.error:
                self._set_status(f"<span style='color:#b3261e'>{name}: {s.error}</span>")
            t, data = self.daq.recent(name, WINDOW_S)
            for i, tv in enumerate(tr):
                if i < data.shape[0]:
                    tv.set_data(t, data[i])
        for c, lab in self.ctr_labels.items():
            n, rate = self.daq.counter_state(c)
            term = getattr(self.daq.counters.get(c), "term", "")
            lab.setText(f"<b>{c.split('/')[-1]}</b> (edge counter, {term}): "
                        + ("-" if n is None else f"{n} edges · {rate:.0f} /s"))
        roles = {QUAD_A: "enc A", QUAD_B: "enc B", LAP_LINE: "lap"}
        for dev, leds in self.leds.items():
            st = self.daq.lines(dev)
            leds.set_states([(ln.split("/", 1)[1].replace("port", "P").replace("/line", "."), on, roles.get(ln, ""))
                             for ln, on in st.items()])
        self._refresh_treadmill()

    def _direction_text(self) -> str:
        return "Backward is seen when the belt moves slowly (a few cm/s)."

    @staticmethod
    def _saved_cpl() -> Optional[float]:
        try:
            v = float(QSettings().value("treadmill/counts_per_lap", 0) or 0)
        except (TypeError, ValueError):
            v = 0.0
        return v if v > 0 else None

    def _lap_note(self) -> str:
        dev = LAP_LINE.split("/")[0]
        if LAP_LINE not in self.daq.lines(dev):
            return (f" <span style='color:#b3261e'>The lap sensor line ({LAP_LINE}) is not being read - "
                    "close NI MAX test panels, reset the device in NI MAX and press Stop/Start.</span>")
        return ""

    def _lick_text(self) -> str:
        ls = self.daq.lick_state()
        fresh = ls["since_last_s"] is not None and ls["since_last_s"] < 0.15
        col = "#d1342f" if fresh else "#1b2433"
        return (f"<span style='color:{col}'><b>Licks</b> {ls['licks']}</span> &nbsp; "
                f"{ls['rate_hz']:.1f}/s")

    def _refresh_treadmill(self) -> None:
        st = self.daq.treadmill_state()
        self.reward_label.setText(f"Rewards: {len(self.daq.rewards)}")
        self.lick_label.setText(self._lick_text())
        note = self._lap_note()
        if st.get("calibration") == "measured" and st["counts_per_lap"] and not isinstance(self.daq.backend, SimBackend):
            if abs((self._saved_cpl() or 0) - st["counts_per_lap"]) > 0.5:
                QSettings().setValue("treadmill/counts_per_lap", float(st["counts_per_lap"]))

        if st["cm_per_count"] is None:
            self.big.setText(f"<b>Encoder:</b> {st['count'] if st['count'] is not None else '-'} counts &nbsp; "
                             f"<b>Lap marks:</b> {st['lap_marks']}")
            self.calib.setText("Calibrating: run the belt through one full lap (from the tape back to the tape). "
                               "Position and speed in cm appear after the second lap mark." + note)
            return
        pos = "-" if st["position_cm"] is None else f"{st['position_cm']:.1f} cm"
        sp = "-" if st["speed_cm_s"] is None else f"{st['speed_cm_s']:+.1f} cm/s"
        self.big.setText(f"<b>Position</b> {pos} &nbsp;&nbsp; <b>Speed</b> {sp} &nbsp;&nbsp; "
                         f"<b>Laps</b> {st['laps']} &nbsp;&nbsp; <b>Distance</b> {st['distance_cm']:.0f} cm")
        laps = ", ".join(str(x) for x in st.get("lap_lengths", []))
        if st.get("calibration") == "remembered":
            where = ("position counted from the last tape mark" if st.get("aligned")
                     else "position counted from where you pressed Start until the tape is seen")
            self.calib.setText(f"Using the calibration from last time: {st['counts_per_lap']:.1f} counts per lap "
                               f"({where}). It is re-measured after one full lap." + note)
        else:
            self.calib.setText(f"Calibrated: {st['counts_per_lap']:.1f} counts per lap = {st['cm_per_count'] * 10:.3f} "
                               f"mm per count (belt {self.belt_spin.value():g} cm). Laps measured: {laps}. "
                               f"{self._direction_text()} Digital lines read {self.daq.di_rate:.0f} times/s." + note)
        t, pos_cm, sp_cm = self.daq.position_trace(10.0)
        if len(t):
            self.pos_trace.set_data(t, pos_cm)
            self.speed_trace.set_data(t, sp_cm)

    def _animate(self) -> None:
        if self.daq is None:
            return
        st = self.daq.treadmill_state()
        if self.daq.rewards:                         # also rewards given at the tape
            self.belt_view.reward_t = max(self.belt_view.reward_t, self.daq.rewards[-1])
        self.belt_view.set_state(st["position_cm"], st["speed_cm_s"], st["distance_cm"], self.belt_spin.value())

    def _belt_changed(self, v: float) -> None:
        if self.daq is not None:
            with self.daq.lock:
                self.daq.tracker.belt_cm = float(v)

    def _lick_settings_changed(self, *_a) -> None:
        if self.daq is not None:
            self.daq.lick_threshold = float(self.lick_thr.value())
            self.daq.reward_on_lick = self.lick_reward_chk.isChecked()
            self.daq.lick_readout = self.lick_readout_chk.isChecked()

    def _lap_reward_changed(self, *_a) -> None:
        if self.daq is not None:
            self.daq.reward_at_lap = self.lap_reward_chk.isChecked()
            self.daq.lap_reward_ms = float(self.reward_ms.value())

    def _reverse_changed(self, on: bool) -> None:
        if self.daq is not None:
            with self.daq.lock:
                self.daq.tracker.reverse = bool(on)

    def _recalibrate(self) -> None:
        if self.daq is not None:
            with self.daq.lock:
                tr = self.daq.tracker
                tr.laps, tr.raw_laps, tr.lap_lengths, tr.all_lap_lengths = [], [], [], []
                tr.prior_counts_per_lap = None
                tr.reverse = self.reverse_chk.isChecked()
            QSettings().remove("treadmill/counts_per_lap")

    def _pulse(self, combo: QComboBox, volts: QDoubleSpinBox, ms: QDoubleSpinBox) -> None:
        if self.daq is None:
            return
        kind, chan = combo.currentData()
        self._set_status(f"Pulsing {chan} for {ms.value():.0f} ms...")
        self.daq.pulse(kind, chan, ms.value(), volts.value(),
                       done=lambda err, c=chan: self._pulse_done.emit(c, err or ""))

    def give_reward(self) -> None:
        if self.daq is None:
            return
        self.belt_view.reward_t = time.perf_counter()
        self.daq.give_reward(self.reward_ms.value(),
                             done=lambda err: self._pulse_done.emit(REWARD_LINE, err or ""))
        self.reward_label.setText(f"Rewards: {len(self.daq.rewards)}")

    def _on_pulse_done(self, chan: str, err: str) -> None:
        self._set_status(f"<span style='color:#b3261e'>{err}</span>" if err else f"Pulsed {chan}.")

    def save_snapshot(self, path: Optional[str] = None) -> Optional[str]:
        if self.daq is None:
            return None
        if path is None:
            default = os.path.join(self.save_dir, time.strftime("treadmill_snapshot_%Y%m%d_%H%M%S.zip"))
            path, _ = QFileDialog.getSaveFileName(self, "Save treadmill snapshot", default, "Zip (*.zip)")
            if not path:
                return None
        try:
            self.daq.snapshot(path, 20.0)
        except Exception as exc:
            self._set_status(f"<span style='color:#b3261e'>Could not save {path}: {exc}</span>")
            return None
        self.save_dir = os.path.dirname(path) or self.save_dir
        self._set_status(f"Saved {path} - send this file.")
        return path


class TreadmillPanel(QWidget):
    """Compact treadmill view for the recording page: start/stop, the running mouse, position and
    speed, the reward button and "reward at the tape". It drives a TreadmillWindow (the full page in
    the Treadmill tab), so both always show the same treadmill."""

    def __init__(self, window: "TreadmillWindow", parent=None):
        super().__init__(parent)
        self.tw = window
        self._n_rewards = 0
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        box = QGroupBox("Treadmill")
        g = QGridLayout(box)
        self.start_btn = QPushButton("Start treadmill")
        self.start_btn.setToolTip("Read the treadmill (NI boxes). The Treadmill tab has the details.")
        self.start_btn.clicked.connect(self._toggle)
        g.addWidget(self.start_btn, 0, 0, 1, 2)
        self.belt = BeltView()
        self.belt.MOUSE_SCALE = 1.15
        self.belt.setMinimumHeight(64)
        g.addWidget(self.belt, 1, 0, 1, 3)
        self.info = QLabel("Not running.")
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.info.setWordWrap(True)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        # fixed height: the text changes and must not move everything below it
        self.info.setFixedHeight(2 * self.info.fontMetrics().lineSpacing() + 6)
        g.addWidget(self.info, 2, 0, 1, 3)
        self.pos_trace = TraceView("Position", "#2f46d9", unit="cm", min_span=10, fmt="{:.0f}")
        self.speed_trace = TraceView("Speed", "#1f9d55", unit="cm/s", min_span=5, fmt="{:+.0f}")
        for tv in (self.pos_trace, self.speed_trace):
            tv.window = 10.0
            tv.compact = True
            tv.setMinimumSize(120, 64)
            tv.setMaximumHeight(110)
        g.addWidget(self.pos_trace, 5, 0)                # side by side: short screens
        g.addWidget(self.speed_trace, 5, 1, 1, 2)
        self.reward_btn = QPushButton("Give reward")
        self.reward_btn.setObjectName("primary")
        self.reward_btn.clicked.connect(self._reward)
        g.addWidget(self.reward_btn, 3, 0)
        g.setColumnStretch(0, 2)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(2, 2)
        self.ms = QDoubleSpinBox()
        self.ms.setRange(5, 5000)
        self.ms.setDecimals(0)
        self.ms.setSuffix(" ms")
        self.ms.setValue(window.reward_ms.value())
        self.ms.setToolTip("How long the dispenser opens")
        g.addWidget(self.ms, 3, 1)
        self.lap_chk = QCheckBox("Reward at the tape")
        self.lap_chk.setToolTip(window.lap_reward_chk.toolTip())
        self.lap_chk.setChecked(window.lap_reward_chk.isChecked())
        g.addWidget(self.lap_chk, 3, 2)
        self.count = QLabel("Rewards: 0")
        g.addWidget(self.count, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.licks = QLabel("Licks: -")
        self.licks.setTextFormat(Qt.TextFormat.RichText)
        g.addWidget(self.licks, 4, 0)
        self.lick_chk = QCheckBox("Reward on lick")
        self.lick_chk.setToolTip(window.lick_reward_chk.toolTip())
        g.addWidget(self.lick_chk, 4, 2)
        self.lick_chk.toggled.connect(window.lick_reward_chk.setChecked)
        window.lick_reward_chk.toggled.connect(self.lick_chk.setChecked)
        v.addWidget(box)
        # the two pages share one set of values
        self.ms.valueChanged.connect(window.reward_ms.setValue)
        window.reward_ms.valueChanged.connect(self.ms.setValue)
        self.lap_chk.toggled.connect(window.lap_reward_chk.setChecked)
        window.lap_reward_chk.toggled.connect(self.lap_chk.setChecked)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self._tick()

    def _toggle(self) -> None:
        self.tw.toggle()
        self._tick()

    def _reward(self) -> None:
        self.tw.give_reward()

    def _tick(self) -> None:
        daq = self.tw.daq
        running = daq is not None
        self.start_btn.setText("Stop treadmill" if running else "Start treadmill")
        self.reward_btn.setEnabled(self.tw.reward_btn.isEnabled())
        if not running:
            self.belt.set_state(None, 0.0, 0.0, self.tw.belt_spin.value())
            self.info.setText("Not running." if self.tw.status.text().startswith(("Stopped", "Press"))
                              else self.tw.status.text())
            return
        st = daq.treadmill_state()
        self.belt.set_state(st["position_cm"], st["speed_cm_s"], st["distance_cm"], self.tw.belt_spin.value())
        self._k = getattr(self, "_k", 0) + 1
        if self._k % 3 == 0:                          # graphs at 10 per second
            t, pos_cm, sp_cm = daq.position_trace(10.0)
            if len(t):
                self.pos_trace.set_data(t, pos_cm)
                self.speed_trace.set_data(t, sp_cm)
        n = len(daq.rewards)
        if n != self._n_rewards:
            if n > self._n_rewards:
                self.belt.reward_t = daq.rewards[-1]
            self._n_rewards = n
        self.count.setText(f"Rewards: {n}")
        self.licks.setText(self.tw._lick_text())
        if st["cm_per_count"] is None:
            self.info.setText(f"Calibrating: run one lap past the tape (marks: {st['lap_marks']})")
        else:
            pos = "-" if st["position_cm"] is None else f"{st['position_cm']:.1f} cm"
            sp = "-" if st["speed_cm_s"] is None else f"{st['speed_cm_s']:+.1f} cm/s"
            extra = ""
            self.info.setText(f"<b>Position</b> {pos} &nbsp; <b>Speed</b> {sp}<br><b>Laps</b> {st['laps']} &nbsp; "
                              f"<b>Distance</b> {st['distance_cm'] / 100:.1f} m" + extra)
