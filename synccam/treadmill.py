"""Luigs & Neumann treadmill, read through its NI USB-6001 boards with NI-DAQmx.

The LN treadmill has two boxes, each with an NI USB-6001 inside:
    sensor box     (position sensor, photo sensor)                       usually Dev1
    interface box  (recording trigger, dispenser, lick sensor, position, reward dispenser)   usually Dev2

Found on the rig (Dev1 = sensor box), USB-6001 pinout: P1.1 = PFI1, P2.0 = PFI0:
    rotary encoder A/B  -> port0/line0,1 and port1/line0,1 (so one encoder channel is on PFI1)
    lap photo sensor    -> port2/line0 = PFI0 (high while it sees the white tape)
Interface box (Dev2): port0/line0 -> reward dispenser (a high pulse gives a reward).

The USB-6001 has one counter that only counts up, on PFI0 or PFI1. So: the counter counts the encoder
on PFI1 (no pulses lost however fast the belt runs) and the lap sensor is polled on port2/line0. The
digital lines can only be polled (~100-800 times/s depending on the PC), so the encoder's A/B are
decoded for the direction only while the belt moves slowly enough for every step to be seen; faster
movement counts as forward (a running mouse; backwards movement is slow). Measured on the rig: ~285
counts per lap, hand turning ~60-130 counts/s, polling ~106/s. Position, speed and laps are calibrated from the lap
marks and the belt length. Outputs can be pulsed (to find the reward trigger) and snapshots saved. Sample times are put on the computer clock (time.perf_counter, the
clock SyncCam uses for frames and Arduino samples) with the same lower-envelope clock fit.

Needs the NI-DAQmx driver (Windows; free from ni.com) and the `nidaqmx` Python package. Without
them, NIBackend reports that clearly; SimBackend fakes two boards for testing.
"""
from __future__ import annotations

import io
import json
import math
import sys
import threading
import time
import zipfile
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .arduino import ClockFit

DI_POLL_S = 0.001           # digital lines are software-timed on the USB-6001: poll as fast as USB allows
ENCODER_CTR = "Dev1/ctr0"   # the board's only counter ...
ENCODER_TERM = "/Dev1/PFI1"  # ... counting the encoder channel on P1.1/PFI1 (its default input is PFI0 = lap sensor)
QUAD_A, QUAD_B = "Dev1/port0/line0", "Dev1/port0/line1"   # encoder A/B, polled for the direction
LAP_LINE = "Dev1/port2/line0"
QUAD_FORWARD = -1          # A/B order (in _QUAD_ORDER terms) that is forward on the LN treadmill
REWARD_LINE = "Dev2/port0/line0"  # interface box: a high pulse runs the reward dispenser
# Lick sensor: the spout reads on Dev2's ai0 (RSE); a lick is a jump of the voltage, as in the L&N
# lab script (lnt_treadmill.py: |change| > 0.04 V between two reads)
LICK_AI = "Dev2/ai0"
LICK_THRESHOLD_V = 0.04
LICK_REFRACTORY_S = 0.06          # one lick per 60 ms at most (mice lick at 6-10 Hz)
LICK_LAG_S = 0.010                # the jump is measured over 10 ms
# Readout BNCs of the interface box, driven from here so the Neuropixels can record them
READOUT_LICK = "Dev2/port0/line7"       # "readout lick sensor": a 10 ms pulse at every lick
READOUT_DISPENSER = "Dev2/port0/line6"  # "readout dispenser": high while the dispenser is open
READOUT_PULSE_MS = 10
REWARD_MS = 100.0
BELT_CM = 100.0             # LN standard belt; measure yours
AI_RATE = 2000.0            # Hz per channel; 8 channels -> 16 kS/s (USB-6001 max 20 kS/s aggregate)
AI_RANGE = 10.0             # +-10 V
KEEP_S = 60.0               # seconds kept in memory per channel
POLL_S = 0.02


class DaqError(Exception):
    """Something the user can fix (driver missing, device busy, ...), with a readable message."""


@dataclass
class DeviceInfo:
    name: str                       # "Dev1"
    product: str                    # "USB-6001"
    ai: List[str] = field(default_factory=list)       # "Dev1/ai0", ...
    ao: List[str] = field(default_factory=list)
    do: List[str] = field(default_factory=list)       # "Dev1/port0/line0", ...
    ci: List[str] = field(default_factory=list)       # "Dev1/ctr0"
    di: List[str] = field(default_factory=list)       # digital input lines (same lines as do on a USB-6001)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.product})"


# ====================================================================== backends
class NIBackend:
    """Real hardware through nidaqmx."""
    name = "NI-DAQmx"

    def __init__(self):
        try:
            import nidaqmx                      # noqa: F401
            import nidaqmx.system               # noqa: F401
        except Exception as exc:                # package missing in a dev install
            raise DaqError(f"The nidaqmx Python package is not available ({exc}).")

    def _wrap(self, fn, what):
        import nidaqmx.errors as e
        try:
            return fn()
        except e.DaqNotFoundError:
            raise DaqError("The NI-DAQmx driver is not installed. Install NI-DAQmx (free, ni.com), "
                           "restart, and plug the treadmill boxes in.")
        except e.DaqNotSupportedError:
            raise DaqError(f"NI-DAQmx is not available on this system ({sys.platform}): the treadmill "
                           "boards work on the Windows PC.")
        except e.DaqError as exc:
            raise DaqError(f"{what}: {str(exc).splitlines()[0]}")
        except OSError as exc:
            raise DaqError(f"{what}: {exc}")

    def devices(self) -> List[DeviceInfo]:
        import nidaqmx.system

        def get():
            out = []
            for d in nidaqmx.system.System.local().devices:
                out.append(DeviceInfo(d.name, d.product_type, list(d.ai_physical_chans.channel_names),
                                      list(d.ao_physical_chans.channel_names), list(d.do_lines.channel_names),
                                      list(d.ci_physical_chans.channel_names), list(d.di_lines.channel_names)))
            return out
        return self._wrap(get, "Listing NI devices")

    def open_ai(self, dev: DeviceInfo, rate: float) -> "NIInput":
        return self._wrap(lambda: NIInput(dev, rate), f"Starting the analog inputs of {dev.name}")

    def open_counter(self, chan: str, term: Optional[str] = None) -> "NICounter":
        return self._wrap(lambda: NICounter(chan, term), f"Starting the counter {chan}")

    def open_di(self, lines: List[str]) -> "NIDigitalIn":
        return self._wrap(lambda: NIDigitalIn(lines), f"Reading digital lines {lines[0]}...")

    def pulse_do(self, line: str, ms: float) -> None:
        import nidaqmx

        def go():
            with nidaqmx.Task() as t:
                t.do_channels.add_do_chan(line)
                t.write(True)
                time.sleep(ms / 1000.0)
                t.write(False)
        self._wrap(go, f"Pulsing {line}")

    def write_do(self, line: str, value: bool) -> None:
        import nidaqmx

        def go():
            with nidaqmx.Task() as t:
                t.do_channels.add_do_chan(line)
                t.write(bool(value))
        self._wrap(go, f"Setting {line}")

    def pulse_ao(self, chan: str, volts: float, ms: float) -> None:
        import nidaqmx

        def go():
            with nidaqmx.Task() as t:
                t.ao_channels.add_ao_voltage_chan(chan, min_val=-10.0, max_val=10.0)
                t.write(float(volts))
                time.sleep(ms / 1000.0)
                t.write(0.0)
        self._wrap(go, f"Pulsing {chan}")


class NIInput:
    def __init__(self, dev: DeviceInfo, rate: float):
        import nidaqmx
        from nidaqmx.constants import AcquisitionType, TerminalConfiguration
        from nidaqmx.stream_readers import AnalogMultiChannelReader
        self.channels = list(dev.ai)
        self.task = nidaqmx.Task()
        try:
            chans = ",".join(self.channels)
            try:
                self.task.ai_channels.add_ai_voltage_chan(chans, terminal_config=TerminalConfiguration.RSE,
                                                          min_val=-AI_RANGE, max_val=AI_RANGE)
                self.config = "RSE"
            except Exception:
                self.task.close()
                self.task = nidaqmx.Task()
                self.task.ai_channels.add_ai_voltage_chan(chans, min_val=-AI_RANGE, max_val=AI_RANGE)
                self.config = "default"
            self.task.timing.cfg_samp_clk_timing(rate, sample_mode=AcquisitionType.CONTINUOUS,
                                                 samps_per_chan=int(rate * 10))
            self.rate = float(self.task.timing.samp_clk_rate)
            self.reader = AnalogMultiChannelReader(self.task.in_stream)
            self.task.start()
        except Exception:
            self.task.close()
            raise

    def read(self) -> np.ndarray:
        n = self.task.in_stream.avail_samp_per_chan
        if n <= 0:
            return np.zeros((len(self.channels), 0))
        buf = np.zeros((len(self.channels), n))
        self.reader.read_many_sample(buf, number_of_samples_per_channel=n, timeout=2.0)
        return buf

    def close(self) -> None:
        try:
            self.task.stop()
        finally:
            self.task.close()


class NICounter:
    """Edge counter (counts up only on the USB-6001), optionally on another input terminal (PFI1)."""

    def __init__(self, chan: str, term: Optional[str] = None):
        import nidaqmx
        from nidaqmx.constants import CountDirection, Edge
        self.direction = "up only"
        self.term = term or "default (PFI0)"
        self.task = None
        last = None
        for edge in (Edge.RISING, Edge.FALLING):
            task = nidaqmx.Task()
            try:
                c = task.ci_channels.add_ci_count_edges_chan(chan, edge=edge, initial_count=0,
                                                             count_direction=CountDirection.COUNT_UP)
                if term:
                    c.ci_count_edges_term = term
                task.start()
                self.task = task
                break
            except Exception as exc:
                task.close()
                last = exc
        if self.task is None:
            raise last
        self._raw = 0
        self._value = 0

    def read(self) -> int:
        """Signed running count. The hardware count is 32-bit and wraps (also below 0 when counting
        down), so accumulate the signed difference between reads."""
        raw = int(self.task.read()) & 0xFFFFFFFF
        d = (raw - self._raw) & 0xFFFFFFFF
        if d >= 0x80000000:
            d -= 0x100000000
        self._raw = raw
        self._value += d
        return self._value

    def close(self) -> None:
        self.task.close()


class NIDigitalIn:
    """Software-timed read of several digital lines (one channel per line)."""

    def __init__(self, lines: List[str]):
        import nidaqmx
        from nidaqmx.constants import LineGrouping
        self.lines = list(lines)
        self.task = nidaqmx.Task()
        try:
            for ln in self.lines:
                self.task.di_channels.add_di_chan(ln, line_grouping=LineGrouping.CHAN_PER_LINE)
            self.task.start()
        except Exception:
            self.task.close()
            raise

    def read(self) -> List[bool]:
        v = self.task.read()
        return [bool(x) for x in (v if isinstance(v, list) else [v])]

    def close(self) -> None:
        self.task.close()


class SimBackend:
    """Two fake USB-6001 boards. Dev1: the roller sensor as a 0-5 V sawtooth per turn (ai0), the
    lap photo sensor (ai1) and roller pulses on ctr0. Dev2: lick sensor bursts (ai0), dispenser
    readout (ai1), position 0-10 V over the belt (ai2). Pulsing Dev2/port0/line0 'gives a reward'."""
    name = "Simulator"
    BELT_CM = 100.0
    ROLLER_CM = 2 * math.pi * 3.5         # 7 cm roller
    PULSES_PER_TURN = 50

    def __init__(self, speed_cm_s: float = 15.0):
        self.t0 = time.perf_counter()
        self.speed = float(speed_cm_s)
        self.rewards: List[float] = []
        self.reserved: set = set()          # lines held by a running counter (like the real board)
        self.ao_log: List[Tuple[str, float, float]] = []

    def devices(self) -> List[DeviceInfo]:
        out = []
        for d in ("Dev1", "Dev2"):
            out.append(DeviceInfo(d, "USB-6001", [f"{d}/ai{i}" for i in range(8)], [f"{d}/ao0", f"{d}/ao1"],
                                  [f"{d}/port0/line{i}" for i in range(8)] + [f"{d}/port1/line{i}" for i in range(4)]
                                  + [f"{d}/port2/line0"], [f"{d}/ctr0"]))
            out[-1].di = list(out[-1].do)
        return out

    # mouse: runs ~15 cm/s in bouts, licks near the reward zone
    def position_cm(self, t):
        t = np.asarray(t, float) - self.t0
        return self.speed * t + self.speed / 15.0 * 8.0 * np.sin(t / 2.0)

    def open_ai(self, dev: DeviceInfo, rate: float):
        return SimInput(self, dev, rate)

    def open_counter(self, chan: str, term: Optional[str] = None):
        dev = chan.split("/")[0]
        pfi = (term or f"/{dev}/PFI0").rsplit("/", 1)[-1]
        self.reserved.add(f"{dev}/port1/line1" if pfi == "PFI1" else f"{dev}/port2/line0")
        return SimCounter(self)

    def open_di(self, lines: List[str]):
        if self.reserved & set(lines):
            raise DaqError(f"Reading digital lines {lines[0]}...: Resource requested by this task has "
                           "already been reserved by a different task.")
        return SimDigitalIn(self, lines)

    def line_state(self, line: str, t: float) -> bool:
        pos = float(self.position_cm(t))
        phase = pos / self.ROLLER_CM * self.PULSES_PER_TURN
        name = line.split("/", 1)[1]
        if line.startswith("Dev1/"):
            if name in ("port0/line0", "port1/line0"):
                return (phase % 1.0) < 0.5
            if name in ("port0/line1", "port1/line1"):
                return ((phase + 0.25) % 1.0) < 0.5
            if name == "port2/line0":
                return (pos % self.BELT_CM) < 1.0
        return False

    def pulse_do(self, line: str, ms: float) -> None:
        if line.endswith("Dev2/port0/line0") or line == "Dev2/port0/line0":
            self.rewards.append(time.perf_counter())
        time.sleep(ms / 1000.0)

    def write_do(self, line: str, value: bool) -> None:
        pass

    def pulse_ao(self, chan: str, volts: float, ms: float) -> None:
        self.ao_log.append((chan, volts, ms))
        time.sleep(ms / 1000.0)


class SimInput:
    def __init__(self, sim: SimBackend, dev: DeviceInfo, rate: float):
        self.sim, self.dev, self.rate = sim, dev, float(rate)
        self.channels = list(dev.ai)
        self.config = "RSE"
        self.start = time.perf_counter()
        self.n = 0
        self.rng = np.random.default_rng(1 if dev.name == "Dev1" else 2)

    def read(self) -> np.ndarray:
        now = time.perf_counter()
        target = int((now - self.start) * self.rate)
        k = target - self.n
        if k <= 0:
            return np.zeros((len(self.channels), 0))
        t = self.start + (self.n + np.arange(k)) / self.rate
        self.n = target
        out = self.rng.normal(0, 0.005, (len(self.channels), k))
        s = self.sim
        pos = s.position_cm(t)
        if self.dev.name == "Dev1":
            out[0] += 5.0 * np.mod(pos / s.ROLLER_CM, 1.0)                         # roller sawtooth
            out[1] += np.where(np.mod(pos, s.BELT_CM) < 1.0, 5.0, 0.0)              # lap marker
        else:
            zone = np.mod(pos, s.BELT_CM)
            licking = (zone > 70) & (zone < 90)
            out[0] += np.where(licking & (np.mod(t * 7.0, 1.0) < 0.3), 4.0, 0.0)  # 7 Hz licks
            disp = np.zeros(k, bool)
            for r in s.rewards:
                disp |= (t >= r) & (t < r + 0.05)
            out[1] += np.where(disp, 5.0, 0.0)
            out[2] += 10.0 * zone / s.BELT_CM
        return out

    def close(self) -> None:
        pass


class SimDigitalIn:
    def __init__(self, sim: SimBackend, lines: List[str]):
        self.sim, self.lines = sim, list(lines)

    def read(self) -> List[bool]:
        time.sleep(0.0005)              # a real USB read takes about this long (and frees the CPU)
        t = time.perf_counter()
        return [self.sim.line_state(ln, t) for ln in self.lines]

    def close(self) -> None:
        pass


class SimCounter:
    direction = "up only"
    term = "/Dev1/PFI1"

    def __init__(self, sim: SimBackend):
        self.sim = sim
        self.p0 = float(sim.position_cm(time.perf_counter()))

    def read(self) -> int:
        """Counts every pulse, whichever way the belt turns (like the real up-only counter)."""
        s = self.sim
        pos = float(s.position_cm(time.perf_counter()))
        if not hasattr(self, "_path"):
            self._path, self._last = 0.0, self.p0
        self._path += abs(pos - self._last)
        self._last = pos
        return int(self._path / s.ROLLER_CM * s.PULSES_PER_TURN)

    def close(self) -> None:
        pass


# ====================================================================== acquisition
class _Ring:
    """Fixed-size ring of samples for n channels plus their sample indices."""

    def __init__(self, n_ch: int, size: int):
        self.data = np.zeros((n_ch, size), np.float32)
        self.size = size
        self.total = 0                      # samples ever written

    def add(self, block: np.ndarray) -> None:
        k = block.shape[1]
        if k == 0:
            return
        if k >= self.size:
            block = block[:, -self.size:]
            self.total += k - self.size
            k = self.size
        i = self.total % self.size
        first = min(k, self.size - i)
        self.data[:, i:i + first] = block[:, :first]
        if first < k:
            self.data[:, :k - first] = block[:, first:]
        self.total += k

    def last(self, n: int) -> Tuple[np.ndarray, int]:
        """(channels x n array, index of its first sample), oldest first."""
        n = int(min(n, self.total, self.size))
        if n <= 0:
            return np.zeros((self.data.shape[0], 0), np.float32), self.total
        end = self.total % self.size
        idx = (np.arange(end - n, end)) % self.size
        return self.data[:, idx], self.total - n


class LickDetector:
    """Licks from the spout voltage: a jump of more than `threshold` volts within LICK_LAG_S (on a
    2.5 ms running mean, against noise), at most one per LICK_REFRACTORY_S. Fed block by block;
    returns the sample index (from the stream's start) of each lick."""

    def __init__(self, rate: float, threshold: float = LICK_THRESHOLD_V):
        self.rate = float(rate)
        self.threshold = float(threshold)
        self.lag = max(1, int(round(LICK_LAG_S * rate)))
        self.smooth = max(1, int(round(0.0025 * rate)))
        self.refractory = max(1, int(round(LICK_REFRACTORY_S * rate)))
        self.tail = np.zeros(0, np.float64)       # last samples of the previous block
        self.n_seen = 0                           # samples fed so far
        self.last = -10 ** 12

    def add(self, x: np.ndarray) -> List[int]:
        x = np.asarray(x, np.float64)
        keep = self.lag + self.smooth
        buf = np.concatenate([self.tail, x])
        start = self.n_seen - len(self.tail)      # stream index of buf[0]
        self.n_seen += len(x)
        self.tail = buf[-keep:]
        if len(buf) < keep + 1:
            return []
        c = np.cumsum(np.concatenate([[0.0], buf]))
        m = (c[self.smooth:] - c[:-self.smooth]) / self.smooth        # m[i] = mean of buf[i:i+smooth]
        d = np.abs(m[self.lag:] - m[:-self.lag])                      # change over `lag`
        idx = np.nonzero(d > self.threshold)[0] + self.lag + self.smooth - 1 + start
        out = []
        for i in idx:                             # (the tail overlap can repeat a lick: skipped)
            if i - self.last >= self.refractory:
                out.append(int(i))
                self.last = int(i)
        return out


class DeviceStream:
    def __init__(self, info: DeviceInfo, inp, rate: float):
        self.info, self.inp, self.rate = info, inp, rate
        self.ring = _Ring(len(inp.channels), int(rate * KEEP_S))
        self.clock = ClockFit(rate)
        self.error: Optional[str] = None


def _copy(q) -> list:
    """Copy of a deque another thread appends to (list() can fail mid-append)."""
    for _ in range(20):
        try:
            return list(q)
        except RuntimeError:
            time.sleep(0.001)
    return []


class PositionTracker:
    """Encoder counts + lap-sensor marks -> position on the belt (cm), distance, speed and laps.

    Calibration: the counts between two lap marks are one belt length, so cm per count =
    belt_cm / counts_per_lap (median of the last laps, or set by hand). Forward is the direction of
    the first full lap (mice run forwards), unless `reverse` is set by hand."""

    def __init__(self, belt_cm: float = BELT_CM, counts_per_lap: Optional[float] = None,
                 reverse: Optional[bool] = None):
        self.belt_cm = float(belt_cm)
        self.fixed_counts_per_lap = counts_per_lap
        self.prior_counts_per_lap: Optional[float] = None   # remembered from an earlier session
        self.reverse = reverse                           # None = decide from the first lap
        self.laps: List[Tuple[float, int]] = []          # (time, signed count) at each lap mark
        self.raw_laps: List[int] = []                    # hardware count at each lap mark
        self.lap_lengths: List[int] = []                 # laps used for the calibration
        self.all_lap_lengths: List[int] = []             # every lap measured
        self.samples: deque = deque(maxlen=int(KEEP_S * 200))   # (time, raw count)
        self.count0: Optional[int] = None

    @property
    def sign(self) -> int:
        return -1 if self.reverse else 1

    def add_count(self, t: float, count: int) -> None:
        if self.count0 is None:
            self.count0 = count
        self.samples.append((t, count))

    def add_lap_mark(self, t: float, count: int, raw: Optional[int] = None) -> bool:
        """A rising edge of the lap sensor. Ignored if too soon after the last one (the tape passing
        slowly, or the mouse rocking the belt over it).

        `raw` is the hardware (up-only) count. The lap length is measured from it when given: it never
        loses a step, whereas the signed count depends on the polled direction, which can be wrong when
        the belt moves faster than the polling."""
        if raw is None:
            raw = count
        if self.laps:
            t_last, c_last = self.laps[-1]
            r_last = self.raw_laps[-1] if self.raw_laps else c_last
            cpl = self.counts_per_lap
            if t - t_last < 0.3 or (cpl and abs(raw - r_last) < 0.6 * cpl):
                return False
            if self.reverse is None:
                self.reverse = count < c_last
            L = abs(raw - r_last)
            self.all_lap_lengths.append(L)
            self.lap_lengths.append(L)
        self.laps.append((t, count))
        self.raw_laps.append(raw)
        return True

    @property
    def counts_per_lap(self) -> Optional[float]:
        """Errors only ever add counts (rocking is counted by the up-only counter; a missed tape
        mark doubles a lap), so the true lap is the short end: the median of the recent laps within
        10 % of the shortest (ignoring anything under 60 % of the median, i.e. stray marks)."""
        if self.fixed_counts_per_lap:
            return float(self.fixed_counts_per_lap)
        L = [x for x in self.lap_lengths[-8:] if x > 0]
        if not L:
            return float(self.prior_counts_per_lap) if self.prior_counts_per_lap else None
        med = float(np.median(L))
        L = [x for x in L if x >= 0.6 * med] or L
        m = min(L)
        return float(np.median([x for x in L if x <= 1.1 * m]))

    @property
    def calibration(self) -> str:
        if self.fixed_counts_per_lap:
            return "manual"
        if any(x > 0 for x in self.lap_lengths):
            return "measured"
        return "remembered" if self.prior_counts_per_lap else "none"

    @property
    def cm_per_count(self) -> Optional[float]:
        cpl = self.counts_per_lap
        return self.belt_cm / cpl if cpl else None

    def state(self) -> dict:
        """Current position (cm after the lap mark), distance (cm), speed (cm/s), laps, calibration."""
        out = {"count": None, "position_cm": None, "distance_cm": None, "speed_cm_s": None,
               "laps": max(0, len(self.laps) - 1), "lap_marks": len(self.laps),
               "counts_per_lap": self.counts_per_lap, "cm_per_count": self.cm_per_count,
               "forward": "not known yet" if self.reverse is None else ("reversed" if self.reverse else "normal"),
               "lap_lengths": list(self.all_lap_lengths[-6:]), "calibration": self.calibration,
               "aligned": bool(self.laps)}
        if not self.samples:
            return out
        sg = self.sign
        t1, c1 = self.samples[-1]
        out["count"] = sg * c1
        k = self.cm_per_count
        t0, c0 = next(p for p in self.samples if p[0] >= t1 - 0.3)
        if k:
            if t1 > t0:
                out["speed_cm_s"] = sg * (c1 - c0) * k / (t1 - t0)
            out["distance_cm"] = sg * (c1 - self.count0) * k
            ref = self.laps[-1][1] if self.laps else self.count0   # before the tape: from the start
            out["position_cm"] = (sg * (c1 - ref) * k) % self.belt_cm
        return out


class TreadmillDaq:
    """Streams all analog inputs (thread 1), polls digital lines and counters (thread 2) of all boards,
    and tracks the belt position from the encoder counter and the lap sensor."""

    def __init__(self, backend, rate: float = AI_RATE, encoder: str = ENCODER_CTR, lap_line: str = LAP_LINE,
                 belt_cm: float = BELT_CM):
        self.backend = backend
        self.rate = rate
        self.encoder, self.lap_line = encoder, lap_line
        self.reward_line = REWARD_LINE
        self.rewards: List[float] = []              # times of rewards given from here
        self.reward_log: List[Tuple[float, str]] = []   # (time, "button" / "tape" / "missed tape")
        self.reward_at_lap = False                  # give a reward each time the tape passes
        # licks (Dev2/ai0)
        self.lick_chan = LICK_AI
        self.lick_threshold = LICK_THRESHOLD_V
        self.licks: deque = deque(maxlen=100000)    # computer-clock times of the licks
        self._lick_det: Optional[LickDetector] = None
        self.lick_readout = True                    # pulse "readout lick sensor" at every lick
        self.reward_on_lick = False                 # a lick gives a reward ...
        self.lick_reward_gap_s = 2.0                # ... at most this often
        self._last_lick_reward = -1e9
        self.lap_reward_ms = float(REWARD_MS)
        self._lap_anchor: Optional[int] = None      # hardware count at the last tape (seen or expected)
        self._last_lap_reward = -1e9
        self.tracker = PositionTracker(belt_cm, reverse=False)   # forward = the way the mouse runs
        self.devices: List[DeviceInfo] = []
        self.streams: Dict[str, DeviceStream] = {}
        self.counters: Dict[str, object] = {}
        self.counts: Dict[str, deque] = {}          # chan -> deque of (t, count)
        self.di: Dict[str, object] = {}             # device -> digital reader
        self.di_excluded: Dict[str, set] = {}       # device -> lines not read (counter inputs, pulsed outputs)
        self.di_state: Dict[str, Dict[str, bool]] = {}
        self.di_events: deque = deque(maxlen=200000)   # (t, line, state)
        self.errors: List[str] = []
        self.lock = threading.Lock()
        self.di_lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self.events: List[Tuple[float, str]] = []   # (time, text): outputs pulsed etc.
        self.di_rate = 0.0                          # achieved digital polling rate (Hz)
        self.direction = 1                          # +1 forward / -1 backward (physical)
        # Which A/B order is forward is fixed by the wiring: on the LN treadmill B leads A when the
        # belt runs forward (measured on the rig). "Reverse direction" in the window flips it.
        self.quad_forward_sign = QUAD_FORWARD
        self.quad_votes = 0                         # clear readings: + for one order, - for the other
        self._quad_prev: Optional[Tuple[bool, bool]] = None
        self._quad_steps: deque = deque(maxlen=8)   # recent valid quadrature steps (+1/-1)
        self._hw_prev: Optional[int] = None
        self.enc_signed = 0                         # encoder count with the direction applied
        self._enc_hist: deque = deque(maxlen=4000)  # (time, enc_signed) at every counter read
        self._hw_hist: deque = deque(maxlen=2000)   # (time, raw up-only count)
        self._hist_lock = threading.Lock()          # the histories are shared by the polling threads
        self._di_prev_t: Dict[str, float] = {}      # time of each device's previous digital read

    # ------------------------------------------------------------------ start / stop
    def start(self) -> None:
        self.devices = self.backend.devices()
        if not self.devices:
            raise DaqError("No NI devices found. Plug in the treadmill boxes and check NI MAX "
                           "(Devices and Interfaces > NI-DAQmx Devices).")
        self.errors = []
        for d in self.devices:
            if d.ai:
                try:
                    inp = self.backend.open_ai(d, self.rate)
                    self.streams[d.name] = DeviceStream(d, inp, getattr(inp, "rate", self.rate))
                except DaqError as exc:
                    self.errors.append(str(exc))
            for c in d.ci:
                if c != self.encoder:
                    continue                      # unused counters would reserve PFI0 (port2/line0)
                term = ENCODER_TERM
                try:
                    try:
                        self.counters[c] = self.backend.open_counter(c, term)
                    except DaqError as exc:
                        if term is None:
                            raise
                        self.errors.append(f"{c} could not count on {term} ({exc}); counting its default input")
                        self.counters[c] = self.backend.open_counter(c)
                    self.counts[c] = deque(maxlen=int(KEEP_S * 200))
                except DaqError as exc:
                    self.errors.append(str(exc))
            self.di_excluded[d.name] = set()
            for line in (self.reward_line, READOUT_LICK, READOUT_DISPENSER):
                if line in (d.do or []):
                    # outputs, never read as inputs (a floating reward line could start the pump): low
                    self.di_excluded[d.name].add(line)
                    try:
                        self.backend.write_do(line, False)
                    except DaqError as exc:
                        self.errors.append(str(exc))
            self._open_di(d)
        if not self.streams and not self.counters and not self.di:
            raise DaqError("; ".join(self.errors) or "Nothing could be started.")
        self._stop.clear()
        self._threads = [threading.Thread(target=self._run_ai, name="treadmill-ai", daemon=True),
                         threading.Thread(target=self._run_enc, name="treadmill-encoder", daemon=True),
                         threading.Thread(target=self._run_di, name="treadmill-di", daemon=True)]
        for th in self._threads:
            th.start()

    def _open_di(self, d: DeviceInfo) -> None:
        """Open a digital reader for the device's lines. The counter inputs (port1 = PFI) may be
        reserved by a running counter, so fall back to fewer lines."""
        lines = [ln for ln in (d.di or d.do) if ln not in self.di_excluded[d.name]]
        if not lines:
            return
        # the encoder counter holds PFI1 (port1/line1); other PFI use is possible too. Drop as little
        # as possible: never the lap sensor line unless nothing else works.
        no_pfi1 = [ln for ln in lines if not ln.endswith("/port1/line1")]
        no_pfi0 = [ln for ln in lines if not ln.endswith("/port2/line0")]
        no_pfi = [ln for ln in no_pfi1 if not ln.endswith("/port2/line0")]
        no_port1 = [ln for ln in no_pfi1 if "/port1/" not in ln]
        last = None
        for attempt in (lines, no_pfi1, no_port1, no_pfi0, no_pfi):
            if not attempt:
                continue
            try:
                self.di[d.name] = self.backend.open_di(attempt)
                self.di_state[d.name] = {ln: False for ln in attempt}
                if len(attempt) < len(lines):
                    self.di_excluded[d.name].update(set(lines) - set(attempt))
                return
            except DaqError as exc:
                last = exc
        if last is not None:
            self.errors.append(f"{d.name} digital lines: {last}")

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=3)
        self._threads = []
        for obj in list(self.streams.values()):
            try:
                obj.inp.close()
            except Exception:
                pass
        for obj in list(self.counters.values()) + list(self.di.values()):
            try:
                obj.close()
            except Exception:
                pass
        self.streams, self.counters, self.di = {}, {}, {}

    @property
    def running(self) -> bool:
        return any(th.is_alive() for th in self._threads)

    def _run_ai(self) -> None:
        while not self._stop.is_set():
            for s in list(self.streams.values()):
                if s.error:
                    continue
                try:
                    block = s.inp.read()
                    t = time.perf_counter()
                    with self.lock:
                        s.ring.add(block.astype(np.float32))
                        if block.shape[1]:
                            s.clock.add(s.ring.total - 1, t)     # last sample read arrived by t
                    if block.shape[1] and self.lick_chan in s.inp.channels:
                        self._find_licks(s, block[s.inp.channels.index(self.lick_chan)], t)
                except Exception as exc:                       # e.g. USB unplugged
                    s.error = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            self._stop.wait(POLL_S)

    def _find_licks(self, s: "DeviceStream", x: np.ndarray, t_last: float) -> None:
        det = self._lick_det
        if det is None or det.rate != s.rate:
            det = self._lick_det = LickDetector(s.rate, self.lick_threshold)
            det.n_seen = s.ring.total - len(x)
        det.threshold = self.lick_threshold
        for i in det.add(x):
            t = t_last - (det.n_seen - 1 - i) / s.rate          # the block's last sample arrived by t_last
            self.licks.append(t)
            self._on_lick(t)

    def _on_lick(self, t: float) -> None:
        if self.lick_readout and self._has_do(READOUT_LICK):
            self._pulse_quietly(READOUT_LICK, READOUT_PULSE_MS)
        if self.reward_on_lick and t - self._last_lick_reward >= self.lick_reward_gap_s:
            self._last_lick_reward = t
            self.give_reward(self.lap_reward_ms, reason="lick")

    def _has_do(self, line: Optional[str]) -> bool:
        return bool(line) and any(line in (d.do or []) for d in self.devices)

    def _pulse_quietly(self, line: str, ms: float) -> None:
        """A readout pulse in a thread (an output line, never read): no event log, errors dropped."""
        def go():
            try:
                self.backend.pulse_do(line, ms)
            except Exception:
                pass
        threading.Thread(target=go, daemon=True).start()

    def lick_state(self, window_s: float = 5.0) -> dict:
        """Lick count, licks per second over the last window, seconds since the last lick."""
        lk = _copy(self.licks)
        now = time.perf_counter()
        recent = [x for x in lk if x >= now - window_s]
        return {"licks": len(lk), "rate_hz": len(recent) / window_s,
                "since_last_s": (now - lk[-1]) if lk else None}

    def _enc_device(self) -> Optional[str]:
        return QUAD_A.split("/")[0] if QUAD_A.split("/")[0] in self.di else None

    def _run_enc(self) -> None:
        """Fast loop for the encoder box's digital lines only (A, B, tape): the more often A/B are
        read, the faster the belt may move with its direction still seen."""
        n, t_rate = 0, time.perf_counter()
        while not self._stop.is_set():
            dev = self._enc_device()
            if dev is None:
                self._stop.wait(0.05)
                continue
            self._read_di(dev)
            n += 1
            now = time.perf_counter()
            if now - t_rate >= 1.0:
                self.di_rate = n / (now - t_rate)
                n, t_rate = 0, now
            time.sleep(0)                               # let the other threads run

    def _read_di(self, dev: str) -> None:
        with self.di_lock:
            rd = self.di.get(dev)
            if rd is None:
                return
            try:
                vals = rd.read()
            except Exception:
                return
            lines = list(rd.lines)
        t = time.perf_counter()
        t_prev = self._di_prev_t.get(dev, t)
        self._di_prev_t[dev] = t
        st = self.di_state.setdefault(dev, {})
        vd = dict(zip(lines, vals))
        if QUAD_A in vd and QUAD_B in vd:
            self._quad(vd[QUAD_A], vd[QUAD_B])
        for ln, v in zip(lines, vals):
            if st.get(ln) != v:
                st[ln] = v
                self.di_events.append((t, ln, v))
                if ln == self.lap_line and v and self.encoder in self.counters:
                    # the tape arrived between the previous read and this one: take the middle, and
                    # the encoder count at that moment (from the counter thread's history)
                    t_edge = (t_prev + t) / 2
                    raw_edge = self._raw_at(t_edge)
                    if raw_edge is None:
                        continue
                    with self.lock:
                        ok = self.tracker.add_lap_mark(t_edge, self._count_at(t_edge), raw_edge)
                    if ok:
                        self._lap_anchor = raw_edge
                        self._lap_reward("tape")

    def _run_di(self) -> None:
        """The other boxes' digital lines and the counters."""
        last_store = 0.0
        n, t_rate = 0, time.perf_counter()
        while not self._stop.is_set():
            enc_dev = self._enc_device()
            for dev in list(self.di):
                if dev != enc_dev:
                    self._read_di(dev)
            for c, ctr in list(self.counters.items()):
                try:
                    v = ctr.read()
                except Exception:
                    continue
                t = time.perf_counter()
                self._latest = getattr(self, "_latest", {})
                self._latest[c] = v
                if c == self.encoder:
                    self._apply_direction(v, t)
                    with self._hist_lock:
                        self._enc_hist.append((t, self.enc_signed))
                    self._check_missed_tape(v)
                if t - last_store >= 0.005:
                    with self.lock:
                        self.counts[c].append((t, v))
                        if c == self.encoder:
                            self.tracker.add_count(t, self.enc_signed)
            if time.perf_counter() - last_store >= 0.005:
                last_store = time.perf_counter()
            n += 1
            now = time.perf_counter()
            if self._enc_device() is None and now - t_rate >= 1.0:   # no encoder box: report this loop
                self.di_rate = n / (now - t_rate)
                n, t_rate = 0, now
            elif now - t_rate >= 1.0:
                n, t_rate = 0, now
            if not self.di and not self.counters:
                self._stop.wait(0.05)
            else:
                time.sleep(DI_POLL_S)

    # Gray-code order of (A, B) for one direction: 00 -> 10 -> 11 -> 01 -> 00
    _QUAD_ORDER = {(False, False): 0, (True, False): 1, (True, True): 2, (False, True): 3}

    def _direction_trusted(self) -> bool:
        """True if the polling sees every encoder step: 4 A/B changes per counted edge, and at least
        ~2.5 polls per change. Uses the hardware edge rate over the last 0.25 s."""
        with self._hist_lock:
            h = list(self._hw_hist)[-600:]
        if len(h) < 2 or self.di_rate <= 0:
            return False
        t1, c1 = h[-1]
        t0, c0 = next(((t, c) for t, c in h if t >= t1 - 0.25), h[0])
        if t1 - t0 < 0.05:
            return False
        edges_per_s = (c1 - c0) / (t1 - t0)
        return edges_per_s * 4 * 2.5 <= self.di_rate

    def _quad(self, a: bool, b: bool) -> None:
        """Direction from the polled encoder lines, only while the polling can follow every step.
        When the belt is too fast to follow, the last reliable direction is kept: the belt cannot
        reverse at speed, it has to slow down through zero, where the polling sees it again."""
        cur = (bool(a), bool(b))
        prev = self._quad_prev
        self._quad_prev = cur
        if not self._direction_trusted():
            self._quad_steps.clear()
            return
        if prev is None or prev == cur:
            return
        d = (self._QUAD_ORDER[cur] - self._QUAD_ORDER[prev]) % 4
        if d == 1:
            self._quad_steps.append(1)
        elif d == 3:
            self._quad_steps.append(-1)
        else:
            return
        tot = sum(self._quad_steps)
        if len(self._quad_steps) >= 8 and abs(tot) >= 6:      # clearly one way, not polling noise
            q = 1 if tot > 0 else -1
            self.quad_votes += q
            self.direction = q * self.quad_forward_sign

    def _apply_direction(self, hw: int, t: Optional[float] = None) -> None:
        """Hardware counts (up only) -> signed encoder count using the current direction."""
        with self._hist_lock:
            self._hw_hist.append((time.perf_counter() if t is None else t, hw))
        if self._hw_prev is not None:
            self.enc_signed += (hw - self._hw_prev) * self.direction
        self._hw_prev = hw

    def _raw_at(self, t: float) -> Optional[int]:
        """Hardware (up-only) encoder count at time t, interpolated between counter reads."""
        with self._hist_lock:
            h = list(self._hw_hist)[-400:]
        if not h:
            return None
        return int(round(float(np.interp(t, [p[0] for p in h], [float(p[1]) for p in h]))))

    def _count_at(self, t: float) -> int:
        """Signed encoder count at time t, interpolated between counter reads."""
        with self._hist_lock:
            h = list(self._enc_hist)[-400:]
        if not h:
            return self.enc_signed
        ts = np.array([p[0] for p in h])
        cs = np.array([p[1] for p in h], float)
        return int(round(float(np.interp(t, ts, cs))))

    def _encoder_count(self) -> Optional[int]:
        c = self.encoder
        ctr = self.counters.get(c)
        if ctr is None:
            return None
        try:
            v = ctr.read()
        except Exception:
            return getattr(self, "_latest", {}).get(c)
        self._latest = getattr(self, "_latest", {})
        self._latest[c] = v
        return v

    # ------------------------------------------------------------------ data access
    def recent(self, dev: str, seconds: float) -> Tuple[np.ndarray, np.ndarray]:
        """(times on the computer clock, channels x samples) for the last `seconds`."""
        s = self.streams[dev]
        with self.lock:
            data, i0 = s.ring.last(int(seconds * s.rate))
            off, per = s.clock.solve()
        t = off + (i0 + np.arange(data.shape[1])) * per
        return t, data.copy()

    def counter_state(self, chan: str) -> Tuple[Optional[int], float]:
        """(latest count, counts per second over the last second)."""
        with self.lock:
            q = list(self.counts.get(chan, ()))
        if not q:
            return None, 0.0
        t1, c1 = q[-1]
        old = [p for p in q if p[0] >= t1 - 1.0]
        t0, c0 = old[0]
        return c1, (c1 - c0) / (t1 - t0) if t1 > t0 else 0.0

    def counter_direction(self, chan: str) -> str:
        return getattr(self.counters.get(chan), "direction", "")

    def treadmill_state(self) -> dict:
        with self.lock:
            return self.tracker.state()

    def position_trace(self, seconds: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(times, position on the belt in cm, speed in cm/s) for the last `seconds`; empty until calibrated."""
        with self.lock:
            tr = self.tracker
            k, sg = tr.cm_per_count, tr.sign
            samples = [p for p in tr.samples if p[0] >= time.perf_counter() - seconds - 0.5]
            laps = list(tr.laps)
            c0 = tr.count0
        if not samples or not k:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        laps = [(-np.inf, c0 if c0 is not None else samples[0][1])] + laps   # before the tape: from the start
        a = np.array(samples, float)
        t, c = a[:, 0], a[:, 1]
        lt = np.array([x[0] for x in laps])
        lc = np.array([x[1] for x in laps], float)
        i = np.clip(np.searchsorted(lt, t, side="right") - 1, 0, len(lt) - 1)
        pos = (sg * (c - lc[i]) * k) % tr.belt_cm
        n = max(1, int(0.2 / 0.005))                       # speed over ~0.2 s
        sp = np.zeros_like(t)
        if len(t) > n:
            sp[n:] = sg * (c[n:] - c[:-n]) * k / np.maximum(t[n:] - t[:-n], 1e-6)
            sp[:n] = sp[n]
        keep = t >= t[-1] - seconds
        return t[keep], pos[keep], sp[keep]

    def lines(self, dev: str) -> Dict[str, bool]:
        return dict(self.di_state.get(dev, {}))

    def give_reward(self, ms: float = REWARD_MS, done: Optional[Callable[[Optional[str]], None]] = None,
                    reason: str = "button") -> None:
        t = time.perf_counter()
        self.rewards.append(t)
        self.reward_log.append((t, reason))
        self.pulse("do", self.reward_line, ms, done=done)
        if self._has_do(READOUT_DISPENSER):                 # the "readout dispenser" BNC follows
            self._pulse_quietly(READOUT_DISPENSER, ms)

    def _lap_reward(self, reason: str) -> None:
        """Reward at the tape (when switched on). At most one per second, so a tape that flickers
        under the sensor gives one drop."""
        if not self.reward_at_lap or self.reward_line is None:
            return
        if not any(self.reward_line in d.do for d in self.devices):
            return
        t = time.perf_counter()
        if t - self._last_lap_reward < 1.0:
            return
        self._last_lap_reward = t
        self.give_reward(self.lap_reward_ms, reason=reason)

    def _check_missed_tape(self, raw: int) -> None:
        """The tape sensor misses a pass now and then: once the belt has gone a lap and a bit past the
        last tape without a new one, count the tape as passed (for the reward)."""
        if self._lap_anchor is None:
            return
        cpl = self.tracker.counts_per_lap
        if cpl and raw - self._lap_anchor >= 1.12 * cpl:
            self._lap_anchor += int(round(cpl))
            self._lap_reward("missed tape")

    def pulse(self, kind: str, chan: str, ms: float, volts: float = 5.0,
              done: Optional[Callable[[Optional[str]], None]] = None) -> None:
        """Pulse a digital line ('do') or an analog output ('ao') in a thread. A digital line that is
        being read is taken out of the reading first (and stays an output afterwards)."""
        def go():
            err = None
            t = time.perf_counter()
            try:
                if kind == "do":
                    dev = chan.split("/")[0]
                    with self.di_lock:
                        rd = self.di.get(dev)
                        if rd is not None and chan in rd.lines:
                            rd.close()
                            del self.di[dev]
                            self.di_excluded[dev].add(chan)
                            self.di_state.get(dev, {}).pop(chan, None)
                            info = next(d for d in self.devices if d.name == dev)
                            self._open_di(info)
                    self.backend.pulse_do(chan, ms)         # polling carries on meanwhile
                else:
                    self.backend.pulse_ao(chan, volts, ms)
                self.events.append((t, f"pulse {chan} {ms:g} ms" + (f" {volts:g} V" if kind == "ao" else "")))
            except DaqError as exc:
                err = str(exc)
            if done:
                done(err)
        threading.Thread(target=go, daemon=True).start()

    # ------------------------------------------------------------------ snapshot
    def snapshot(self, path: str, seconds: float = 20.0, note: str = "") -> str:
        """Save the last `seconds` of everything as a zip of CSVs + info.json. Returns the path."""
        t_end = time.perf_counter()
        t_start = t_end - seconds
        info = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": self.backend.name,
                "seconds": seconds, "note": note, "ai_range_v": AI_RANGE, "devices": [], "errors": self.errors,
                "digital_poll_hz": round(self.di_rate, 1), "encoder": self.encoder, "lap_line": self.lap_line,
                "counter_direction": self.counter_direction(self.encoder), "treadmill": self.treadmill_state(),
                "belt_cm": self.tracker.belt_cm, "time_zero": "time_s is seconds from the start of the snapshot"}
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for name, s in self.streams.items():
                t, data = self.recent(name, seconds)
                buf = io.StringIO()
                chans = [c.split("/")[-1] for c in s.inp.channels]
                buf.write("time_s," + ",".join(f"{c}_V" for c in chans) + "\n")
                for k in range(data.shape[1]):
                    buf.write(f"{t[k] - t_start:.5f}," + ",".join(f"{v:.4f}" for v in data[:, k]) + "\n")
                z.writestr(f"{name}_analog.csv", buf.getvalue())
                info["devices"].append({"name": name, "product": s.info.product, "rate_hz": s.rate,
                                        "terminal_config": getattr(s.inp, "config", ""), "channels": chans,
                                        "error": s.error, "do_lines": s.info.do, "ao": s.info.ao,
                                        "digital_lines_read": list(getattr(self.di.get(name), "lines", []))})
            buf = io.StringIO()
            buf.write("counter,time_s,count\n")
            with self.lock:
                for c, q in self.counts.items():
                    for t, v in q:
                        if t >= t_start:
                            buf.write(f"{c},{t - t_start:.4f},{v}\n")
                laps = [(t - t_start, c) for t, c in self.tracker.laps if t >= t_start]
            z.writestr("counters.csv", buf.getvalue())
            buf = io.StringIO()
            buf.write("time_s,line,state\n")
            for t, ln, v in _copy(self.di_events):
                if t >= t_start:
                    buf.write(f"{t - t_start:.5f},{ln},{int(v)}\n")
            z.writestr("digital_events.csv", buf.getvalue())
            info["lap_marks"] = [{"time_s": round(t, 4), "count": c} for t, c in laps]
            info["events"] = [{"time_s": round(t - t_start, 4), "event": e} for t, e in self.events if t >= t_start]
            info["rewards"] = [{"time_s": round(t - t_start, 4), "reason": r} for t, r in self.reward_log
                               if t >= t_start]
            info["reward_at_tape"] = self.reward_at_lap
            info["licks"] = {"channel": self.lick_chan, "threshold_v": self.lick_threshold,
                             "reward_on_lick": self.reward_on_lick,
                             "times_s": [round(x - t_start, 4) for x in _copy(self.licks) if x >= t_start]}
            info["direction"] = {"now": self.direction, "quad_forward_sign": self.quad_forward_sign,
                                 "clear_readings": self.quad_votes, "trusted_now": self._direction_trusted()}
            z.writestr("info.json", json.dumps(info, indent=2))
        return path
