"""Live Streamlit dashboard for the ESP32 DS18B20 self-healing node."""

from __future__ import annotations

import math
import queue
import re
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import serial
import serial.tools.list_ports
import streamlit as st


THRESHOLD = 0.2667
REFRESH_SECONDS = 0.5
MAX_SAMPLES = 60


class SerialWorker:
    """Owns one serial connection and moves all I/O off Streamlit's UI thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lines: queue.Queue[str] = queue.Queue(maxsize=2000)
        self._commands: queue.Queue[str] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._connected = False
        self._error = ""
        self._port = ""
        self._baud = 115200

    def start(self, port: str, baud: int) -> None:
        self.disconnect()
        while True:
            try:
                self._lines.get_nowait()
            except queue.Empty:
                break
        while True:
            try:
                self._commands.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._port = port
            self._baud = baud
            self._error = ""
            self._connected = False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="esp32-serial-reader", daemon=True)
        self._thread.start()

    def disconnect(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=1.0)
        with self._lock:
            self._connected = False
        self._thread = None

    def send(self, command: str) -> None:
        if command not in {"F\n", "R\n"}:
            raise ValueError("Unsupported ESP32 command")
        self._commands.put(command)

    def drain_lines(self) -> list[str]:
        lines: list[str] = []
        while True:
            try:
                lines.append(self._lines.get_nowait())
            except queue.Empty:
                return lines

    def status(self) -> tuple[bool, str]:
        with self._lock:
            return self._connected, self._error

    def _run(self) -> None:
        try:
            with serial.Serial(self._port, self._baud, timeout=0.2, write_timeout=1) as device:
                with self._lock:
                    self._connected = True
                    self._error = ""
                while not self._stop.is_set():
                    try:
                        command = self._commands.get_nowait()
                    except queue.Empty:
                        command = ""
                    if command:
                        device.write(command.encode("ascii"))
                        device.flush()
                    raw = device.readline()
                    if raw:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if line:
                            try:
                                self._lines.put_nowait(line)
                            except queue.Full:
                                try:
                                    self._lines.get_nowait()
                                    self._lines.put_nowait(line)
                                except queue.Empty:
                                    pass
        except (serial.SerialException, OSError) as exc:
            with self._lock:
                self._error = (
                    f"Could not open/read {self._port}: {exc}. "
                    "Close Arduino Serial Monitor or any other app using this COM port, then reconnect."
                )
                self._connected = False
        finally:
            with self._lock:
                self._connected = False


@st.cache_resource
def serial_worker() -> SerialWorker:
    return SerialWorker()


def new_state() -> dict[str, Any]:
    return {
        "status": "CALIBRATING",
        "warmup": 0,
        "temperature": None,
        "baseline": None,
        "baseline_samples": [],
        "mse": None,
        "threshold": THRESHOLD,
        "inference_us": None,
        "bus_ok": None,
        "recoveries": 0,
        "last_recovery_ms": None,
        "last_event": "",
        "fault": None,
        "bus_fault_latched": False,
        "temps": deque(maxlen=MAX_SAMPLES),
        "mses": deque(maxlen=MAX_SAMPLES),
        "history": deque(maxlen=100),
        "last_sample_time": None,
    }


def record_history(state: dict[str, Any], category: str, explanation: str, recovery: str = "—") -> None:
    state["history"].appendleft(
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Event": category,
            "Explanation": explanation,
            "Recovery": recovery,
        }
    )


def set_fault(state: dict[str, Any], fault: dict[str, Any]) -> None:
    current_fault = state.get("fault")
    if current_fault and current_fault.get("classification") == fault["classification"]:
        return
    state["fault"] = fault
    state["status"] = fault["kind"]
    record_history(state, fault["classification"], fault["what"], "Pending")


def set_thermal_fault(state: dict[str, Any]) -> None:
    if state.get("bus_fault_latched"):
        return
    state["bus_ok"] = True
    set_fault(
        state,
        {
            "kind": "THERMAL ALERT",
            "classification": "Fault Type 1: Thermal Anomaly",
            "what": (
                "The TinyML autoencoder reported a reconstruction error above the configured "
                "0.2667 threshold, indicating a thermal pattern outside its learned envelope."
            ),
            "action": "Inspect thermal load and cooling; verify the sensor is mounted correctly.",
            "evidence": {},
        },
    )


def set_bus_fault(state: dict[str, Any], line: str, safe_state: bool = False) -> None:
    status = "SAFE_STATE" if safe_state else "BUS_FAULT"
    explanation = (
        "Hardware / Power Disconnection Detected: The ESP32 lost 1-Wire presence from the DS18B20 "
        "sensor (3V3 power, GND, or GPIO 4 data line disconnected). Three automatic 600 µs 1-Wire "
        "bus resets could not restore hardware response, so the system entered Safe State to prevent "
        "false thermal readings. Reconnect the sensor wires and click 'Reset / Recover (R)'."
    )
    set_fault(
        state,
        {
            "kind": status,
            "classification": "Hardware / Power Disconnection Detected",
            "what": explanation,
            "action": "Reconnect the sensor wires and click 'Reset / Recover (R)'.",
            "evidence": {},
        },
    )
    state.update(
        status=status,
        bus_fault_latched=True,
        bus_ok=False,
        temperature=None,
        mse=None,
        inference_us=None,
        last_event=line,
    )


def clear_bus_fault(state: dict[str, Any]) -> None:
    if state.get("bus_fault_latched"):
        state["bus_fault_latched"] = False
        state["fault"] = None


def parse_line(state: dict[str, Any], line: str) -> None:
    """Update dashboard state from one line emitted by the supplied firmware."""
    state.setdefault("baseline_samples", [])
    state.setdefault("bus_fault_latched", state.get("status") in {"BUS FAULT", "BUS_FAULT", "SAFE_STATE"})

    upper_line = line.upper()
    if "BUS_ERROR" in upper_line or "ALERT [FAULT TYPE 2]" in upper_line:
        set_bus_fault(
            state,
            line,
            safe_state="[RECOVERY FAILED]" in upper_line or "ENTERING SAFE STATE!" in upper_line,
        )
        return
    if "[RECOVERY FAILED]" in upper_line or "ENTERING SAFE STATE!" in upper_line:
        set_bus_fault(state, line, safe_state=True)
        if state["history"] and state["history"][0]["Recovery"] == "Pending":
            state["history"][0]["Recovery"] = "Failed — Safe State"
        return

    warmup = re.search(r"\[WARMUP\s+(\d+)/(\d+)\]\s+Ambient Temp:\s*(-?[\d.]+)\s*C", line)
    if warmup:
        clear_bus_fault(state)
        state["bus_ok"] = True
        state["status"] = "CALIBRATING"
        state["warmup"] = int(warmup.group(1))
        state["temperature"] = float(warmup.group(3))
        state["temps"].append({"time": datetime.now(), "value": state["temperature"]})
        state["last_event"] = line
        return

    baseline = re.search(r"\[BASELINE LOCKED\]\s+Ambient Room Temp\s*=\s*(-?[\d.]+)\s*C", line)
    if baseline:
        state["baseline"] = float(baseline.group(1))
        state["baseline_samples"].clear()
        state["warmup"] = 10
        state["last_event"] = line
        return

    normal = re.search(
        r"STATUS:\s*NORMAL\s*\|\s*Temp:\s*(-?[\d.]+)\s*C\s*\|\s*1-Wire:\s*(\w+)"
        r"\s*\|\s*TinyML MSE:\s*([\d.]+)\s*/\s*([\d.]+)\s*\|\s*Inf:\s*(\d+)\s*us",
        line,
    )
    if normal:
        temp, bus, mse, threshold, latency = normal.groups()
        temperature = float(temp)
        mse_value = float(mse)
        bus_healthy = bus.upper() == "OK"
        if not bus_healthy:
            set_bus_fault(state, line)
            return
        clear_bus_fault(state)
        if state["baseline"] is None:
            state["baseline_samples"].append(temperature)
            if len(state["baseline_samples"]) >= 10:
                state["baseline"] = sum(state["baseline_samples"][:10]) / 10
                state["baseline_samples"] = state["baseline_samples"][10:]
        within_baseline = state["baseline"] is None or abs(temperature - state["baseline"]) <= 2.5
        is_normal = bus_healthy and mse_value <= THRESHOLD and within_baseline
        state.update(
            status=(
                "NORMAL"
                if is_normal
                else "THERMAL ALERT"
                if mse_value > THRESHOLD
                else "BASELINE DEVIATION"
            ),
            temperature=temperature,
            bus_ok=bus_healthy,
            mse=mse_value,
            threshold=float(threshold),
            inference_us=int(latency),
            warmup=10,
        )
        if is_normal:
            state["fault"] = None
        elif mse_value > THRESHOLD:
            set_thermal_fault(state)
        state["temps"].append({"time": datetime.now(), "value": temperature})
        state["mses"].append({"time": datetime.now(), "value": mse_value})
        state["last_sample_time"] = datetime.now()
        state["last_event"] = line
        return

    if "ALERT [FAULT TYPE 1]" in line:
        set_thermal_fault(state)
    elif line.startswith("Current Temp:"):
        match = re.search(
            r"Current Temp:\s*(-?[\d.]+)\s*C\s*\|\s*Window Mean:\s*(-?[\d.]+)\s*C"
            r"\s*\|\s*Max Delta:\s*([\d.]+)\s*C",
            line,
        )
        if match and state["fault"] and not state.get("bus_fault_latched"):
            current, mean, delta = match.groups()
            state["fault"]["evidence"].update(
                {"Current Temp": f"{current} °C", "Window Mean": f"{mean} °C", "Max Delta": f"{delta} °C"}
            )
            state["temperature"] = float(current)
            state["temps"].append({"time": datetime.now(), "value": float(current)})
    elif line.startswith("TinyML MSE Score:"):
        match = re.search(r"Score:\s*([\d.]+)\s*\(Threshold:\s*([\d.]+)\s*\|\s*Ratio:\s*([\d.]+)x", line)
        if match and not state.get("bus_fault_latched"):
            mse, threshold, ratio = match.groups()
            state["mse"] = float(mse)
            state["threshold"] = float(threshold)
            state["mses"].append({"time": datetime.now(), "value": float(mse)})
            if state["fault"]:
                state["fault"]["evidence"].update(
                    {"MSE Score": mse, "Threshold": threshold, "Risk Ratio": f"{ratio}x"}
                )
            if float(mse) > THRESHOLD:
                set_thermal_fault(state)
    elif line.startswith("Evidence:"):
        match = re.search(r"(\d+)\s+consecutive invalid reads\s+\(raw=([-\d.]+)\s*C\)", line)
        if match and state["fault"]:
            count, raw = match.groups()
            state["fault"]["evidence"].update(
                {"Consecutive Invalid Reads": count, "Raw Reading": f"{raw} °C"}
            )
    elif line.startswith("Diagnosis:") and state["fault"]:
        diagnosis = line.partition(":")[2].strip()
        state["fault"]["evidence"]["Firmware Diagnosis"] = diagnosis
        inference = re.search(r"\bInf:\s*(\d+)\s*us", diagnosis)
        if inference:
            state["inference_us"] = int(inference.group(1))

    if "[RECOVERY INITIATED]" in line:
        if not state.get("bus_fault_latched"):
            state["status"] = "HEALING"
        state["last_event"] = line
    elif "[RECOVERY SUCCESSFUL]" in line:
        match = re.search(r"restored in\s+(\d+)\s*ms\s*\(Recoveries:\s*(\d+)\)", line)
        if match:
            latency, count = match.groups()
            state["last_recovery_ms"] = int(latency)
            state["recoveries"] = int(count)
            if state["history"]:
                state["history"][0]["Recovery"] = f"{latency} ms"
            else:
                record_history(state, "Recovery successful", line, f"{latency} ms")
        state["status"] = "HEALING"
        state["bus_ok"] = True
        clear_bus_fault(state)
        temp = re.search(r"reading\s+\(([-\d.]+)\s*C\)", line)
        if temp:
            state["temperature"] = float(temp.group(1))
            state["temps"].append({"time": datetime.now(), "value": float(temp.group(1))})
        state["fault"] = None
        state["last_event"] = line


def inject_demo(state: dict[str, Any], command: str) -> None:
    if command == "F":
        set_bus_fault(state, "Demo: communication fault injected")
        state["fault"]["evidence"].update(
            {"Consecutive Invalid Reads": "4", "Raw Reading": "-127.0 °C"}
        )
    else:
        state.update(
            status="CALIBRATING",
            warmup=0,
            temperature=None,
            baseline=None,
            baseline_samples=[],
            fault=None,
            bus_fault_latched=False,
            bus_ok=None,
        )
        state["last_event"] = "Demo: reset and baseline recalibration"
        record_history(state, "Demo reset", state["last_event"])


def demo_tick(state: dict[str, Any]) -> None:
    now = time.monotonic()
    if state.get("_demo_last_tick") and now - state["_demo_last_tick"] < 0.75:
        return
    state["_demo_last_tick"] = now
    if state["warmup"] < 10:
        state["warmup"] += 1
        state["temperature"] = round(26.0 + 0.28 * math.sin(now), 2)
        state["temps"].append({"time": datetime.now(), "value": state["temperature"]})
        state["status"] = "CALIBRATING"
        if state["warmup"] == 10:
            state["baseline"] = state["temperature"]
            state["baseline_samples"].clear()
            state["last_event"] = f"[BASELINE LOCKED] Ambient Room Temp = {state['baseline']:.2f} C"
        return
    if state["status"] in {"BUS_FAULT", "SAFE_STATE", "BUS FAULT", "THERMAL ALERT"}:
        return
    state.update(status="NORMAL", bus_ok=True, inference_us=13)
    state["temperature"] = round(26.0 + 0.28 * math.sin(now / 3), 2)
    state["mse"] = round(0.015 + 0.001 * abs(math.sin(now / 4)), 4)
    state["threshold"] = THRESHOLD
    state["temps"].append({"time": datetime.now(), "value": state["temperature"]})
    state["mses"].append({"time": datetime.now(), "value": state["mse"]})
    state["last_sample_time"] = datetime.now()


def plot_chart(samples: deque, title: str, color: str, baseline: float | None = None) -> go.Figure:
    frame = pd.DataFrame(list(samples))
    figure = go.Figure()
    if not frame.empty:
        figure.add_trace(
            go.Scatter(
                x=frame["time"],
                y=frame["value"],
                mode="lines",
                name=title,
                line={"color": color, "width": 2.5},
                fill="tozeroy",
                fillcolor="rgba(34, 211, 238, 0.08)" if "Temperature" in title else "rgba(251, 113, 133, 0.08)",
            )
        )
    if baseline is not None:
        figure.add_hline(
            y=baseline,
            line_dash="dash",
            line_color="#fbbf24",
            annotation_text=f"Ambient baseline {baseline:.2f} °C",
            annotation_position="top left",
        )
    if title == "Reconstruction Error":
        figure.add_hline(
            y=THRESHOLD,
            line_dash="dash",
            line_color="#fb7185",
            annotation_text=f"Threshold {THRESHOLD}",
            annotation_position="top left",
        )
    figure.update_layout(
        title=title,
        height=300,
        margin={"l": 8, "r": 18, "t": 46, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#cbd5e1", "size": 11},
        xaxis={"showgrid": False, "linecolor": "#334155"},
        yaxis={"gridcolor": "#263449", "zerolinecolor": "#334155"},
        showlegend=False,
    )
    return figure


st.set_page_config(
    page_title="Thermal Node | Self-Healing Monitor",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { color-scheme: dark; }
    html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
    .stApp { background: radial-gradient(ellipse at 10% 0%, #142238 0%, #0b1220 48%, #080e18 100%); color: #e2e8f0; }
    .block-container { max-width: 1500px; padding-top: 1.6rem; padding-bottom: 4rem; }
    h1, h2, h3 { letter-spacing: -0.035em; }
    .eyebrow { color:#67e8f9; font:500 11px 'DM Mono',monospace; letter-spacing:.16em; text-transform:uppercase; }
    .page-title { font-size:clamp(23px,3vw,34px); font-weight:800; line-height:1.2; margin:.35rem 0 .4rem; }
    .subtle { color:#94a3b8; font-size:13px; }
    .section-label { color:#94a3b8; font:500 11px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:.14em; margin:1.1rem 0 .55rem; }
    .status-card { border:1px solid; border-radius:14px; padding:19px 22px; margin:12px 0 18px; }
    .status-card h2 { font-size:20px; margin:0 0 5px; font-weight:800; }
    .status-card p { margin:0; color:#cbd5e1; font-size:13px; }
    .calibrating { background:linear-gradient(100deg,#102b47,#122033); border-color:#2563a6; color:#7dd3fc; }
    .normal { background:linear-gradient(100deg,#0d322e,#102720); border-color:#168363; color:#6ee7b7; }
    .thermal { background:linear-gradient(100deg,#492b11,#321b19); border-color:#d97706; color:#fcd34d; }
    .busfault { background:linear-gradient(100deg,#451c29,#311724); border-color:#be334d; color:#fda4af; }
    .healing { background:linear-gradient(100deg,#0c3442,#102b38); border-color:#0891b2; color:#67e8f9; }
    .fault-card { background:#151d2b; border:1px solid #334155; border-left:4px solid #fb7185; border-radius:12px; padding:19px 22px; }
    .fault-card h3 { margin:.25rem 0 .8rem; color:#f8fafc; font-size:19px; }
    .fault-card p { color:#cbd5e1; line-height:1.6; margin:.45rem 0; font-size:13px; }
    .fault-card strong { color:#fda4af; }
    .evidence { color:#cbd5e1; font:12px 'DM Mono',monospace; background:#0b1220; border-radius:8px; padding:10px 12px; margin:8px 0; }
    div[data-testid="stMetric"] { background:linear-gradient(145deg,#131e2d,#101927); border:1px solid #263449; padding:15px 17px; border-radius:12px; min-height:125px; }
    div[data-testid="stMetricLabel"] { color:#94a3b8; font-size:12px; }
    div[data-testid="stMetricValue"] { color:#f1f5f9; font-weight:700; }
    div[data-testid="stMetricDelta"] { font-size:12px; }
    .stButton>button { border-radius:9px; font-weight:700; min-height:42px; }
    div[data-testid="stDataFrame"] { border:1px solid #263449; border-radius:10px; }
    .stProgress > div > div > div > div { background:#38bdf8; }
    hr { border-color:#263449; }
    </style>
    """,
    unsafe_allow_html=True,
)

state = st.session_state.setdefault("telemetry", new_state())
state.setdefault("baseline_samples", [])
state.setdefault("bus_fault_latched", state.get("status") in {"BUS FAULT", "BUS_FAULT", "SAFE_STATE"})
if state["bus_fault_latched"]:
    set_bus_fault(
        state,
        state.get("last_event") or "Existing latched 1-Wire bus fault",
        safe_state=state["status"] in {"SAFE_STATE"},
    )
st.session_state.setdefault("baseline_temp", state["baseline"])
worker = serial_worker()

st.markdown('<div class="eyebrow">Embedded intelligence / live telemetry</div>', unsafe_allow_html=True)
st.markdown('<div class="page-title">AI-Driven Self-Healing Embedded System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">Thermal Node · ESP32-WROOM-32 · DS18B20 · TinyML anomaly detection</div>', unsafe_allow_html=True)

with st.container(border=True):
    top = st.columns([1.2, 1, 0.75, 0.85, 0.85, 1, 1], vertical_alignment="bottom")
    ports = sorted({port.device for port in serial.tools.list_ports.comports()} | {"COM10"})
    port = top[0].selectbox("COM Port", ports, index=ports.index("COM10") if "COM10" in ports else 0)
    baud = top[1].selectbox("Baud rate", [115200, 9600, 57600, 230400], index=0)
    connected, serial_error = worker.status()
    if top[2].button("Disconnect" if connected else "Connect", type="primary", use_container_width=True):
        if connected:
            worker.disconnect()
        else:
            worker.start(port, int(baud))
    demo_mode = top[3].toggle("Demo mode", value=st.session_state.get("demo_mode", False), key="demo_mode")
    if top[4].button("Inject Comm Fault (F)", use_container_width=True, disabled=not (connected or demo_mode)):
        if demo_mode:
            inject_demo(state, "F")
        else:
            worker.send("F\n")
    if top[5].button("Reset / Recover (R)", use_container_width=True, disabled=not (connected or demo_mode)):
        if demo_mode:
            inject_demo(state, "R")
        else:
            worker.send("R\n")
    top[6].markdown(
        f'<div class="subtle" style="text-align:right;padding-bottom:10px">'
        f'<span style="color:{"#6ee7b7" if connected else "#94a3b8"}">●</span> '
        f'{"SERIAL CONNECTED" if connected else "SERIAL DISCONNECTED"}</div>',
        unsafe_allow_html=True,
    )

if serial_error:
    st.error(serial_error)
if demo_mode:
    demo_tick(state)
elif connected:
    for telemetry_line in worker.drain_lines():
        parse_line(state, telemetry_line)
    is_connected, serial_error = worker.status()
    if serial_error:
        st.error(serial_error)
    if not is_connected:
        st.warning("Serial connection ended. Check the device and reconnect.")
st.session_state.baseline_temp = state["baseline"]

if state["status"] == "CALIBRATING":
    headline = "CALIBRATING — LEARNING AMBIENT BASELINE"
    detail = f"Collecting valid temperature samples · {state['warmup']}/10"
    class_name = "calibrating"
elif state["status"] == "NORMAL":
    headline = "SYSTEM NORMAL — 1-WIRE HEALTHY & TINYML WITHIN ENVELOPE"
    detail = "Sensor response valid · reconstruction error below the anomaly threshold."
    class_name = "normal"
elif state["status"] == "BASELINE DEVIATION":
    headline = "MONITORING — OUTSIDE CALIBRATED BASELINE ENVELOPE"
    detail = "Firmware reports NORMAL and MSE is below threshold; no fault is asserted."
    class_name = "calibrating"
elif state["status"] == "THERMAL ALERT":
    headline = "HIGH ALERT: ABNORMAL TEMPERATURE PATTERN DETECTED"
    detail = "TinyML reconstruction error exceeded the configured thermal envelope."
    class_name = "thermal"
elif state["status"] in {"BUS_FAULT", "SAFE_STATE", "BUS FAULT"}:
    headline = "CRITICAL FAULT: DS18B20 WIRE / POWER DISCONNECTED — SAFE STATE"
    detail = "1-Wire sensor presence was lost. Reconnect the sensor and use Reset / Recover (R)."
    class_name = "busfault"
else:
    headline = "SELF-HEALING ACTIVE"
    recovery = f" · Last recovery completed in {state['last_recovery_ms']} ms" if state["last_recovery_ms"] is not None else ""
    detail = f"1-Wire reset and DS18B20 reinitialization in progress{recovery}."
    class_name = "healing"

st.markdown(
    f'<div class="status-card {class_name}"><h2>{headline}</h2><p>{detail}</p></div>',
    unsafe_allow_html=True,
)
if state["status"] == "CALIBRATING":
    st.progress(min(state["warmup"] / 10, 1.0), text=f"Baseline calibration · {state['warmup']} of 10 samples")

st.markdown('<div class="section-label">Live system indicators</div>', unsafe_allow_html=True)
kpis = st.columns(4)
temperature = state["temperature"]
baseline = st.session_state.baseline_temp
disconnected = state.get("bus_fault_latched") or state["status"] in {"BUS_FAULT", "SAFE_STATE"}
temp_display = "N/A (Disconnected)" if disconnected else f"{temperature:.2f} °C" if temperature is not None else "—"
temp_delta = (
    "Sensor disconnected"
    if disconnected
    else f"{temperature - baseline:+.2f} °C from ambient"
    if temperature is not None and baseline is not None
    else "Baseline pending"
)
mse = state["mse"]
ratio = f"{mse / state['threshold']:.2f}× risk ratio" if mse is not None and state["threshold"] else "Awaiting inference"
bus_label = (
    "FAULT / DISCONNECTED"
    if disconnected
    else "OK"
    if state["bus_ok"] is True
    else "FAULT"
    if state["bus_ok"] is False
    else "—"
)
latency_label = f"Inf: {state['inference_us']} us" if state["inference_us"] is not None else "Inference pending"
kpis[0].metric("LIVE TEMPERATURE", temp_display, temp_delta)
kpis[1].metric(
    "TINYML ANOMALY SCORE",
    f"{mse:.4f} MSE" if mse is not None else "—",
    f"Threshold {state['threshold']:.4f} · {ratio}",
    delta_color="inverse" if mse is not None and mse > state["threshold"] else "normal",
)
kpis[2].metric("1-WIRE BUS HEALTH", bus_label, latency_label)
kpis[3].metric(
    "SUCCESSFUL RECOVERIES",
    str(state["recoveries"]),
    f"Last recovery: {state['last_recovery_ms']} ms" if state["last_recovery_ms"] is not None else "No recovery recorded",
)

st.markdown('<div class="section-label">Live telemetry · latest 60 samples</div>', unsafe_allow_html=True)
chart_cols = st.columns(2)
chart_cols[0].plotly_chart(
    plot_chart(state["temps"], "Temperature", "#22d3ee", baseline),
    use_container_width=True,
    config={"displayModeBar": False},
)
chart_cols[1].plotly_chart(
    plot_chart(state["mses"], "Reconstruction Error", "#fb7185"),
    use_container_width=True,
    config={"displayModeBar": False},
)

st.markdown('<div class="section-label">Fault diagnosis & operator guidance</div>', unsafe_allow_html=True)
if state["fault"]:
    fault = state["fault"]
    evidence = fault["evidence"]
    evidence_html = " &nbsp;·&nbsp; ".join(
        f"<b>{key}:</b> {value}" for key, value in evidence.items()
    ) or "Awaiting additional evidence lines from firmware."
    st.markdown(
        f'<div class="fault-card"><div class="eyebrow">{fault["classification"]}</div>'
        f'<h3>Root-cause assessment</h3>'
        f'<p><strong>What happened</strong><br>{fault["what"]}</p>'
        f'<div class="evidence">{evidence_html}</div>'
        f'<p><strong>Recommended operator action</strong><br>{fault["action"]}</p></div>',
        unsafe_allow_html=True,
    )
elif state["status"] == "NORMAL":
    st.success(
        "System Normal: Temperature is within the calibrated ambient baseline envelope and "
        "TinyML reconstruction error (MSE) is below 0.2667."
    )
elif state["status"] == "HEALING":
    st.info("The controller is attempting automatic recovery. Successful recovery clears the active fault.")
else:
    st.info("No active fault. A health summary will appear after baseline calibration and the first TinyML inference.")

with st.expander("Event & Recovery History Log", expanded=False):
    if state["history"]:
        st.dataframe(pd.DataFrame(list(state["history"])), use_container_width=True, hide_index=True)
    else:
        st.caption("No fault or recovery events have been recorded in this session.")
with st.expander("Latest serial event", expanded=False):
    st.code(state["last_event"] or "Waiting for telemetry…", language="text")

time.sleep(REFRESH_SECONDS)
st.rerun()
