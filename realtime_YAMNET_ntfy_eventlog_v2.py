import html
import json
import os
import threading
import time
import wave
from collections import deque
from datetime import datetime, timedelta
from urllib.parse import quote

# YAMNet is defined with the legacy tf.keras API. This must be set before
# TensorFlow is imported anywhere in the process. requirements.txt installs the
# matching tf-keras package; the .bat launchers set this too.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import GPUtil
import noisereduction_algo as nr
import numpy as np
import plotly.graph_objects as go
import psutil
import pyaudio
import requests
import streamlit as st
import tensorflow as tf
from yamnet import params, yamnet as yamnet_model

NTFY_TOPIC_DEFAULT = "maggimiau"
DEFAULT_CAT_LABELS = "Cat,Meow,Cat meowing,Caterwaul,Animal,Domestic animals,pets,fowl,Purr,Growling,Screaming,Yip,Whimper,Squeal,Screech,Roaring cats (lions, tigers),Cricket,Bird vocalization, bird call, bird song"
DEFAULT_EXCLUDED_LABELS_TEXT = (
    "Silence\n"
    "Inside, small room\n"
    "Mechanical fan\n"
    "Air conditioning\n"
    "Hum\n"
    "Noise\n"
    "Environmental noise\n"
    "Mains hum\n"
    "White noise\n"
    "Pink noise\n"
    "Wind noise (microphone)"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "cat_detector_config.json")
YAMNET_DIR = os.path.join(BASE_DIR, "yamnet")
MODEL_PATH = os.path.join(YAMNET_DIR, "yamnet.h5")
CLASS_MAP_PATH = os.path.join(YAMNET_DIR, "yamnet_class_map.csv")
MEOW_CLIPS_DIR = os.path.join(BASE_DIR, "meow_clips")

ANALYSIS_WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
DEFAULT_GRAPH_HISTORY_LENGTH = 120
GRAPH_WINDOW_SECONDS = 30.0
MEOW_CLIP_SECONDS = 3.0
MAX_SAVED_MEOW_CLIPS = 50
DISPLAY_SMOOTHING_WINDOW = 3
UI_REFRESH_SECONDS = 0.5

DEFAULT_CONFIG = {
    "ntfy_topic": NTFY_TOPIC_DEFAULT,
    "cat_name": "Maggi",
    "cat_labels_text": DEFAULT_CAT_LABELS,
    "excluded_labels_text": DEFAULT_EXCLUDED_LABELS_TEXT,
    "cat_threshold": 0.05,
    "window_seconds": 60,
    "trigger_meow_seconds": 5,
    "notify_cooldown_seconds": 10,
    "min_gap_between_events": 0.8,
    "priority": "high",
    "tags": "cat,warning,sound",
    "input_gain": 8.0,
    "noise_reduction_enabled": True,
    "hop_seconds": HOP_SECONDS,
    "analysis_window_seconds": ANALYSIS_WINDOW_SECONDS,
    "graph_history_length": DEFAULT_GRAPH_HISTORY_LENGTH,
    "selected_input_device_id": "",
}
CONFIG_KEYS = tuple(DEFAULT_CONFIG.keys())
STATE_CONFIG_KEYS = CONFIG_KEYS + ("selected_input_device",)


def load_config():
    if not os.path.exists(CONFIG_FILE):
        return dict(DEFAULT_CONFIG)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        merged = dict(DEFAULT_CONFIG)
        merged.update(loaded)
        return merged
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_config():
    config = {key: st.session_state.get(key, DEFAULT_CONFIG[key]) for key in CONFIG_KEYS}
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
    except Exception as e:
        st.sidebar.error(f"Could not save config: {e}")


def save_device_preference(device_id):
    """Persist only the microphone choice so it survives restarts."""
    try:
        data = {}
        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        data["selected_input_device_id"] = device_id
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        st.sidebar.warning(f"Could not remember microphone selection: {e}")


def send_ntfy(topic, title, message, priority="high", tags="cat,loudspeaker"):
    topic = (topic or "").strip()
    if not topic:
        raise ValueError("ntfy topic is empty")
    url = f"https://ntfy.sh/{quote(topic, safe='')}"
    headers = {
        "Title": title,
        "Priority": priority,
        "Tags": tags,
    }
    response = requests.post(url, data=message.encode("utf-8"), headers=headers, timeout=10)
    response.raise_for_status()
    return response


def parse_cat_labels(text):
    return {label.strip() for label in (text or "").split(",") if label.strip()}


def parse_excluded_labels(text):
    return {label.strip() for label in (text or "").splitlines() if label.strip()}


class SharedState:
    def __init__(self):
        self._lock = threading.RLock()
        self.config = {}
        self.paused = True
        self.stop_event = threading.Event()
        self.error = None
        self.last_ntfy_error = None
        self.last_ntfy_success_time = 0.0
        self.last_ntfy_success_message = ""
        self.last_ntfy_time = 0.0

        self.history_predictions = deque()
        self.history_timestamps = deque()
        self.meow_events = deque()
        self.trigger_intervals = deque()
        self.meow_event_log = deque(maxlen=200)
        self.meow_clips = deque(maxlen=50)

        self.current_meow_start = None
        self.current_meow_last = None

        self.latest_scores = None
        self.latest_top_label = ""
        self.latest_top_score = 0.0
        self.db_level = -120.0
        self.frames_processed = 0

        self.cpu_percent = 0.0
        self.memory_percent = 0.0
        self.gpu_stats = None

    def update_config(self, values):
        with self._lock:
            for key, value in values.items():
                if key not in STATE_CONFIG_KEYS:
                    continue
                self.config[key] = value
            hop = float(self.config.get("hop_seconds", HOP_SECONDS))
            needed = int(GRAPH_WINDOW_SECONDS / max(hop, 0.01)) + 5
            maxlen = max(int(self.config.get("graph_history_length", DEFAULT_GRAPH_HISTORY_LENGTH)), needed)
            if self.history_predictions.maxlen != maxlen or self.history_timestamps.maxlen != maxlen:
                self.history_predictions = deque(self.history_predictions, maxlen=maxlen)
                self.history_timestamps = deque(self.history_timestamps, maxlen=maxlen)

    def get_config(self):
        with self._lock:
            return dict(self.config)

    def set_paused(self, paused):
        with self._lock:
            self.paused = bool(paused)

    def is_paused(self):
        with self._lock:
            return self.paused

    def request_stop(self):
        self.stop_event.set()

    def is_stopped(self):
        return self.stop_event.is_set()

    def reset_detection(self):
        with self._lock:
            self.meow_events.clear()
            self.trigger_intervals.clear()
            self.meow_event_log.clear()
            self.current_meow_start = None
            self.current_meow_last = None
            self.latest_scores = None
            self.latest_top_label = ""
            self.latest_top_score = 0.0
            self.db_level = -120.0
            self.error = None
            self.last_ntfy_error = None
            self.last_ntfy_success_time = 0.0
            self.last_ntfy_success_message = ""
            self.last_ntfy_time = 0.0
            self.frames_processed = 0

    def clear_log(self):
        with self._lock:
            self.meow_event_log.clear()

    def set_error(self, message):
        with self._lock:
            self.error = message

    def set_ntfy_error(self, message):
        with self._lock:
            self.last_ntfy_error = message
            self.last_ntfy_success_time = 0.0
            self.last_ntfy_success_message = ""

    def set_ntfy_success(self, message=""):
        with self._lock:
            self.last_ntfy_error = None
            self.last_ntfy_success_time = time.time()
            self.last_ntfy_success_message = message

    def add_meow_clip(self, path):
        with self._lock:
            self.meow_clips.appendleft(
                {
                    "path": str(path),
                    "name": os.path.basename(str(path)),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

    def record_stats(self, cpu_percent, memory_percent, gpu_stats):
        with self._lock:
            self.cpu_percent = cpu_percent
            self.memory_percent = memory_percent
            self.gpu_stats = gpu_stats

    def _meow_seconds(self, now):
        window_seconds = float(self.config.get("window_seconds", 60))
        window_start = now - window_seconds
        total = 0.0
        for start, end in self.trigger_intervals:
            total += max(0.0, min(end, now) - max(start, window_start))
        if self.current_meow_start is not None and self.current_meow_last is not None:
            total += max(0.0, min(self.current_meow_last, now) - max(self.current_meow_start, window_start))
        return total

    def record_frame(self, window_scores, class_names, db_level, now):
        notify_payload = None
        with self._lock:
            cfg = dict(self.config)
            hop_seconds = float(cfg.get("hop_seconds", HOP_SECONDS))
            window_seconds = float(cfg.get("window_seconds", 60))
            min_gap = float(cfg.get("min_gap_between_events", 0.8))
            threshold = float(cfg.get("cat_threshold", 0.05))
            trigger_required = float(cfg.get("trigger_meow_seconds", 5))
            cooldown = float(cfg.get("notify_cooldown_seconds", 10))

            self.history_predictions.append(window_scores)
            self.history_timestamps.append(now)
            while len(self.history_timestamps) > 1 and now - self.history_timestamps[0] > GRAPH_WINDOW_SECONDS:
                self.history_timestamps.popleft()
                self.history_predictions.popleft()
            self.latest_scores = window_scores
            self.db_level = db_level
            self.frames_processed += 1
            self.error = None

            top_index = int(np.argmax(window_scores))
            top_label = str(class_names[top_index])
            top_score = float(window_scores[top_index])
            self.latest_top_label = top_label
            self.latest_top_score = top_score

            cat_labels = parse_cat_labels(cfg.get("cat_labels_text", ""))
            is_trigger = top_label in cat_labels and top_score >= threshold

            if is_trigger:
                if self.current_meow_start is None:
                    self.current_meow_start = now - hop_seconds
                    self.current_meow_last = now
                else:
                    self.current_meow_last = now
            elif self.current_meow_start is not None and (now - self.current_meow_last) > min_gap:
                self.trigger_intervals.append((self.current_meow_start, self.current_meow_last))
                self.current_meow_start = None
                self.current_meow_last = None

            cutoff = now - window_seconds
            while self.trigger_intervals and self.trigger_intervals[0][1] < cutoff:
                self.trigger_intervals.popleft()
            while self.meow_events and (now - self.meow_events[0]) > window_seconds:
                self.meow_events.popleft()

            meow_seconds = self._meow_seconds(now)

            if is_trigger and (not self.meow_events or (now - self.meow_events[-1]) >= min_gap):
                self.meow_events.append(now)
                self.meow_event_log.appendleft(
                    {
                        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Trigger Label": top_label,
                        "Confidence": round(top_score, 3),
                        "Accumulated (s)": round(meow_seconds, 1),
                        "Target (s)": cfg.get("trigger_meow_seconds"),
                        "Window (s)": cfg.get("window_seconds"),
                        "Threshold": cfg.get("cat_threshold"),
                        "Cat Name": cfg.get("cat_name"),
                    }
                )

            if meow_seconds >= trigger_required and (now - self.last_ntfy_time) >= cooldown:
                self.last_ntfy_time = now
                cat_name = str(cfg.get("cat_name", "Cat"))
                notify_payload = {
                    "topic": cfg.get("ntfy_topic", NTFY_TOPIC_DEFAULT),
                    "title": f"{cat_name} repeated meowing detected",
                    "message": (
                        f"{cat_name} was detected meowing for about {meow_seconds:.1f} seconds "
                        f"within the last {int(window_seconds)} seconds. "
                        f"Current label: {top_label}, confidence: {top_score:.3f}"
                    ),
                    "priority": cfg.get("priority", "high"),
                    "tags": cfg.get("tags", "cat,warning,sound"),
                }

        return notify_payload

    def get_snapshot(self):
        with self._lock:
            cfg = dict(self.config)
            now = time.time()
            return {
                "config": cfg,
                "paused": self.paused,
                "stopped": self.stop_event.is_set(),
                "error": self.error,
                "last_ntfy_error": self.last_ntfy_error,
                "last_ntfy_success_time": self.last_ntfy_success_time,
                "last_ntfy_success_message": self.last_ntfy_success_message,
                "db_level": self.db_level,
                "latest_scores": self.latest_scores,
                "top_label": self.latest_top_label,
                "top_score": self.latest_top_score,
                "meow_seconds": self._meow_seconds(now),
                "trigger_labels": sorted(parse_cat_labels(cfg.get("cat_labels_text", ""))),
                "history_predictions": list(self.history_predictions),
                "history_timestamps": list(self.history_timestamps),
                "event_log": [dict(entry) for entry in self.meow_event_log],
                "meow_clips": [dict(clip) for clip in self.meow_clips],
                "cpu_percent": self.cpu_percent,
                "memory_percent": self.memory_percent,
                "gpu_stats": self.gpu_stats,
                "frames_processed": self.frames_processed,
            }


class AudioWorker(threading.Thread):
    def __init__(self, state, model, class_names):
        super().__init__(daemon=True, name="yamnet-audio-worker")
        self.state = state
        self.model = model
        self.class_names = class_names
        self._pyaudio = None
        self._stream = None
        self._stream_key = None
        self._ring_buffer = None
        self._clip_buffer = np.zeros(int(round(params.SAMPLE_RATE * MEOW_CLIP_SECONDS)), dtype=np.float32)
        self._clip_len = int(round(params.SAMPLE_RATE * MEOW_CLIP_SECONDS))
        self._noise_reducer = None
        self._last_stats_time = 0.0
        self._last_hop_len = None
        os.makedirs(MEOW_CLIPS_DIR, exist_ok=True)
        self._prune_meow_clips()

    def run(self):
        try:
            self._pyaudio = pyaudio.PyAudio()
        except Exception as e:
            self.state.set_error(f"PyAudio init failed: {e}")
            return

        was_paused = False
        try:
            while not self.state.is_stopped():
                cfg = self.state.get_config()
                if self.state.is_paused():
                    if not was_paused:
                        hop_len = max(1, int(round(params.SAMPLE_RATE * min(float(cfg.get("hop_seconds", HOP_SECONDS)), float(cfg.get("analysis_window_seconds", ANALYSIS_WINDOW_SECONDS))))))
                        window_len = max(hop_len, int(round(params.SAMPLE_RATE * max(1.0, float(cfg.get("analysis_window_seconds", ANALYSIS_WINDOW_SECONDS))))))
                        self._reset_audio_buffers(window_len)
                        self._last_hop_len = None
                        self._noise_reducer = None
                        was_paused = True
                    time.sleep(0.1)
                    continue
                was_paused = False

                try:
                    self._process_once(cfg)
                except Exception as e:
                    self.state.set_error(f"{type(e).__name__}: {e}")
                    self._close_stream()
                    time.sleep(0.5)
        finally:
            self._close_stream()
            if self._pyaudio is not None:
                try:
                    self._pyaudio.terminate()
                except Exception:
                    pass

    def _process_once(self, cfg):
        hop_seconds = float(cfg.get("hop_seconds", HOP_SECONDS))
        window_seconds = max(1.0, float(cfg.get("analysis_window_seconds", ANALYSIS_WINDOW_SECONDS)))
        hop_seconds = min(hop_seconds, window_seconds)
        hop_len = max(1, int(round(params.SAMPLE_RATE * hop_seconds)))
        window_len = max(hop_len, int(round(params.SAMPLE_RATE * window_seconds)))

        device_index = cfg.get("selected_input_device")
        stream_key = (device_index, hop_len)
        if self._stream is None or self._stream_key != stream_key:
            self._close_stream()
            self._stream = self._open_stream(device_index, hop_len)
            self._stream_key = stream_key
            self._reset_audio_buffers(window_len)
            self._last_hop_len = None

        if self._ring_buffer is None or self._ring_buffer.shape[0] != window_len or self._last_hop_len != hop_len:
            self._reset_audio_buffers(window_len)
            self._last_hop_len = hop_len

        new_samples = self._read_hop(hop_len)

        if cfg.get("noise_reduction_enabled"):
            if self._noise_reducer is None:
                self._noise_reducer = nr.NoiseReducerStream(params.SAMPLE_RATE)
            self._noise_reducer.feed(new_samples)
            enhanced = self._noise_reducer.read(hop_len)
            if enhanced.size < hop_len:
                enhanced = np.pad(enhanced, (0, hop_len - enhanced.size))
            elif enhanced.size > hop_len:
                enhanced = enhanced[:hop_len]
            new_samples = enhanced.astype(np.float32, copy=False)
        else:
            self._noise_reducer = None

        if hop_len >= window_len:
            self._ring_buffer = new_samples[-window_len:].copy()
        else:
            self._ring_buffer = np.concatenate((self._ring_buffer[hop_len:], new_samples))

        rms = float(np.sqrt(np.mean(self._ring_buffer * self._ring_buffer)))
        db_level = 20 * np.log10(rms) if rms > 0 else -120.0

        gain_db = float(cfg.get("input_gain", 0.0))
        gain_linear = 10 ** (gain_db / 20)
        model_input = np.clip(self._ring_buffer * gain_linear, -1.0, 1.0).astype(np.float32)
        clip_samples = np.clip(new_samples * gain_linear, -1.0, 1.0).astype(np.float32)
        if clip_samples.size >= self._clip_len:
            self._clip_buffer = clip_samples[-self._clip_len:].copy()
        else:
            self._clip_buffer = np.concatenate((self._clip_buffer[clip_samples.size:], clip_samples))

        scores, _ = self.model(np.expand_dims(model_input, axis=0))
        predictions = np.asarray(scores.numpy())
        if predictions.shape[0] == 0:
            raise RuntimeError("YAMNet produced no patches; increase analysis window")
        window_scores = predictions.max(axis=0).astype(np.float32)

        notify_payload = self.state.record_frame(window_scores, self.class_names, db_level, time.time())
        if notify_payload is not None:
            clip_path = self._save_meow_clip()
            if clip_path is not None:
                self.state.add_meow_clip(clip_path)
            try:
                send_ntfy(**notify_payload)
                self.state.set_ntfy_success(notify_payload.get("title", ""))
            except Exception as e:
                self.state.set_ntfy_error(f"{type(e).__name__}: {e}")

        self._maybe_update_stats()

    def _open_stream(self, device_index, hop_len):
        if device_index is None:
            raise RuntimeError("No input device selected")
        return self._pyaudio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=params.SAMPLE_RATE,
            input=True,
            input_device_index=device_index,
            frames_per_buffer=hop_len,
        )

    def _read_hop(self, hop_len):
        data = self._stream.read(hop_len, exception_on_overflow=False)
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < hop_len:
            samples = np.pad(samples, (0, hop_len - samples.size))
        elif samples.size > hop_len:
            samples = samples[:hop_len]
        return samples

    def _reset_audio_buffers(self, window_len):
        self._ring_buffer = np.zeros(window_len, dtype=np.float32)
        self._clip_buffer = np.zeros(self._clip_len, dtype=np.float32)

    def _save_meow_clip(self):
        try:
            stamp = datetime.now()
            name = stamp.strftime("meow_%Y%m%d_%H%M%S_") + f"{stamp.microsecond // 1000:03d}.wav"
            path = os.path.join(MEOW_CLIPS_DIR, name)
            samples = np.nan_to_num(self._clip_buffer, nan=0.0, posinf=0.0, neginf=0.0)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(params.SAMPLE_RATE)
                wf.writeframes(pcm.tobytes())
            self._prune_meow_clips()
            return path
        except Exception:
            return None

    def _prune_meow_clips(self):
        """Keep only the newest MAX_SAVED_MEOW_CLIPS clip files on disk."""
        try:
            clips = [
                entry
                for entry in os.scandir(MEOW_CLIPS_DIR)
                if entry.is_file() and entry.name.startswith("meow_") and entry.name.endswith(".wav")
            ]
        except OSError:
            return
        clips.sort(key=lambda entry: entry.name, reverse=True)
        for entry in clips[MAX_SAVED_MEOW_CLIPS:]:
            try:
                os.remove(entry.path)
            except OSError:
                pass

    def _close_stream(self):
        if self._stream is not None:
            try:
                self._stream.stop_stream()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
        self._stream = None
        self._stream_key = None

    def _maybe_update_stats(self):
        now = time.time()
        if now - self._last_stats_time < 1.0:
            return
        self._last_stats_time = now
        cpu_percent = psutil.cpu_percent(interval=None)
        memory_percent = psutil.virtual_memory().percent
        gpu_stats = None
        try:
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]
                gpu_stats = {
                    "load": float(gpu.load),
                    "temperature": gpu.temperature,
                    "memory_used": gpu.memoryUsed,
                    "memory_total": gpu.memoryTotal,
                }
        except Exception:
            gpu_stats = None
        self.state.record_stats(cpu_percent, memory_percent, gpu_stats)


@st.cache_data(ttl=5, show_spinner=False)
def list_input_devices():
    audio = pyaudio.PyAudio()
    try:
        devices = []
        for index in range(audio.get_device_count()):
            info = audio.get_device_info_by_index(index)
            if info["maxInputChannels"] > 0:
                devices.append(
                    {
                        "index": index,
                        "name": info["name"],
                        "host_api": audio.get_host_api_info_by_index(info["hostApi"])["name"],
                        "channels": int(info["maxInputChannels"]),
                        "sample_rate": int(info["defaultSampleRate"]),
                    }
                )
        return devices
    finally:
        audio.terminate()


@st.cache_resource(show_spinner=False)
def load_model():
    gpu_devices = tf.config.list_physical_devices("GPU")
    device_name = "CPU"
    if gpu_devices:
        device_name = "GPU"
        try:
            for device in gpu_devices:
                tf.config.experimental.set_memory_growth(device, True)
            tf.config.set_visible_devices(gpu_devices, "GPU")
        except RuntimeError:
            pass
        with tf.device("/GPU:0"):
            model = yamnet_model.yamnet_frames_model(params)
            model.load_weights(MODEL_PATH)
    else:
        model = yamnet_model.yamnet_frames_model(params)
        model.load_weights(MODEL_PATH)
    return model, device_name


@st.cache_resource(show_spinner=False)
def load_class_names():
    return yamnet_model.class_names(CLASS_MAP_PATH)


@st.cache_resource(show_spinner=False)
def get_shared_state():
    """One detector state shared by every browser session/tab."""
    return SharedState()


@st.cache_resource(show_spinner=False)
def get_worker():
    """One audio worker for the whole app, so extra tabs cannot open extra mic streams."""
    state = get_shared_state()
    model, _ = load_model()
    worker = AudioWorker(state, model, load_class_names())
    worker.start()
    return worker


st.set_page_config(
    page_title="Real-time Sound Event Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Real-time Cat Sound Detector")
st.caption("Listens for meows with YAMNet, shows live sound predictions, and sends ntfy alerts when the meow-time threshold is met.")

_cfg = load_config()
for key in CONFIG_KEYS:
    if key not in st.session_state:
        st.session_state[key] = _cfg[key]
if "is_running" not in st.session_state:
    st.session_state.is_running = True
if "selected_input_device" not in st.session_state:
    st.session_state.selected_input_device = None

with st.sidebar:
    st.title("Settings")

    st.subheader("Detector Controls")
    if st.button("Pause/Resume Detection", help="Stop or resume microphone capture and detection."):
        st.session_state.is_running = not st.session_state.is_running

    status_text = "Running" if st.session_state.is_running else "Paused"
    st.write(f"Detector status: {status_text}")

    st.subheader("Audio Input")
    input_devices = list_input_devices()
    if input_devices:
        labels = [
            f"{d['name']} ({d['host_api']}, {d['channels']} ch, {d['sample_rate']} Hz)"
            for d in input_devices
        ]
        label_to_index = {label: device["index"] for label, device in zip(labels, input_devices)}
        device_id_by_index = {
            device["index"]: f"{device['host_api']}|{device['name']}" for device in input_devices
        }

        saved_id = str(st.session_state.get("selected_input_device_id") or "")
        saved_index = st.session_state.selected_input_device
        current_index = next(
            (d["index"] for d in input_devices if device_id_by_index[d["index"]] == saved_id),
            None,
        )
        if current_index is None and saved_index in device_id_by_index:
            current_index = saved_index
        if current_index is None:
            current_index = input_devices[0]["index"]
        current_label = next(
            label for label, index in label_to_index.items() if index == current_index
        )

        # Forget a stale widget value if that device disappeared since the last run.
        if "input_device_select" in st.session_state and st.session_state.input_device_select not in labels:
            del st.session_state["input_device_select"]

        selected_label = st.selectbox(
            "Microphone / Input Device",
            labels,
            index=labels.index(current_label),
            key="input_device_select",
            help="The audio device the detector listens to. Choose the microphone closest to the cat. Your choice is remembered.",
        )
        selected_index = label_to_index[selected_label]
        st.session_state.selected_input_device = selected_index
        if selected_label != current_label:
            selected_id = device_id_by_index[selected_index]
            st.session_state.selected_input_device_id = selected_id
            save_device_preference(selected_id)
    else:
        st.error("No audio input devices found")
        st.session_state.selected_input_device = None

    st.subheader("Audio Processing")
    st.session_state.noise_reduction_enabled = st.toggle(
        "Enable Noise Reduction",
        value=st.session_state.noise_reduction_enabled,
        help="Uses DTLN to suppress steady background noise before detection. Helpful for fans/AC, but uses more CPU.",
    )

    st.session_state.input_gain = st.slider(
        "Input Gain",
        min_value=0.0,
        max_value=32.0,
        value=float(st.session_state.input_gain),
        step=0.5,
        format="%.1f dB",
        help="Boosts quiet microphone audio before YAMNet. Increase if meows are too quiet; watch for clipping on Microphone Level.",
    )

    st.subheader("Analysis Window")
    st.session_state.analysis_window_seconds = st.slider(
        "Audio Clip Length (seconds)",
        min_value=1.0,
        max_value=3.0,
        value=float(st.session_state.analysis_window_seconds),
        step=0.1,
        help="How many seconds of recent audio are analyzed each time. Keep near 1.0s for best YAMNet results.",
    )
    st.session_state.hop_seconds = st.slider(
        "Check Frequency (seconds)",
        min_value=0.1,
        max_value=float(st.session_state.analysis_window_seconds),
        value=min(float(st.session_state.hop_seconds), float(st.session_state.analysis_window_seconds)),
        step=0.1,
        help="How often a new check runs. Smaller values update more smoothly but use more CPU.",
    )
    overlap_pct = max(0.0, (1 - st.session_state.hop_seconds / st.session_state.analysis_window_seconds) * 100)
    st.caption(
        f"Runs every {st.session_state.hop_seconds:.1f}s on the last {st.session_state.analysis_window_seconds:.1f}s "
        f"of audio ({overlap_pct:.0f}% overlap)."
    )

    st.subheader("Predictions Chart")
    st.session_state.excluded_labels_text = st.text_area(
        "Hidden Prediction Labels",
        value=st.session_state.excluded_labels_text,
        height=140,
        help="One YAMNet label per line. These labels are hidden from the graph and Latest Sound Predictions bars.",
    )
    st.caption(f"The graph shows the last {GRAPH_WINDOW_SECONDS:.0f} seconds and only confidence ≥ 0.40.")

    st.subheader("Alert Settings")
    st.session_state.cat_name = st.text_input(
        "Cat Name",
        value=st.session_state.cat_name,
        help="Name used in ntfy notification titles and messages.",
    )
    st.session_state.ntfy_topic = st.text_input(
        "ntfy Topic",
        value=st.session_state.ntfy_topic,
        help="Notification channel/topic name. Subscribe to this topic in the ntfy app to receive alerts.",
    )
    st.session_state.cat_labels_text = st.text_area(
        "Trigger Labels (comma-separated)",
        value=st.session_state.cat_labels_text,
        help="Exact YAMNet class names that count as cat meowing, separated by commas.",
    )
    st.session_state.cat_threshold = st.slider(
        "Cat Sound Confidence Threshold",
        min_value=0.01,
        max_value=1.00,
        value=float(st.session_state.cat_threshold),
        step=0.01,
        help="Minimum confidence for a trigger label to count. Lower = more sensitive but more false positives.",
    )
    st.session_state.window_seconds = st.slider(
        "Meow Counting Window (seconds)",
        min_value=10,
        max_value=900,
        value=int(st.session_state.window_seconds),
        step=10,
        help="How far back meow time is counted. The required meow seconds must fit inside this window.",
    )
    st.session_state.trigger_meow_seconds = st.slider(
        "Required Meow Time (seconds)",
        min_value=1,
        max_value=300,
        value=int(st.session_state.trigger_meow_seconds),
        step=1,
        help="Total seconds of trigger-label detections needed before sending an ntfy alert.",
    )
    st.session_state.notify_cooldown_seconds = st.slider(
        "Alert Cooldown (seconds)",
        min_value=5,
        max_value=3600,
        value=int(st.session_state.notify_cooldown_seconds),
        step=5,
        help="Minimum time between ntfy alerts to avoid spam while the cat keeps meowing.",
    )
    st.session_state.min_gap_between_events = st.slider(
        "Max Gap Between Meows (seconds)",
        min_value=0.1,
        max_value=5.0,
        value=float(st.session_state.min_gap_between_events),
        step=0.1,
        help="Short dropouts shorter than this still count as continuous meowing; it also spaces out log entries.",
    )
    priority_options = ["min", "low", "default", "high", "max"]
    current_priority = st.session_state.priority if st.session_state.priority in priority_options else "high"
    st.session_state.priority = st.selectbox(
        "Notification Priority",
        options=priority_options,
        index=priority_options.index(current_priority),
        help="ntfy priority level. Higher values can override Do Not Disturb on some devices.",
    )
    st.session_state.tags = st.text_input(
        "Notification Tags",
        value=st.session_state.tags,
        help="Comma-separated ntfy emoji/tag shortcodes shown with the notification.",
    )

    if st.button("Send Test Notification", help="Sends a test ntfy message using the current topic, cat name, priority, and tags."):
        cat_name = st.session_state.cat_name or "Cat"
        try:
            send_ntfy(
                topic=st.session_state.ntfy_topic,
                title=f"{cat_name} test notification",
                message=f"This is a test notification from {cat_name}. If you can see this, ntfy alerts are working.",
                priority=st.session_state.priority,
                tags=st.session_state.tags or "cat,warning,sound",
            )
            get_shared_state().set_ntfy_success(f"{cat_name} test notification")
            st.success("Test notification sent")
        except Exception as e:
            get_shared_state().set_ntfy_error(f"{type(e).__name__}: {e}")
            st.error(f"Test notification failed: {e}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Save Settings", help="Save these settings to cat_detector_config.json for the next launch."):
            save_config()
            st.success("Saved")
    with col2:
        if st.button("Reset Meow Counters", help="Clear accumulated meow time, the event log, and the alert cooldown without changing settings."):
            get_shared_state().reset_detection()
            st.success("Reset")


yamnet, yamnet_device = load_model()
yamnet_classes = load_class_names()
st.sidebar.success(f"Model ready: YAMNet on {yamnet_device}")


def sync_worker():
    state = get_shared_state()
    cfg = {key: st.session_state.get(key, DEFAULT_CONFIG[key]) for key in CONFIG_KEYS}
    cfg["selected_input_device"] = st.session_state.get("selected_input_device")
    state.update_config(cfg)
    state.set_paused(not st.session_state.is_running or st.session_state.selected_input_device is None)

    worker = get_worker()
    if not worker.is_alive():
        # The worker exits if PyAudio/model startup failed; retry on the next rerun.
        get_worker.clear()
        worker = get_worker()
    return state, worker


sync_worker()


LINE_PALETTE = [
    "#e74c3c", "#3498db", "#2ecc71", "#f1c40f", "#9b59b6",
    "#1abc9c", "#e67e22", "#34495e", "#ff6b81", "#00cec9",
]
CHART_MAX_SERIES = 6
CHART_MIN_SCORE = 0.4


def confidence_to_color(confidence: float) -> str:
    confidence = max(0.0, min(1.0, confidence))
    if confidence <= 0.1:
        return "rgb(149, 165, 166)"
    if confidence >= 0.9:
        return "rgb(39, 174, 96)"
    t = (confidence - 0.1) / 0.8
    grey = (149, 165, 166)
    green = (39, 174, 96)
    r = int(grey[0] + (green[0] - grey[0]) * t)
    g = int(grey[1] + (green[1] - grey[1]) * t)
    b = int(grey[2] + (green[2] - grey[2]) * t)
    return f"rgb({r}, {g}, {b})"


def downsample_for_display(timestamps, values, max_points=150):
    n = len(timestamps)
    if n <= max_points:
        return timestamps, values
    step = n / max_points
    indices = [int(i * step) for i in range(max_points)]
    if indices[-1] != n - 1:
        indices[-1] = n - 1
    return [timestamps[i] for i in indices], [values[i] for i in indices]


def moving_average(values, window):
    if window <= 1 or not values:
        return list(values)
    half = window // 2
    out = []
    for i in range(len(values)):
        start = max(0, i - half)
        end = min(len(values), i + half + 1)
        out.append(sum(values[start:end]) / (end - start))
    return out


def get_chart_series(snapshot):
    history_predictions = snapshot["history_predictions"]
    if not history_predictions:
        return []

    excluded = parse_excluded_labels(
        snapshot["config"].get("excluded_labels_text", DEFAULT_CONFIG["excluded_labels_text"])
    )
    all_preds = np.vstack(history_predictions)
    max_scores = all_preds.max(axis=0)
    series = []
    for idx in np.argsort(-max_scores):
        score = float(max_scores[idx])
        if score < CHART_MIN_SCORE:
            break
        class_name = str(yamnet_classes[idx])
        if class_name in excluded:
            continue
        series.append((class_name, int(idx)))
        if len(series) >= CHART_MAX_SERIES:
            break
    return series


def build_prediction_figure(snapshot):
    fig = go.Figure()
    history_predictions = snapshot["history_predictions"]
    history_timestamps = snapshot["history_timestamps"]

    if history_predictions and history_timestamps:
        hop_seconds = float(snapshot["config"].get("hop_seconds", HOP_SECONDS))
        timestamps = [i * hop_seconds for i in range(len(history_timestamps))]
        series = get_chart_series(snapshot)
        for color_idx, (class_name, idx) in enumerate(series):
            yshift = (color_idx - (len(series) - 1) / 2) * 12
            raw_values = [float(pred[idx]) for pred in history_predictions]
            smoothed_values = moving_average(raw_values, DISPLAY_SMOOTHING_WINDOW)
            values = [v if v >= CHART_MIN_SCORE else None for v in smoothed_values]
            color = LINE_PALETTE[color_idx % len(LINE_PALETTE)]
            display_timestamps, display_values = downsample_for_display(timestamps, values, max_points=150)
            fig.add_trace(
                go.Scatter(
                    x=display_timestamps,
                    y=display_values,
                    name=class_name,
                    mode="lines",
                    line=dict(color=color, width=2, shape="linear"),
                    connectgaps=False,
                    hovertemplate=f"{class_name}: %{{y:.2f}}<extra></extra>",
                )
            )
            last_visible = next(
                ((x, y) for x, y in reversed(list(zip(display_timestamps, display_values))) if y is not None),
                None,
            )
            if last_visible is not None:
                fig.add_annotation(
                    x=last_visible[0],
                    y=last_visible[1],
                    text=class_name,
                    showarrow=False,
                    xanchor="right",
                    yanchor="middle",
                    yshift=yshift,
                    font=dict(color=color, size=11),
                    bgcolor="rgba(0,0,0,0.65)",
                    bordercolor=color,
                    borderwidth=1,
                )

        if not series:
            fig.add_annotation(
                text="No strong predictions yet",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#95a5a6"),
            )

    cfg = snapshot["config"]
    fig.update_layout(
        title=f"Top Predictions Over Time (hop {cfg.get('hop_seconds', HOP_SECONDS):.1f}s)",
        height=500,
        showlegend=False,
        xaxis_title="Time (s)",
        yaxis_title="Confidence",
        yaxis_range=[0.4, 1],
        transition_duration=0,
    )
    fig.update_xaxes(nticks=12, tickformat=".1f")
    return fig


def build_current_predictions_html(snapshot):
    cfg = snapshot["config"]
    excluded = parse_excluded_labels(cfg.get("excluded_labels_text", DEFAULT_CONFIG["excluded_labels_text"]))
    latest_scores = snapshot.get("latest_scores")
    pred_html = "<div style='font-family: inherit;'>"
    pred_html += "<h3>Latest Sound Predictions</h3>"
    pred_html += "<p style='color:#95a5a6;margin-top:-6px'>Confidence is 0–1; higher means the model is more certain.</p>"
    pred_html += (
        f"<p><b>Meow time counted:</b> {snapshot['meow_seconds']:.1f} / {cfg.get('trigger_meow_seconds', 5)} "
        f"seconds inside the last {cfg.get('window_seconds', 60)} seconds</p>"
    )
    pred_html += (
        f"<p><b>Audio settings:</b> {cfg.get('analysis_window_seconds', ANALYSIS_WINDOW_SECONDS):.1f}s clip, "
        f"checked every {cfg.get('hop_seconds', HOP_SECONDS):.1f}s</p>"
    )
    trigger_labels = snapshot.get("trigger_labels", [])
    pred_html += f"<p><b>Top label right now:</b> {html.escape(snapshot['top_label'])} ({snapshot['top_score']:.3f})</p>"
    pred_html += f"<p><b>Labels that count as meowing:</b> {html.escape(', '.join(trigger_labels)) if trigger_labels else 'None'}</p>"

    if latest_scores is None:
        pred_html += "<p>Waiting for first inference...</p>"
        pred_html += "</div>"
        return pred_html

    history = snapshot.get("history_predictions") or []
    if history:
        latest_prediction = np.mean(
            np.asarray(history[-DISPLAY_SMOOTHING_WINDOW:], dtype=np.float32), axis=0
        )
    else:
        latest_prediction = np.asarray(latest_scores, dtype=np.float32)
    ranked = [i for i in np.argsort(-latest_prediction) if str(yamnet_classes[i]) not in excluded]
    top5i = ranked[:5]
    for i in top5i:
        confidence = float(latest_prediction[i])
        label = html.escape(str(yamnet_classes[i]))
        is_silence = yamnet_classes[i] == "Silence"
        bar_color = "#000000" if is_silence else confidence_to_color(confidence)
        bar_width_pct = max(2, min(100, confidence * 100))
        row_opacity = 0.1 if is_silence else 1.0
        pred_html += (
            f"<div style='display: flex; align-items: center; margin: 6px 0; opacity: {row_opacity};'>"
            f"<div style='width: 260px; font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;'>{label}</div>"
            "<div style='flex: 1; background: #2c3e50; border-radius: 4px; height: 16px; margin: 0 10px; overflow: hidden;'>"
            f"<div style='width: {bar_width_pct}%; height: 100%; background: {bar_color}; transition: width 0.2s;'></div>"
            "</div>"
            f"<div style='width: 50px; text-align: right; font-size: 14px; font-weight: bold;'>{confidence:.3f}</div>"
            "</div>"
        )

    pred_html += "</div>"
    return pred_html


@st.fragment(run_every=timedelta(seconds=UI_REFRESH_SECONDS))
def live_dashboard():
    snapshot = get_shared_state().get_snapshot()

    st.subheader("Live Status")
    cols = st.columns(4)
    cols[0].metric("Detector", "Paused" if snapshot["paused"] else "Running", help="Whether the microphone worker is currently running.")
    cols[1].metric("Inferences", snapshot["frames_processed"], help="Number of audio checks run since the app started.")
    cols[2].metric("CPU", f"{snapshot['cpu_percent']:.1f}%", help="Current CPU usage of this machine.")
    cols[3].metric("Memory", f"{snapshot['memory_percent']:.1f}%", help="Current system memory usage.")

    gpu_stats = snapshot.get("gpu_stats")
    if gpu_stats:
        st.caption(
            f"GPU {gpu_stats['load'] * 100:.1f}% — Temp: {gpu_stats['temperature']}°C — "
            f"Memory: {gpu_stats['memory_used']}/{gpu_stats['memory_total']} MB"
        )
    else:
        st.caption("GPU stats unavailable")

    db_level = snapshot["db_level"]
    db_width = min(100, max(0, (db_level + 60) * 100 / 60))
    st.markdown(
        "<div style='padding: 15px; background: rgba(52, 152, 219, 0.1); border-radius: 10px; margin-top: 10px;'>"
        "<h4 style='margin: 0 0 4px 0; color: #ecf0f1;'>Microphone Level</h4>"
        "<div style='color:#95a5a6;font-size:12px;margin-bottom:8px'>RMS loudness in dBFS before input gain; 0 dBFS means clipping/full scale.</div>"
        f"<div style='font-size: 2em; font-weight: bold; color: #3498db;'>{db_level:.1f} dBFS</div>"
        "<div style='background: #2c3e50; border-radius: 5px; overflow: hidden; height: 12px; margin-top: 10px;'>"
        f"<div style='width: {db_width}%; height: 100%; background: linear-gradient(90deg, #2ecc71, #f1c40f, #e74c3c); transition: width 0.1s;'></div>"
        "</div></div>",
        unsafe_allow_html=True,
    )

    if snapshot["error"]:
        st.error(snapshot["error"])
    if snapshot["last_ntfy_error"]:
        st.warning(f"Last ntfy error: {snapshot['last_ntfy_error']}")
    if snapshot.get("last_ntfy_success_time"):
        ok_time = time.strftime("%H:%M:%S", time.localtime(snapshot["last_ntfy_success_time"]))
        ok_msg = snapshot.get("last_ntfy_success_message") or "alert"
        st.caption(f"Last ntfy alert sent: {ok_msg} at {ok_time}")

    st.caption("Top sound predictions over the last 30 seconds; only confidence ≥ 0.40 is drawn.")
    st.plotly_chart(
        build_prediction_figure(snapshot),
        width="stretch",
        key="pred_over_time_chart",
        config={"displayModeBar": False, "displaylogo": False},
    )
    st.markdown(build_current_predictions_html(snapshot), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📋 Meow Detection Log")
    st.caption("Each row is a counted meow detection used toward the alert threshold inside the rolling window.")
    if snapshot["event_log"]:
        st.dataframe(snapshot["event_log"], width="stretch", hide_index=True)
    else:
        st.info("No meow detections counted yet.")

    st.markdown("---")
    st.markdown("## 🎙️ Meow Clips")
    st.caption("Audio saved when an alert triggers (last ~3s), listed newest first for this session.")
    clips = snapshot.get("meow_clips", [])
    if clips:
        for clip in clips:
            if os.path.exists(clip["path"]):
                st.audio(clip["path"])
            else:
                st.warning(f"Clip file missing: {clip['name']}")
            st.caption(f"{clip['name']} — {clip['timestamp']}")
    else:
        st.info("No meow clips recorded yet this session.")


live_dashboard()
