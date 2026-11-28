# Maggi Cat Sound Detector

Real-time cat meow detection with YAMNet, a Streamlit dashboard, DTLN noise reduction, and ntfy alerts.

![Screenshot of the application](./Screenshot.png)

## What it does

- Listens to a selected microphone at 16 kHz mono.
- Runs YAMNet every `hop_seconds` on the last `analysis_window_seconds` of audio.
- Counts how much meow-label time accumulates inside a rolling window.
- Sends an ntfy alert after the required meow seconds are reached, then respects a cooldown.
- Saves the last ~3 seconds of audio to `meow_clips/` when an alert triggers.
- Shows live microphone level, a 30-second predictions graph, latest predictions, meow log, and session clips with playback.

## Architecture

```mermaid
flowchart LR
    Mic[Microphone] --> PA[PyAudio 16 kHz mono]
    PA --> NR{Noise reduction?}
    NR -- yes --> DTLN[DTLN NoiseReducerStream]
    NR -- no --> BUF[Hop buffer]
    DTLN --> BUF
    BUF --> GAIN[Input gain + clip]
    GAIN --> YAM[TensorFlow YAMNet]
    YAM --> DET[Detection state machine]
    DET --> NTFY[ntfy.sh alert]
    DET --> CLIP[meow_clips/*.wav]
    YAM --> UI[Streamlit dashboard]
```

## Install

Python 3.10+ is recommended.

```bash
git clone https://github.com/nearbyechidna/yamnet_realtime_visualizer.git
cd yamnet_realtime_visualizer
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

`requirements.txt` includes `tf-keras`, which YAMNet needs because it uses the legacy `tf.keras` API. The app sets `TF_USE_LEGACY_KERAS=1` itself before importing TensorFlow, and the `.bat` launchers set it too.

Download the YAMNet model and place it at `yamnet/yamnet.h5`:

```bash
wget https://storage.googleapis.com/audioset/yamnet.h5
mv yamnet.h5 yamnet/
```

`yamnet/yamnet.h5` is gitignored because it is a large model file.

## Run

Windows:

```bat
Maggi Detector.bat
```

or:

```bat
run.bat
```

Manual:

```bash
python -m streamlit run realtime_YAMNET_ntfy_eventlog_v2.py --server.headless true
```

Then open `http://localhost:8501`.

## Configuration

Settings are edited in the sidebar and saved with **Save Settings** to `cat_detector_config.json`. The microphone choice is remembered automatically.

| Key | Meaning |
| --- | --- |
| `ntfy_topic` | ntfy.sh topic/channel for alerts. Subscribe to this in the ntfy app. |
| `cat_name` | Name used in notification titles/messages. |
| `cat_labels_text` | Comma-separated YAMNet labels counted as meowing. |
| `excluded_labels_text` | Newline-separated YAMNet labels hidden from the graph and Latest Sound Predictions bars. |
| `cat_threshold` | Minimum confidence for a trigger label to count. Lower = more sensitive, more false positives. |
| `window_seconds` | Rolling window used to count meow time. |
| `trigger_meow_seconds` | Required meow seconds inside the window before alerting. |
| `notify_cooldown_seconds` | Minimum seconds between ntfy alerts. |
| `min_gap_between_events` | Short dropouts shorter than this still count as continuous meowing; also spaces log entries. |
| `priority` / `tags` | ntfy priority and emoji/tag shortcodes. |
| `input_gain` | dB boost applied before YAMNet. Increase if meows are too quiet; watch for clipping on Microphone Level. |
| `noise_reduction_enabled` | Enables DTLN noise reduction before inference. Uses more CPU. |
| `hop_seconds` | How often a new inference runs. Smaller = smoother/more CPU. |
| `analysis_window_seconds` | Seconds of audio analyzed per inference. Keep near 1.0s. |
| `graph_history_length` | Internal max stored points; the chart still displays only the last 30 seconds. |
| `selected_input_device_id` | Last microphone (host API + name), restored automatically when available. |

## How detection works

1. PyAudio captures mono 16 kHz audio and appends each hop to a ring buffer.
2. Optional DTLN noise reduction runs once per new hop, preserving LSTM state.
3. The analysis window is gained, clipped to `[-1, 1]`, and fed to YAMNet.
4. For each frame, the maximum patch score per class is kept.
5. If the top label is in `cat_labels_text` and its score is at least `cat_threshold`, the current meow interval extends.
6. Dropouts shorter than `min_gap_between_events` are bridged; intervals older than `window_seconds` expire.
7. `meow_seconds` is the total trigger coverage inside the rolling window.
8. When `meow_seconds >= trigger_meow_seconds` and `notify_cooldown_seconds` has elapsed since the last alert, the app sends ntfy and saves a WAV clip. While meow time stays above the threshold, alerts repeat once per cooldown.

## Notes

- TensorFlow GPU is not available on native Windows for TF >= 2.11, so this app runs on CPU.
- `meow_clips/` is gitignored; clips are local review files only. The newest 50 clips are kept and older ones are pruned automatically.
- The predictions graph shows only the last 30 seconds, confidence >= 0.40, after light display smoothing.

## Troubleshooting

- **No audio devices:** check Windows microphone permissions and select a device in the sidebar.
- **Model missing:** ensure `yamnet/yamnet.h5` exists.
- **`KerasTensor cannot be used as input to a TensorFlow function`:** install `tf-keras` (`pip install -r requirements.txt`) and make sure `TF_USE_LEGACY_KERAS=1` is set before TensorFlow starts. The app and the `.bat` launchers set it automatically.
- **No ntfy alerts:** subscribe to the configured topic in the ntfy app and use **Send Test Notification**.
- **Too many/few detections:** adjust `cat_threshold`, `trigger_meow_seconds`, `window_seconds`, and `cat_labels_text`.
- **High CPU:** increase `hop_seconds`, disable noise reduction, or keep `analysis_window_seconds` near 1.0s.

## License

MIT — see `LICENSE`.

## Acknowledgments

- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) by Google Research
- [AudioSet](https://research.google.com/audioset/)
- [DTLN](https://github.com/breizhn/DTLN) for noise reduction
- [Streamlit](https://streamlit.io/) for the interface
