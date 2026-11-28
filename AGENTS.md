# AGENTS.md

Repo-specific notes for agents. Keep this file short; add only facts that are hard to infer.

## What this is

Single-file Streamlit app (`realtime_YAMNET_ntfy_eventlog_v2.py`) that listens to a mic, runs YAMNet, and sends ntfy alerts. No package, no build step, no lint/typecheck/test config, no CI.

## Run

```powershell
.\venv\Scripts\activate
python -m streamlit run realtime_YAMNET_ntfy_eventlog_v2.py --server.headless true
# or: .\run.bat  /  "Maggi Detector.bat"
```

- Always use the repo venv (`.\venv\Scripts\python.exe`); Python 3.12.
- `TF_USE_LEGACY_KERAS=1` must be set **before** TensorFlow is imported. The script sets it via `os.environ.setdefault` at the top, and the `.bat` files set it too. Do not move `import tensorflow` above that line.
- `yamnet/yamnet.h5` is gitignored and absent on a fresh clone. Download it to `yamnet/yamnet.h5` or the app raises at model load.
- `models/model_quant_*.tflite` (DTLN) are tracked and required only when noise reduction is enabled.

## Architecture wiring

- `SharedState` and `AudioWorker` are `@st.cache_resource` singletons — one mic stream for the whole process, shared across browser tabs. Do not move them back into `st.session_state`.
- `AudioWorker` is a daemon thread; the Streamlit script only reads `SharedState.get_snapshot()`. Detection state (rolling meow seconds, cooldown, event log) lives in `SharedState`, not in the UI.
- `cat_detector_config.json` is tracked **and** is live runtime state: the sidebar writes it on **Save Settings**, and the mic choice writes `selected_input_device_id` immediately. Expect it to show as modified after running the app. `DEFAULT_CONFIG` in the script is the fallback when keys are missing.
- `meow_clips/` is gitignored; only the newest 50 `meow_*.wav` files are kept.

## Testing / verification

- There is no test suite. `yamnet/yamnet_test.py` is upstream Google code with non-package imports (`import params`) and fails from both the repo root and `yamnet/` — do not treat it as a working test.
- `.vscode/settings.json` enables unittest discovery (`*_test.py`), which will surface that broken file.
- Fastest real check is a headless render via Streamlit's test harness:

```powershell
python -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file(r'realtime_YAMNET_ntfy_eventlog_v2.py', default_timeout=180); at.run(); print(len(at.exception), [e.value for e in at.exception])"
```

- TensorFlow prints warnings to stderr; PowerShell reports that as a `NativeCommandError` even on success. Check the printed output, not the exit code.

## Conventions

- Match the existing single-file style; do not split the app into modules or reformat untouched code.
- Detection thresholds and labels are user-facing settings — change defaults in `DEFAULT_CONFIG`, not by editing the saved JSON.