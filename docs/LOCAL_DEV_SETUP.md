# Local Development Environment Setup

## Prerequisites
- Python 3.10+
- uv package manager
- GStreamer installed on your system (for wireless version)

## Setup Steps

### 1. Sync reachy_mini from source (matching robot version)

```bash
cd /path/to/reachy_mini

# Checkout the version matching your robot (check robot with: reachy-mini-daemon --version)
git checkout v1.2.6rc1

# Sync to existing venv with wireless dependencies
uv sync --active --python /path/to/reachy_mini_env/bin/python --extra reachy_mini_wireless
```

The `--extra reachy_mini_wireless` flag installs:
- `PyGObject>=3.42.2,<=3.46.0`
- `gst-signalling>=1.1.2`

### 2. Install the conversation app

```bash
source /path/to/reachy_mini_env/bin/activate
pip install -e /path/to/reachy_mini_conversation_app
```

## Verification

```bash
source /path/to/reachy_mini_env/bin/activate

# Check reachy_mini version matches robot
pip show reachy-mini | grep Version

# Test the app
reachy-mini-conversation-app --wireless-version --debug
```

Expected output should show:
- `backend=MediaBackend.WEBRTC` (not NO_MEDIA)
- `Audio recording started at 16000 Hz`
- Connection to GStreamer signalling server

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: gst_signalling` | Missing wireless deps | Re-run `uv sync` with `--extra reachy_mini_wireless` |
| `backend=MediaBackend.NO_MEDIA` | Version mismatch | Sync reachy_mini version to match robot |
| Conversation app missing after `uv sync` | uv only manages its deps | Re-run `pip install -e` for conversation app |

## Notes

- The reachy_mini version must match between your local environment and the robot
- `uv sync --active` uses the currently active venv rather than creating a new one
- After any `uv sync`, you may need to reinstall the conversation app with pip
