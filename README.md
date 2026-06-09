# bonVdetect

Small Python project for object tracking and visualization.

Overview
-
This repository implements a simple tracking pipeline using Kalman filtering and sensor fusion. It processes recorded tracks in `track_log.csv`, runs the tracker (`tracker.py`), and provides visualization utilities (`visualization.py`). The `main.py` script ties the pipeline together.

Files
-
- `main.py`: Entry point to run the tracking pipeline.
- `tracker.py`: Tracking logic and track management.
- `kalman.py`: Kalman filter implementation used by the tracker.
- `fusion.py`: Sensor fusion helpers (combine measurements, gating, etc.).
- `visualization.py`: Plotting and visualization helpers for tracks and detections.
- `track_log.csv`: Sample recorded tracks / detections used for offline processing.
- `requirements.txt`: Python dependencies.

Quickstart
-
1. Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On macOS / Linux
source .venv/bin/activate
```

2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Run the pipeline:

```bash
python main.py
```

track_log.csv format
-
The `track_log.csv` file contains logged detections/tracks used by the pipeline. Columns typically include timestamp, object id (optional), x, y, and any additional measurement fields. Inspect the file to confirm exact column names before processing.

Tips
-
- To customize input, replace `track_log.csv` or modify `main.py` to load a different source.
- Use `visualization.py` to generate plots for debugging and evaluation.
- Fusion integrated so that we can have a more accuracy during output and we dont have to face unidependency on one method.
  
License & Contact
-
This project is provided as-is. For questions or improvements, open an issue or contact the maintainer.

running command- python main.py --video demo2.mp4 --out tracked.mp4       
