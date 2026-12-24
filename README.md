# Campus Check-In

[![Checks](https://github.com/kondashivesh19/campus-check-in/actions/workflows/checks.yml/badge.svg)](https://github.com/kondashivesh19/campus-check-in/actions/workflows/checks.yml)

**Start here:** [run the fictional-data demo](#run-the-demo) to review daily attendance, filter records, and export CSV. The optional local camera workflow has separate setup instructions.

## Overview

Campus Check-In is a local attendance console. It summarizes check-in activity by day and location, lets an operator search and export attendance records, and exposes optional enrollment, model training, and recognition jobs using the computer's webcam.

## Architecture

```mermaid
flowchart LR
    A[React attendance dashboard] -->|Demo data| B[Fictional check-ins]
    A -->|Local service| C[Flask API]
    C --> D[Local CSV log]
    C --> E[One camera or training job at a time]
    E --> F[OpenCV and TensorFlow worker]
    F --> D
    F --> G[Local model and enrollment files]
```

The demo uses fictional data and requires only Node. The local service reads recorded check-ins from CSV and can run camera jobs when explicitly enabled. The camera worker uses a separate process for the local camera window. Training retains a separate mapping from class index to student ID, so retraining does not overwrite enrolled names.

## Results and use

The demo shows seven days of fictional check-ins. The charts, unique student counts, location filters, and CSV exports all derive from the same records. Automated checks verify CSV reading and ordering, opt-in camera controls, job serialization, TypeScript, lint, and production build. The camera path requires a supported webcam and separately installed dependencies. Recognition scores are model outputs, and validation on a new classroom or camera setup is a separate task.

## Run the demo

```bash
npm ci
npm run dev
```

Open the URL printed by Vite, then choose **Demo records**. Search by student name or ID under **Attendance records** and export the filtered rows to CSV.

## Run the local service

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/server.py
```

In the dashboard choose **Local service**. To enable camera operations, install `requirements-camera.txt` into the same environment and restart with `CAMPUS_CAMERA=1 python src/server.py`. The worker stores records and enrollment files in the ignored `.campus-data/` directory. Set `CAMPUS_DATA_DIR` to use another local directory. Camera windows open on the computer running the API. Press **C** to capture during enrollment and **Q** to close either camera window. Capture adequate samples for at least two consenting participants before training.

The current source tree omits prior captured samples, identity mappings, and check-in logs. Use a private data directory for local evaluation. This prototype is designed for a single trusted workstation.

```bash
npm run lint
npm run typecheck
npm run build
python -m unittest discover -s tests -v
```
