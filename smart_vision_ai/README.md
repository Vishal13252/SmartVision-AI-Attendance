# SmartVision – AI Attendance System

This is a professional AI-powered attendance system using Python and OpenCV.

## Features

- **Face Enrollment**: Capture 30 samples of a student's face and train the model.
- **AI Recognition**: Uses LBPH (Local Binary Patterns Histograms) for robust face recognition.
- **Auto-Logging**: Automatically marks attendance in a SQLite database with date and time.
- **Reporting**: Generates attendance reports in the terminal and saves them as CSV.

## Project Structure

```
smart_vision_ai/
├── data/
│   ├── known_faces/     # Captured face samples
│   ├── model/           # Trained trainer.yml model
│   └── attendance.db    # SQLite database
├── src/
│   ├── db_manager.py    # Database operations
│   ├── enroll.py        # Face capture & training
│   ├── main.py          # Real-time attendance
│   └── report.py        # Report generation
├── requirements.txt     # Python dependencies
└── README.md
```

## Setup Instructions

1. **Install Dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

2. **Enroll Students**:
   Run `enroll.py`. When prompted, enter a **numeric** Student ID (e.g., 101) and Name.
   Look at the camera while it captures 30 samples. It will automatically train the model after capture.

   ```bash
   python src/enroll.py
   ```

3. **Run Attendance**:
   Run `main.py` and stand in front of the camera. The system will recognize you and log your attendance.

   ```bash
   python src/main.py
   ```

4. **View Report**:

   ```bash
   python src/report.py
   ```

## Note

Ensure your room is well-lit for better recognition accuracy. The system uses your default webcam (Index 0).
