import cv2
import os
import sys
import threading
from deepface import DeepFace
from db_manager import DatabaseManager

# --- Path Setup ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)

# DeepFace settings
MODEL_NAME   = "Facenet"          # Options: VGG-Face, Facenet, Facenet512, ArcFace, SFace
DETECTOR     = "opencv"           # Options: opencv, ssd, mtcnn, retinaface
DISTANCE     = "cosine"           # Options: cosine, euclidean, euclidean_l2
DB_PATH      = os.path.join(BASE_DIR, 'data', 'known_faces')
THRESHOLD    = 0.40               # Lower = stricter match (cosine)
FRAME_SKIP   = 8                  # Run DeepFace every N frames for performance

def resolve_identity(result_df_list, db):
    """Extract student_id from DeepFace result and query DB for name."""
    try:
        if not result_df_list or result_df_list[0].empty:
            return None, None
        best    = result_df_list[0].iloc[0]
        img_path = best.get("identity", "")
        # Folder is the student ID directly, or sid_name
        folder   = os.path.basename(os.path.dirname(img_path))
        sid      = folder.split("_")[0]
        name     = db.get_student_name(str(sid))
        return sid, name
    except Exception:
        return None, None

def run_attendance():
    db           = DatabaseManager()
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    if not os.path.exists(DB_PATH) or not any(os.scandir(DB_PATH)):
        print("[ERROR] No enrolled students found. Please run enroll.py first.")
        return

    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"\n[INFO] SmartVision (DeepFace/{MODEL_NAME}) started. Press ESC to exit...")

    frame_count = 0
    # Shared recognition state (updated by background thread)
    rec_state   = {
        "label":  "Scanning...",
        "color":  (200, 200, 200),
        "box":    None,
        "busy":   False
    }

    def _recognize_async(face_img, box):
        """Runs in background thread — calls DeepFace.find()."""
        rec_state["busy"] = True
        try:
            results = DeepFace.find(
                img_path        = face_img,
                db_path         = DB_PATH,
                model_name      = MODEL_NAME,
                detector_backend= "skip",     # face already cropped
                distance_metric = DISTANCE,
                enforce_detection = False,
                silent          = True
            )
            sid, name = resolve_identity(results, db)
            if sid and name:
                marked, time_str = db.mark_attendance(sid)
                if marked:
                    print(f"[✔] Attendance marked: {name} ({sid}) at {time_str}")
                    rec_state["label"] = f"{name} ✓ {time_str}"
                else:
                    rec_state["label"] = f"{name} (Already Marked)"
                rec_state["color"] = (0, 220, 80)
            else:
                rec_state["label"] = "Unknown Face"
                rec_state["color"] = (0, 60, 230)
        except Exception as e:
            rec_state["label"] = "Error"
            rec_state["color"] = (0, 0, 200)
        finally:
            rec_state["busy"]  = False

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame_count += 1
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            color = rec_state["color"]
            label = rec_state["label"]

            # Run DeepFace recognition every FRAME_SKIP frames, non-blocking
            if frame_count % FRAME_SKIP == 0 and not rec_state["busy"]:
                face_crop = frame[y:y+h, x:x+w].copy()
                t = threading.Thread(target=_recognize_async, args=(face_crop, (x,y,w,h)), daemon=True)
                t.start()

            # Draw bounding box + label
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y - 32), (x+w, y), color, -1)
            cv2.putText(frame, label, (x + 4, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # HUD
        cv2.putText(frame,
                    f"SmartVision | DeepFace/{MODEL_NAME} | ESC to quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("SmartVision – AI Attendance (DeepFace)", frame)

        if cv2.waitKey(10) & 0xFF == 27:
            break

    print("\n[INFO] Closing attendance system.")
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_attendance()
