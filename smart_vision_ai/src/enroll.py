import cv2
import os
import sys
from db_manager import DatabaseManager

# --- Path Setup ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE_DIR)

def enroll_student():
    """
    Enroll a student using DeepFace.
    No model training needed — DeepFace uses pre-trained deep learning models.
    We simply capture and save face images; DeepFace handles recognition automatically.
    """
    db = DatabaseManager()

    name       = input("Enter Student Name: ").strip()
    student_id = input("Enter Student ID (numeric): ").strip()

    if not student_id.isdigit():
        print("[ERROR] Student ID must be numeric.")
        return

    if not db.add_student(name, student_id):
        print(f"[ERROR] Student ID {student_id} already exists.")
        return

    # Save images in data/known_faces/{student_id}_{name}/
    # DeepFace.find() will recursively scan this directory
    folder_name = f"{student_id}_{name.replace(' ', '_')}"
    save_path   = os.path.join(BASE_DIR, 'data', 'known_faces', folder_name)
    os.makedirs(save_path, exist_ok=True)

    cam          = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    print(f"\n[INFO] Starting face capture for '{name}'. Look at the camera...")
    print("[INFO] Press ESC to cancel.")
    count = 0
    TARGET = 30

    while count < TARGET:
        ret, frame = cam.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            # Save the full colour face crop — DeepFace works on colour images
            face_crop = frame[y:y+h, x:x+w]
            img_path  = os.path.join(save_path, f"{student_id}_{count}.jpg")
            cv2.imwrite(img_path, face_crop)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 255), 2)
            cv2.putText(frame, f"Captured: {count}/{TARGET}",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow(f'Enrolling: {name}  (ESC to cancel)', frame)
        if cv2.waitKey(100) & 0xFF == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

    if count == 0:
        print("[ERROR] No face detected. Please try again in better lighting.")
        # Roll back DB entry
        import sqlite3
        conn = sqlite3.connect(os.path.join(BASE_DIR, 'data', 'attendance.db'))
        conn.execute("DELETE FROM students WHERE student_id=?", (student_id,))
        conn.commit(); conn.close()
        return

    print(f"\n[SUCCESS] Enrolled {name} with {count} face samples.")
    print("[INFO] DeepFace will build embeddings automatically on first recognition run.")

    # Clear cached representations so DeepFace rescans the DB on next run
    pkl_path = os.path.join(BASE_DIR, 'data', 'known_faces', 'representations_facenet.pkl')
    if os.path.exists(pkl_path):
        os.remove(pkl_path)
        print("[INFO] Cleared DeepFace representation cache for rescan.")


if __name__ == "__main__":
    enroll_student()
