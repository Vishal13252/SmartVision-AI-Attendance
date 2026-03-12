from db_manager import DatabaseManager
import pandas as pd

def view_report():
    db = DatabaseManager()
    records = db.get_all_attendance()
    
    if not records:
        print("No attendance records found.")
        return

    df = pd.DataFrame(records, columns=['Name', 'Student ID', 'Date', 'Time'])
    print("\n--- Daily Attendance Report ---")
    print(df.to_string(index=False))
    
    # Save to CSV
    df.to_csv('data/attendance_report.csv', index=False)
    print("\n[INFO] Report saved to data/attendance_report.csv")

if __name__ == "__main__":
    view_report()