import sqlite3
import os
from datetime import datetime

class DatabaseManager:
    def __init__(self, db_path='data/attendance.db'):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Students table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                student_id TEXT UNIQUE NOT NULL
            )
        ''')
        
        # Attendance table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students (student_id)
            )
        ''')
        
        conn.commit()
        conn.close()

    def add_student(self, name, student_id):
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('INSERT INTO students (name, student_id) VALUES (?, ?)', (name, student_id))
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            return False

    def mark_attendance(self, student_id):
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check if already marked today
        cursor.execute('SELECT * FROM attendance WHERE student_id = ? AND date = ?', (student_id, date_str))
        if cursor.fetchone() is None:
            cursor.execute('INSERT INTO attendance (student_id, date, time) VALUES (?, ?, ?)', 
                           (student_id, date_str, time_str))
            conn.commit()
            conn.close()
            return True, time_str
        
        conn.close()
        return False, None

    def get_student_name(self, student_id):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT name FROM students WHERE student_id = ?', (student_id,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else "Unknown"

    def get_all_attendance(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT students.name, attendance.student_id, attendance.date, attendance.time 
            FROM attendance 
            JOIN students ON attendance.student_id = students.student_id
        ''')
        records = cursor.fetchall()
        conn.close()
        return records
