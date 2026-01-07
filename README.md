# Getting Started Face Recognition system using Python + OpenCV + face_recognition + PyQt5

sudo apt update
# command 1
pip install opencv-python face-recognition PyQt5 numpy
# command 2
sudo apt install cmake
pip install dlib

# Folder Structure
face_system/
│
├── known_faces/
│   ├── 1_Prasad.npy
│
├── unknown_faces/
│
├── face_system_gui.py


# command 3
python face_app.py

# OVERALL DESIGN

🔹 TAB-1 → Live Recognition

Header

FACE RECOGNITION SYSTEM


Layout

--------------------------------------------------
|  INFO PANEL (LEFT)  |  LIVE CAMERA (RIGHT)     |
--------------------------------------------------

INFO PANEL (Table-style)

If KNOWN

ID        : 1
Name      : Prasad
Identity  : YES
Time      : 12:45:32


If UNKNOWN

ID        : None
Name      : None
Identity  : NOT MATCHED
Time      : 12:45:32


✅ Unknown face saved as:

unknown_faces/
   2026-01-06/
      12-45-32.jpg

🔹 TAB-2 → Management
--------------------------------------------------
| BUTTONS (LEFT) | LIVE CAMERA (RIGHT)           |
--------------------------------------------------

Buttons

1️⃣ Enroll

Ask ID + Name

Capture live frame

Save encoding

2️⃣ Delete

Enter ID

Deletes that person

3️⃣ Update

Enter ID

Capture new face

Replace old data
