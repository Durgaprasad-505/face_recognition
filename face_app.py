import sys, os, cv2, numpy as np
import face_recognition
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QTabWidget,
    QMessageBox, QGroupBox, QFormLayout, QInputDialog
)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import QTimer, Qt

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/home/ssauto/usr/lib/python3.10/site-packages/cv2/qt/plugins/platforms"

KNOWN_DIR = "known_faces"
UNKNOWN_DIR = "unknown_faces"
os.makedirs(KNOWN_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)


class FaceSystem(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition System")
        self.setGeometry(100, 100, 1200, 650)
        self.setStyleSheet(self.style())

        self.tabs = QTabWidget()
        self.tab1 = QWidget()
        self.tab2 = QWidget()

        self.tabs.addTab(self.tab1, "Live Recognition")
        self.tabs.addTab(self.tab2, "Management")

        self.init_tab1()
        self.init_tab2()

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.tabs)
        self.setLayout(main_layout)

        self.cap = cv2.VideoCapture(0)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

        self.load_known()

    # ================= TAB 1 =================
    def init_tab1(self):
        header = QLabel("FACE RECOGNITION SYSTEM")
        header.setFont(QFont("Arial", 22, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)

        # Info Labels
        self.id_lbl = QLabel("ID : None")
        self.name_lbl = QLabel("Name : None")
        self.identity_lbl = QLabel("Identity : NOT MATCHED")
        self.time_lbl = QLabel("Time : --:--:--")

        for lbl in [self.id_lbl, self.name_lbl, self.identity_lbl, self.time_lbl]:
            lbl.setFont(QFont("Arial", 14, QFont.Bold))

        # Info box
        info_box = QGroupBox("Person Information")
        info_box.setStyleSheet("""
        QGroupBox {
            border: 2px solid #38bdf8;
            border-radius: 10px;
            padding: 15px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
            font-weight: bold;
            color: #38bdf8;
        }
        """)

        form = QFormLayout()
        form.addRow(self.id_lbl)
        form.addRow(self.name_lbl)
        form.addRow(self.identity_lbl)
        form.addRow(self.time_lbl)
        info_box.setLayout(form)

        # Camera
        self.cam_label1 = QLabel()
        self.cam_label1.setFixedSize(640, 480)
        self.cam_label1.setStyleSheet("border:2px solid #22d3ee")

        layout = QHBoxLayout()
        layout.addWidget(info_box, 30)
        layout.addWidget(self.cam_label1, 70)

        main = QVBoxLayout()
        main.addWidget(header)
        main.addSpacing(10)
        main.addLayout(layout)
        self.tab1.setLayout(main)

    # ================= TAB 2 =================
    def init_tab2(self):
        self.enroll_btn = QPushButton("Enroll")
        self.delete_btn = QPushButton("Delete")
        self.update_btn = QPushButton("Update")

        for btn in [self.enroll_btn, self.delete_btn, self.update_btn]:
            btn.setMinimumHeight(45)
            btn.setFont(QFont("Arial", 12, QFont.Bold))

        self.enroll_btn.clicked.connect(self.enroll)
        self.delete_btn.clicked.connect(self.delete_person)
        self.update_btn.clicked.connect(self.update_person)

        btn_layout = QVBoxLayout()
        btn_layout.addSpacing(60)  # move buttons down
        btn_layout.addWidget(self.enroll_btn)
        btn_layout.addWidget(self.delete_btn)
        btn_layout.addWidget(self.update_btn)
        btn_layout.addStretch()

        self.cam_label2 = QLabel()
        self.cam_label2.setFixedSize(640, 480)
        self.cam_label2.setStyleSheet("border:2px solid #fbbf24")

        layout = QHBoxLayout()
        layout.addLayout(btn_layout, 30)
        layout.addWidget(self.cam_label2, 70)

        self.tab2.setLayout(layout)

    # ================= CAMERA =================
    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = face_recognition.face_locations(rgb)
        encs = face_recognition.face_encodings(rgb, faces)

        now = datetime.now().strftime("%H:%M:%S")

        detected = False
        for (t, r, b, l), enc in zip(faces, encs):
            detected = True
            matches = face_recognition.compare_faces(self.known_encs, enc, 0.5)

            if True in matches:
                idx = matches.index(True)
                pid, name = self.known_names[idx].split("_", 1)
                self.update_info(pid, name, True, now)
            else:
                self.update_info("None", "None", False, now)
                self.save_unknown(frame[t:b, l:r])

            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)

        if not detected:
            self.update_info("None", "None", False, now)

        self.show_frame(self.cam_label1, frame)
        self.show_frame(self.cam_label2, frame)

    # ================= INFO =================
    def update_info(self, pid, name, matched, time):
        self.id_lbl.setText(f"ID : {pid}")
        self.name_lbl.setText(f"Name : {name}")
        self.time_lbl.setText(f"Time : {time}")

        if matched:
            self.identity_lbl.setText("Identity : MATCHED")
            self.identity_lbl.setStyleSheet(
                "color:#22c55e; font-size:16px; font-weight:bold;"
            )
        else:
            self.identity_lbl.setText("Identity : NOT MATCHED")
            self.identity_lbl.setStyleSheet(
                "color:#ef4444; font-size:16px; font-weight:bold;"
            )

    # ================= UTILS =================
    def show_frame(self, label, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        label.setPixmap(QPixmap.fromImage(qimg).scaled(label.size()))

    def save_unknown(self, face):
        date = datetime.now().strftime("%Y-%m-%d")
        time = datetime.now().strftime("%H-%M-%S")
        path = os.path.join(UNKNOWN_DIR, date)
        os.makedirs(path, exist_ok=True)
        cv2.imwrite(f"{path}/{time}.jpg", face)

    def load_known(self):
        self.known_encs, self.known_names = [], []
        for f in os.listdir(KNOWN_DIR):
            if f.endswith(".npy"):
                self.known_encs.append(np.load(os.path.join(KNOWN_DIR, f)))
                self.known_names.append(f.replace(".npy", ""))

    # ================= MANAGEMENT =================
    def enroll(self):
        pid, ok = QInputDialog.getText(self, "Enroll", "Enter ID")
        name, ok2 = QInputDialog.getText(self, "Enroll", "Enter Name")
        if not pid or not name:
            return

        ret, frame = self.cap.read()
        enc = face_recognition.face_encodings(frame)
        if enc:
            np.save(f"{KNOWN_DIR}/{pid}_{name}.npy", enc[0])
            self.load_known()

    def delete_person(self):
        pid, ok = QInputDialog.getText(self, "Delete", "Enter ID")
        if not pid:
            return
        for f in os.listdir(KNOWN_DIR):
            if f.startswith(pid + "_"):
                os.remove(os.path.join(KNOWN_DIR, f))
        self.load_known()

    def update_person(self):
        pid, ok = QInputDialog.getText(self, "Update", "Enter ID")
        if not pid:
            return
        self.delete_person()
        self.enroll()

    # ================= STYLE =================
    def style(self):
        return """
        QWidget {
            background-color: #0f172a;
            color: white;
        }
        QPushButton {
            background-color: #38bdf8;
            color: black;
            border-radius: 8px;
            padding: 10px;
        }
        QPushButton:hover {
            background-color: #0ea5e9;
        }
        QLabel {
            color: #e5e7eb;
        }
        """


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = FaceSystem()
    win.show()
    sys.exit(app.exec_())
