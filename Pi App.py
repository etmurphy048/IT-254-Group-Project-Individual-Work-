import sys
import time
import cv2
import numpy as np
import onnxruntime as ort
import serial
import serial.tools.list_ports
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot, QMutex
from PyQt6.QtGui import QImage, QPixmap, QKeyEvent
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QComboBox, QSlider, QVBoxLayout, QHBoxLayout, QGroupBox,
    QGridLayout, QSpinBox
)

INPUT_SIZE = (320, 320)

def letterbox(img, new_shape=INPUT_SIZE, color=(114, 114, 114)):
    shape = img.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


class VideoTrackerThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    stats_ready = pyqtSignal(float, float, int)
    error_signal = pyqtSignal(str)

    def __init__(self, model_path="yolov8n.onnx", camera_index=0, serial_conn=None, serial_mutex=None):
        super().__init__()
        self.model_path = model_path
        self.camera_index = camera_index
        self.serial_conn = serial_conn
        self.serial_mutex = serial_mutex
        self.running = False
        self.auto_track_enabled = False

        # Live sensitivity parameters
        self.conf_threshold = 0.45
        self.iou_threshold = 0.5
        self.kp = 0.12
        self.deadzone = 18
        self.max_step = 16.0  # Controls max degrees/pulse speed per update

    def run(self):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_V4L2
        cam = cv2.VideoCapture(self.camera_index, backend)
        if not cam.isOpened():
            cam = cv2.VideoCapture(self.camera_index)

        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not cam.isOpened():
            self.error_signal.emit(f"Error: Camera {self.camera_index} not accessible.")
            return

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 3
            session = ort.InferenceSession(self.model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
        except Exception as e:
            self.error_signal.emit(f"Model error: {e}")
            cam.release()
            return

        self.running = True
        frame_cx = 640 // 2
        last_serial_time = time.time()
        fps_time = time.time()
        frame_count = 0
        display_fps = 0.0

        while self.running:
            ret, frame = cam.read()
            if not ret:
                time.sleep(0.002)
                continue

            padded_img, ratio, (dw, dh) = letterbox(frame, new_shape=INPUT_SIZE)
            blob = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
            blob = blob.astype(np.float32) / 255.0
            blob = np.transpose(blob, (2, 0, 1))
            blob = np.expand_dims(blob, axis=0)

            t_infer_start = time.perf_counter()
            outputs = session.run([output_name], {input_name: blob})[0]
            t_infer = (time.perf_counter() - t_infer_start) * 1000
            predictions = np.squeeze(outputs).T

            boxes_raw = predictions[:, :4]
            person_scores = predictions[:, 4]

            mask = person_scores >= self.conf_threshold
            boxes_raw = boxes_raw[mask]
            confidences = person_scores[mask]

            detected_boxes = []
            if len(boxes_raw) > 0:
                x1 = boxes_raw[:, 0] - (boxes_raw[:, 2] / 2)
                y1 = boxes_raw[:, 1] - (boxes_raw[:, 3] / 2)
                w = boxes_raw[:, 2]
                h = boxes_raw[:, 3]
                cv_boxes = np.stack([x1, y1, w, h], axis=1).tolist()

                indices = cv2.dnn.NMSBoxes(cv_boxes, confidences.tolist(), self.conf_threshold, self.iou_threshold)

                if len(indices) > 0:
                    for idx in indices.flatten():
                        box = cv_boxes[idx]
                        orig_x1 = int(round((box[0] - dw) / ratio))
                        orig_y1 = int(round((box[1] - dh) / ratio))
                        orig_x2 = int(round((box[0] + box[2] - dw) / ratio))
                        orig_y2 = int(round((box[1] + box[3] - dh) / ratio))
                        detected_boxes.append({
                            "box": (orig_x1, orig_y1, orig_x2, orig_y2),
                            "score": float(confidences[idx]),
                            "area": (orig_x2 - orig_x1) * (orig_y2 - orig_y1)
                        })

            err_x = 0
            if detected_boxes:
                target = max(detected_boxes, key=lambda d: d["area"])
                tx1, ty1, tx2, ty2 = target["box"]
                tcx = (tx1 + tx2) // 2
                err_x = tcx - frame_cx

                # Send command at 50 Hz (every 20 ms) for low-latency response
                now = time.time()
                if self.auto_track_enabled and self.serial_conn and (now - last_serial_time >= 0.02):
                    if self.serial_mutex:
                        self.serial_mutex.lock()
                    try:
                        if self.serial_conn.is_open:
                            cmd = f"<T:{err_x},{self.kp:.3f},{self.deadzone},{self.max_step:.1f}>\n"
                            self.serial_conn.write(cmd.encode("utf-8"))
                            last_serial_time = now
                    except Exception:
                        pass
                    finally:
                        if self.serial_mutex:
                            self.serial_mutex.unlock()

            # Center reference line
            cv2.line(frame, (frame_cx, 0), (frame_cx, 480), (100, 100, 100), 1)

            # Draw deadzone column
            dz = self.deadzone
            cv2.rectangle(frame, (frame_cx - dz, 0), (frame_cx + dz, 480), (40, 40, 40), 1)

            for det in detected_boxes:
                bx1, by1, bx2, by2 = det["box"]
                color = (0, 255, 0) if self.auto_track_enabled else (255, 200, 0)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
                cv2.circle(frame, ((bx1 + bx2) // 2, (by1 + by2) // 2), 4, (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    f"Person {int(det['score'] * 100)}%",
                    (bx1, max(20, by1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )

            frame_count += 1
            if time.time() - fps_time >= 1.0:
                display_fps = frame_count / (time.time() - fps_time)
                frame_count = 0
                fps_time = time.time()

            ai_fps = 1000.0 / t_infer if t_infer > 0 else 0.0
            self.stats_ready.emit(display_fps, ai_fps, err_x)
            self.frame_ready.emit(frame)

        cam.release()

    def stop(self):
        self.running = False
        self.wait()


class TrackerMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Vision Pan Tracker (Horizontal)")
        self.setMinimumSize(1040, 720)

        self.serial_conn = None
        self.serial_mutex = QMutex()
        self.tracker_thread = None

        self.init_ui()
        self.scan_cameras()
        self.refresh_serial_ports()
        self.update_jog_button_states(False)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # Video Panel
        video_panel = QVBoxLayout()
        self.video_label = QLabel()
        self.video_label.setFixedSize(640, 480)
        self.video_label.setStyleSheet("background-color: #1a1a1a; border-radius: 6px;")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("Camera Feed Offline")
        video_panel.addWidget(self.video_label)
        main_layout.addLayout(video_panel, stretch=3)

        # Controls Panel
        controls_panel = QVBoxLayout()

        # 1. Hardware Connection
        conn_group = QGroupBox("Hardware Configuration")
        conn_layout = QGridLayout()

        conn_layout.addWidget(QLabel("Camera:"), 0, 0)
        self.camera_combo = QComboBox()
        self.camera_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        conn_layout.addWidget(self.camera_combo, 0, 1)

        self.btn_scan_cams = QPushButton("Scan")
        self.btn_scan_cams.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_scan_cams.clicked.connect(self.scan_cameras)
        conn_layout.addWidget(self.btn_scan_cams, 0, 2)

        conn_layout.addWidget(QLabel("Serial Port:"), 1, 0)
        self.port_combo = QComboBox()
        self.port_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        conn_layout.addWidget(self.port_combo, 1, 1)

        self.btn_refresh_ports = QPushButton("Refresh")
        self.btn_refresh_ports.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_refresh_ports.clicked.connect(self.refresh_serial_ports)
        conn_layout.addWidget(self.btn_refresh_ports, 1, 2)

        self.btn_serial_toggle = QPushButton("Connect Serial")
        self.btn_serial_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_serial_toggle.clicked.connect(self.toggle_serial_connection)
        conn_layout.addWidget(self.btn_serial_toggle, 2, 0, 1, 3)

        self.btn_camera_toggle = QPushButton("Start Camera Feed")
        self.btn_camera_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_camera_toggle.setStyleSheet("background-color: #1976d2; color: white; font-weight: bold; height: 30px;")
        self.btn_camera_toggle.clicked.connect(self.toggle_camera)
        conn_layout.addWidget(self.btn_camera_toggle, 3, 0, 1, 3)

        self.btn_track_toggle = QPushButton("Enable Auto-Tracking")
        self.btn_track_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_track_toggle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; height: 30px;")
        self.btn_track_toggle.setEnabled(False)
        self.btn_track_toggle.clicked.connect(self.toggle_tracking)
        conn_layout.addWidget(self.btn_track_toggle, 4, 0, 1, 3)

        conn_group.setLayout(conn_layout)
        controls_panel.addWidget(conn_group)

        # 2. Sensitivity Tuning (On the Fly)
        tuning_group = QGroupBox("Servo Sensitivity (Live Adjust)")
        tuning_layout = QGridLayout()

        # Gain (Kp)
        tuning_layout.addWidget(QLabel("Gain (Kp):"), 0, 0)
        self.slider_kp = QSlider(Qt.Orientation.Horizontal)
        self.slider_kp.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_kp.setRange(2, 40)
        self.slider_kp.setValue(12)
        self.slider_kp.valueChanged.connect(self.update_kp)
        tuning_layout.addWidget(self.slider_kp, 0, 1)
        self.lbl_kp_val = QLabel("0.12")
        tuning_layout.addWidget(self.lbl_kp_val, 0, 2)

        # Max Step (Speed Limit)
        tuning_layout.addWidget(QLabel("Max Speed:"), 1, 0)
        self.slider_speed = QSlider(Qt.Orientation.Horizontal)
        self.slider_speed.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_speed.setRange(5, 50)
        self.slider_speed.setValue(16)
        self.slider_speed.valueChanged.connect(self.update_speed)
        tuning_layout.addWidget(self.slider_speed, 1, 1)
        self.lbl_speed_val = QLabel("16 us")
        tuning_layout.addWidget(self.lbl_speed_val, 1, 2)

        # Deadzone
        tuning_layout.addWidget(QLabel("Deadzone:"), 2, 0)
        self.slider_dz = QSlider(Qt.Orientation.Horizontal)
        self.slider_dz.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.slider_dz.setRange(5, 50)
        self.slider_dz.setValue(18)
        self.slider_dz.valueChanged.connect(self.update_deadzone)
        tuning_layout.addWidget(self.slider_dz, 2, 1)
        self.lbl_dz_val = QLabel("18 px")
        tuning_layout.addWidget(self.lbl_dz_val, 2, 2)

        tuning_group.setLayout(tuning_layout)
        controls_panel.addWidget(tuning_group)

        # 3. Horizontal Manual Pan Controls
        jog_group = QGroupBox("Manual Pan (Left/Right/Space)")
        jog_layout = QGridLayout()

        self.btn_left = QPushButton("◀ Pan Left")
        self.btn_right = QPushButton("Pan Right ▶")
        self.btn_center = QPushButton("● Center (90°)")

        for b in [self.btn_left, self.btn_right, self.btn_center]:
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.btn_center.setStyleSheet("font-weight: bold; background-color: #455a64; color: white;")

        self.btn_left.clicked.connect(lambda: self.send_jog(-self.spin_step.value()))
        self.btn_right.clicked.connect(lambda: self.send_jog(self.spin_step.value()))
        self.btn_center.clicked.connect(self.send_home)

        jog_layout.addWidget(self.btn_left, 0, 0)
        jog_layout.addWidget(self.btn_center, 0, 1)
        jog_layout.addWidget(self.btn_right, 0, 2)

        step_layout = QHBoxLayout()
        step_layout.addWidget(QLabel("Step Size (°):"))
        self.spin_step = QSpinBox()
        self.spin_step.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.spin_step.setRange(1, 30)
        self.spin_step.setValue(5)
        step_layout.addWidget(self.spin_step)
        jog_layout.addLayout(step_layout, 1, 0, 1, 3)

        jog_group.setLayout(jog_layout)
        controls_panel.addWidget(jog_group)

        # 4. Telemetry
        telemetry_group = QGroupBox("Telemetry")
        telemetry_layout = QVBoxLayout()

        self.lbl_fps_cam = QLabel("Camera FPS: --")
        self.lbl_fps_ai = QLabel("Inference FPS: --")
        self.lbl_error = QLabel("Pan Error: 0 px")
        self.lbl_status = QLabel("Status: Standby")

        telemetry_layout.addWidget(self.lbl_fps_cam)
        telemetry_layout.addWidget(self.lbl_fps_ai)
        telemetry_layout.addWidget(self.lbl_error)
        telemetry_layout.addWidget(self.lbl_status)

        telemetry_group.setLayout(telemetry_layout)
        controls_panel.addWidget(telemetry_group)

        controls_panel.addStretch()
        main_layout.addLayout(controls_panel, stretch=1)

    def scan_cameras(self):
        self.camera_combo.clear()
        found_cams = 0
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_V4L2

        for idx in range(6):
            cap = cv2.VideoCapture(idx, backend)
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)

            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    self.camera_combo.addItem(f"Camera {idx}", idx)
                    found_cams += 1
                cap.release()

        if found_cams == 0:
            self.camera_combo.addItem("No cameras found", -1)

    def keyPressEvent(self, event: QKeyEvent):
        if not (self.serial_conn and self.serial_conn.is_open):
            super().keyPressEvent(event)
            return

        step = self.spin_step.value()
        key = event.key()

        if key == Qt.Key.Key_Left:
            self.send_jog(-step)
            event.accept()
        elif key == Qt.Key.Key_Right:
            self.send_jog(step)
            event.accept()
        elif key == Qt.Key.Key_Space:
            self.send_home()
            event.accept()
        else:
            super().keyPressEvent(event)

    def refresh_serial_ports(self):
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        for p in ports:
            self.port_combo.addItem(p.device)
        if self.port_combo.count() == 0:
            self.port_combo.addItem("No ports found")

    def toggle_serial_connection(self):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_mutex.lock()
            self.serial_conn.close()
            self.serial_conn = None
            self.serial_mutex.unlock()

            self.btn_serial_toggle.setText("Connect Serial")
            self.btn_serial_toggle.setStyleSheet("")
            self.port_combo.setEnabled(True)
            self.btn_refresh_ports.setEnabled(True)
            self.update_jog_button_states(False)
            self.lbl_status.setText("Serial Disconnected")
        else:
            port = self.port_combo.currentText()
            if port in ("No ports found", ""):
                return
            try:
                self.serial_conn = serial.Serial(port, 115200, timeout=0.05)
                time.sleep(1.5)
                self.btn_serial_toggle.setText("Disconnect Serial")
                self.btn_serial_toggle.setStyleSheet("background-color: #c62828; color: white;")
                self.port_combo.setEnabled(False)
                self.btn_refresh_ports.setEnabled(False)
                self.update_jog_button_states(True)
                self.lbl_status.setText(f"Connected to {port}")
            except Exception as e:
                self.lbl_status.setText(f"Connection Failed: {e}")

    def update_jog_button_states(self, enabled):
        self.btn_left.setEnabled(enabled)
        self.btn_right.setEnabled(enabled)
        self.btn_center.setEnabled(enabled)

    def send_jog(self, d_pan):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_mutex.lock()
            try:
                self.serial_conn.write(f"<J:{d_pan}>\n".encode("utf-8"))
            finally:
                self.serial_mutex.unlock()

    def send_home(self):
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_mutex.lock()
            try:
                self.serial_conn.write(b"<HOME>\n")
            finally:
                self.serial_mutex.unlock()

    def update_kp(self, val):
        real_kp = val / 100.0
        self.lbl_kp_val.setText(f"{real_kp:.2f}")
        if self.tracker_thread:
            self.tracker_thread.kp = real_kp

    def update_speed(self, val):
        self.lbl_speed_val.setText(f"{val} us")
        self.lbl_speed_val.setText(f"{val} us")
        if self.tracker_thread:
            self.tracker_thread.max_step = float(val)

    def update_deadzone(self, val):
        self.lbl_dz_val.setText(f"{val} px")
        if self.tracker_thread:
            self.tracker_thread.deadzone = val

    def toggle_camera(self):
        if self.tracker_thread and self.tracker_thread.isRunning():
            self.tracker_thread.stop()
            self.tracker_thread = None
            self.btn_camera_toggle.setText("Start Camera Feed")
            self.btn_camera_toggle.setStyleSheet("background-color: #1976d2; color: white; font-weight: bold; height: 30px;")
            self.btn_track_toggle.setEnabled(False)
            self.btn_track_toggle.setText("Enable Auto-Tracking")
            self.btn_track_toggle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; height: 30px;")
            self.video_label.setText("Camera Feed Offline")

            self.camera_combo.setEnabled(True)
            self.btn_scan_cams.setEnabled(True)
        else:
            selected_cam_idx = self.camera_combo.currentData()
            if selected_cam_idx is None or selected_cam_idx == -1:
                self.lbl_status.setText("No valid camera selected.")
                return

            self.tracker_thread = VideoTrackerThread(
                camera_index=selected_cam_idx,
                serial_conn=self.serial_conn,
                serial_mutex=self.serial_mutex
            )
            self.tracker_thread.kp = self.slider_kp.value() / 100.0
            self.tracker_thread.max_step = float(self.slider_speed.value())
            self.tracker_thread.deadzone = self.slider_dz.value()

            self.tracker_thread.frame_ready.connect(self.display_frame)
            self.tracker_thread.stats_ready.connect(self.update_stats)
            self.tracker_thread.error_signal.connect(lambda msg: self.lbl_status.setText(msg))
            self.tracker_thread.start()

            self.btn_camera_toggle.setText("Stop Camera Feed")
            self.btn_camera_toggle.setStyleSheet("background-color: #b71c1c; color: white; font-weight: bold; height: 30px;")
            self.btn_track_toggle.setEnabled(True)

            self.camera_combo.setEnabled(False)
            self.btn_scan_cams.setEnabled(False)

    def toggle_tracking(self):
        if not self.tracker_thread:
            return
        enabled = not self.tracker_thread.auto_track_enabled
        self.tracker_thread.auto_track_enabled = enabled

        if enabled:
            self.btn_track_toggle.setText("Disable Auto-Tracking")
            self.btn_track_toggle.setStyleSheet("background-color: #e65100; color: white; font-weight: bold; height: 30px;")
        else:
            self.btn_track_toggle.setText("Enable Auto-Tracking")
            self.btn_track_toggle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; height: 30px;")

    @pyqtSlot(np.ndarray)
    def display_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        q_img = QImage(rgb_frame.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(q_img))

    @pyqtSlot(float, float, int)
    def update_stats(self, cam_fps, ai_fps, err_x):
        self.lbl_fps_cam.setText(f"Camera FPS: {cam_fps:.1f}")
        self.lbl_fps_ai.setText(f"Inference FPS: {ai_fps:.1f}")
        self.lbl_error.setText(f"Pan Error: {err_x:+d}px")

    def closeEvent(self, event):
        if self.tracker_thread and self.tracker_thread.isRunning():
            self.tracker_thread.stop()
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TrackerMainWindow()
    window.show()
    sys.exit(app.exec())