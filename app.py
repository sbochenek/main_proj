# ./app.py
import sys
print("[APP] Początek pliku", flush=True)
import torch  # noqa: F401
print(f"[APP] torch {torch.__version__}, CUDA: {torch.cuda.is_available()}", flush=True)
# from inference import get_model
# print("[APP] Inference OK", flush=True)

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTimer

from gui.main_window import VideoWindowUI
from controller import AppController

from backend.visualization.video import Video
from backend.visualization.frame_process import FrameProcessor
from backend.detections.yolo_detection import YOLODetection
# from backend.detections.rf_detections import RFdetection
from backend.tracking.tracking import Tracking_algorithms
from backend.predictions.predictions import Predictions
from backend.parking_validator import ParkingValidator

def main():
    app = QApplication(sys.argv)

    # 1. Inicjalizacja warstw
    view = VideoWindowUI()
    yolo_detections = YOLODetection()
    rf_detections = None #RFdetection()
    tracking = Tracking_algorithms()
    # default_predictor=None: predykcja działa dopiero po wybraniu metody z listy w GUI
    predictions = Predictions(default_predictor=None)
    park_validator = ParkingValidator()
    frame_processor = FrameProcessor(yolo_detections, tracking, predictions, park_validator, rf_detections)
    video = Video()

    controller = AppController(view, video, yolo_detections, tracking, predictions, frame_processor, rf_detections)

    app.aboutToQuit.connect(controller.shutdown)
    view.show()
    QTimer.singleShot(50, controller.on_gui_loaded)

    sys.exit(app.exec_())

if __name__ == "__main__":
    main()