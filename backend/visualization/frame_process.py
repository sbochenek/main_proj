# main_app\backend\visualization\frame_process.py
import supervision as sv
from PyQt5.QtCore import QObject, pyqtSignal,  pyqtSlot

from .annotators import (
    CarDetectionAnnotator, ParkDetectionAnnotator, ZoneAnnotator,
    TrackingAnnotator, ValidationAnnotator, PredictionAnnotator,
)

class FrameProcessor(QObject):
    # Przetworzona klatka
    frame_ready = pyqtSignal(object)

    # Informacja o błędzie
    error_occurred = pyqtSignal(str)

    # Informacja o zakończeniu przetwarzania
    processing_finished = pyqtSignal()

    visualization_options_changed = pyqtSignal(bool, bool, bool, bool, bool)

    def __init__(self, yolo_detection, tracking, predictions, park_validator, rf_detections=None):
        super().__init__()
        self.yolo_det_annotator = CarDetectionAnnotator()
        self.rf_det_annotator = CarDetectionAnnotator()
        self.park_annotator = ParkDetectionAnnotator()
        self.tracker_annotator = TrackingAnnotator()
        # self.predictions_annotator = Annotator()
        self.validation_annotator = ValidationAnnotator()
        self.prediction_annotator = PredictionAnnotator()
        self.zone_annotator = ZoneAnnotator()

        self.draw_car_detection = False
        self.draw_park_detection = False
        self.draw_tracking = False
        self.draw_validation = False
        self.draw_predictions = False
        self.rf_detections = rf_detections
        self.yolo_detection = yolo_detection
        self.tracking = tracking
        self.predictions = predictions
        self.park_validator = park_validator

        # ostatnia klatka ze źródła BEZ adnotacji (np. do rysowania stref parkowania);
        # podmiana referencji jest atomowa, więc można ją czytać z wątku GUI
        self.last_frame = None

        self.visualization_options_changed.connect(self.set_visualization_options)

    # ---------- konfiguracja i stan ----------
    def set_fps(self, fps: float):
        """Przekazuje fps źródła do modułów, które liczą czas w klatkach."""
        self.park_validator.set_fps(fps)
        self.tracking.set_frame_rate(fps)
        self.predictions.set_fps(fps)

    def reset_state(self):
        """
        Pełne czyszczenie stanu zależnego od historii klatek:
        trackery (ślady, ID), predykcja (filtry Kalmana), walidator (historia ruchu),
        ślady rysowane na obrazie. Wybrane modele/algorytmy zostają.
        """
        self.tracking.reset()
        self.predictions.reset()
        self.park_validator.reset()
        self.tracker_annotator.reset_traces()

    def _only_vehicles(self, detections):
        """Zostawia same pojazdy – piesi nie są brani do walidacji parkowania."""
        if detections is None or len(detections) == 0 or detections.class_id is None:
            return detections
        return detections[self.yolo_detection.vehicle_mask(detections.class_id)]

    @pyqtSlot(object)
    def process_frame(self, frame):
        car_detection_results = None
        car_detection_labels = None
        car_names = None

        park_detection_results = None
        park_detection_labels = None
        park_names = None

        track_detections = None
        track_labels = None

        pred_detections, pred_labels = None, None

        validation_labels = None
        parked_cars_det_validation = None
        if frame is not None:
            self.last_frame = frame.copy()      # annotatory rysują po `frame`
        try:
            # Detekcja pojazdow yolo (tylko pojazdy + opcjonalnie piesi – filtr w YOLODetection)
            if self.yolo_detection.car_det_loaded is not None:
                results = self.yolo_detection.detect_cars(frame)
                if results is not None:
                    car_names = results.names
                    car_detection_results = sv.Detections.from_ultralytics(results)
                    car_detection_labels = [
                        f"{car_names[cls_id]} {conf:.2f}"
                        for cls_id, conf in zip(car_detection_results.class_id,
                                                car_detection_results.confidence)
                    ]
            # Detekcja pojazdow roboflow
            # elif self.rf_detections.car_det_loaded:
            #     result = self.rf_detections.detect_cars(frame)
            #     if result is not None:
            #         car_detection_results = sv.Detections(
            #             xyxy=result.xyxy,
            #             confidence=result.confidence,
            #             class_id=result.class_id
            #         )

            # detekcja miejsc parkingowych YOLO
            if self.yolo_detection.park_det_loaded is not None:
                results = self.yolo_detection.detect_park_slot(frame)
                if results is not None:
                    park_names = results.names
                    park_detection_results = sv.Detections.from_ultralytics(results)
                    park_detection_labels = [
                        f"{park_names[cls_id]} {conf:.2f}"
                        for cls_id, conf in zip(park_detection_results.class_id,
                                                park_detection_results.confidence)
                    ]
            # detekcja miejsc parkingowych ROBOFLOW
            # elif self.rf_detections.park_det_loaded:
            #     result = self.rf_detections.detect_park_slot(frame)
            #     park_detection_results = sv.Detections(
            #             xyxy=result.xyxy,
            #             confidence=result.confidence,
            #             class_id=result.class_id
            #             )
            #     park_names = self.rf_detections.park_class_names
            #     park_detection_labels = [
            #         f"{park_names[cls_id]} {conf:.2f}"
            #         for cls_id, conf in zip(
            #             park_detection_results.class_id,
            #             park_detection_results.confidence
            #         )
            #     ]

            # Tracking pojazdów (i pieszych, jeśli są wykrywani)
            tracking_on = self.tracking.loaded_tracker is not None
            if tracking_on:
                track_detections, track_labels = self.tracking.track_cars(car_detection_results, car_names, frame)

            # walidacja parkowania – tylko pojazdy (piesi są odfiltrowywani).
            # Bez trackingu walidator zwraca status "Nieokreślone".
            # Gdy wczytano strefy z pliku, walidator używa ich zamiast detekcji miejsc.
            if self.draw_validation:
                if tracking_on and track_detections is not None:
                    parked_cars_det_validation, validation_labels = self.park_validator.validate(
                        self._only_vehicles(track_detections), park_detection_results, True, frame.shape)
                else:
                    parked_cars_det_validation, validation_labels = self.park_validator.validate(
                        self._only_vehicles(car_detection_results), park_detection_results, False, frame.shape)

            #  Predykcja
            if tracking_on and self.draw_predictions:
                pred_detections, pred_labels = self.predictions.predict(track_detections, car_names)

            # 4. Wizualizacja
            processed_frame = self.process_visualization( frame,
                car_detection_results, car_detection_labels,
                park_detection_results, park_detection_labels,
                track_detections, track_labels,
                validation_labels, parked_cars_det_validation,
            )

            # Przekazanie gotowej klatki
            self.frame_ready.emit(processed_frame)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.processing_finished.emit()


    def process_visualization(self, frame,
        car_detection_results, car_detection_labels,
        park_detection_results, park_detection_labels,
        track_detections, track_labels,
        validation_labels, car_dets_val):

        try:
            # strefy parkowania z pliku: przy rysowaniu miejsc albo walidacji
            if self.park_validator.has_zones and (self.draw_park_detection or self.draw_validation):
                frame = self.zone_annotator.annotate(frame, self.park_validator.zone_polygons(frame.shape))

            if self.draw_park_detection:
                frame = self.park_annotator.annotate(frame, park_detection_results, park_detection_labels)

            if self.draw_tracking:
                frame = self.tracker_annotator.annotate(frame, track_detections, track_labels)

            if self.draw_car_detection:
                frame = self.yolo_det_annotator.annotate(frame, car_detection_results, car_detection_labels)

            if self.draw_validation:
                frame = self.validation_annotator.annotate(frame, car_dets_val, validation_labels)

            if self.draw_predictions:
                frame = self.prediction_annotator.annotate(frame, self.predictions.trajectories, detections=track_detections)

        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            return frame

    def set_visualization_options(self, draw_car_detection: bool, draw_park_detection: bool, draw_tracking: bool, draw_validation: bool, draw_prediciotn: bool):
        # Wyłączenie modułu = przerwa w historii, więc jego stan jest czyszczony,
        # żeby po ponownym włączeniu nie łączył danych sprzed przerwy.
        if self.draw_validation and not draw_validation:
            self.park_validator.reset()
        if self.draw_predictions and not draw_prediciotn:
            self.predictions.reset()
        if self.draw_tracking and not draw_tracking:
            self.tracker_annotator.reset_traces()

        self.draw_car_detection = draw_car_detection
        self.draw_park_detection = draw_park_detection
        self.draw_tracking = draw_tracking
        self.draw_validation = draw_validation
        self.draw_predictions = draw_prediciotn