from trackers import (
    ByteTrackTracker,
    BoTSORTTracker,
    OCSORTTracker,
    SORTTracker,
)
import threading
from enum import Enum
import supervision as sv

class TrackerAlg(Enum):
    SORTTracker = "SORTTracker"
    OCSORTTracker = "OCSORTTracker"
    BoTSORTTracker = "BoTSORTTracker"
    ByteTrack = "ByteTrackTracker"

class Tracking_algorithms():
  _TRACKER_CLASSES = {
    TrackerAlg.ByteTrack: ByteTrackTracker,
    TrackerAlg.BoTSORTTracker: BoTSORTTracker,
    TrackerAlg.OCSORTTracker: OCSORTTracker,
    TrackerAlg.SORTTracker: SORTTracker,
  }
  def __init__(self):
      self._lock = threading.RLock()
      self.trackers = TrackerAlg
      self.loaded_tracker = None
      self.is_tracking_enabled = False

      self.ByteTrack_config = {'lost_track_buffer':30,
          'frame_rate':30.0,
         'track_activation_threshold':0.7,
          'minimum_consecutive_frames':2,
          'minimum_iou_threshold':0.1,
          'high_conf_det_threshold':0.6
          }

      self.BoTSORTTracker_config = {
        "lost_track_buffer": 30,
        "frame_rate": 30.0,
        "track_activation_threshold": 0.7,
        "minimum_consecutive_frames": 2,
        "minimum_iou_threshold_first_assoc": 0.2,
        "minimum_iou_threshold_second_assoc": 0.5,
        "minimum_iou_threshold_unconfirmed_assoc": 0.3,
        "high_conf_det_threshold": 0.6,
        "enable_cmc": True,  # kompensacja ruchu kamery
        "cmc_method": "sparseOptFlow",  # "sift" "sparseOptFlow" "ecc"
        "cmc_downscale": 2,
        "instant_first_frame_activation": True,
      }

      self.OCSORTTracker_config = {
        "lost_track_buffer": 30,
        "frame_rate": 30.0,
        "minimum_consecutive_frames": 3,
        "minimum_iou_threshold": 0.3,
        "direction_consistency_weight": 0.2,
        "high_conf_det_threshold": 0.6,
        "delta_t": 3,
      }

      self.SORTTracker_config = {
        "lost_track_buffer": 30,
        "frame_rate": 30.0,
        "track_activation_threshold": 0.7,
        "minimum_consecutive_frames": 3,
        "minimum_iou_threshold": 0.3,
      }

      self.ByteTrack = ByteTrackTracker(**self.ByteTrack_config)
      self.BoTSORTTracker = BoTSORTTracker(**self.BoTSORTTracker_config)
      self.OCSORTTracker = OCSORTTracker(**self.OCSORTTracker_config)
      self.SORTTracker = SORTTracker(**self.SORTTracker_config)

  def track_cars(self, cars_detections, class_names, frame=None):
    """
    cars_detections: sv.Detections (z detektora)
    class_names:     dict {class_id: nazwa}, np. results.names
    frame:           klatka BGR, potrzebna BoT-SORT (CMC)
    """
    with self._lock:
        tracker = self.loaded_tracker
        if tracker is None or cars_detections is None:
            return None, None

        if isinstance(tracker, BoTSORTTracker):
            tracked = tracker.update(cars_detections, frame)
        else:
            tracked = tracker.update(cars_detections)

        tracked = tracked[tracked.tracker_id != -1]

    labels = [
        f"ID {tracker_id} {class_names[class_id]}"
        for tracker_id, class_id in zip(tracked.tracker_id, tracked.class_id)
    ]
    return tracked, labels



  def get_config(self, alg: TrackerAlg) -> dict:
    mapping = {
        TrackerAlg.ByteTrack:       self.ByteTrack_config,
        TrackerAlg.BoTSORTTracker:  self.BoTSORTTracker_config,
        TrackerAlg.OCSORTTracker:   self.OCSORTTracker_config,
        TrackerAlg.SORTTracker:     self.SORTTracker_config,
    }
    return mapping[alg]

  def update_config(self, tracker_name: str, new_params: dict):
    alg = TrackerAlg(tracker_name)
    config = self.get_config(alg)
    candidate = {**config, **new_params}

    # najpierw walidacja przez zbudowanie nowego obiektu
    try:
        new_tracker = self._TRACKER_CLASSES[alg](**candidate)
    except Exception as exc:
        print(f"Nieprawidłowe parametry {tracker_name}: {exc}")
        return False

    with self._lock:
        config.update(new_params)
        self._replace_tracker(alg, new_tracker)
    return True

  def _replace_tracker(self, alg: TrackerAlg, new_tracker):
    """Podmienia instancję trackera (także aktywną). Wywoływać pod self._lock."""
    old_tracker = getattr(self, alg.name)   # nazwy enuma = nazwy atrybutów
    setattr(self, alg.name, new_tracker)
    if self.loaded_tracker is old_tracker:
        self.loaded_tracker = new_tracker

  def set_frame_rate(self, fps: float):
    """
    Ustawia frame_rate wszystkich trackerów na fps źródła.
    frame_rate skaluje lost_track_buffer (bufor liczony jest dla 30 fps),
    więc bez tego czas \"pamiętania\" zgubionego obiektu zależy od źródła.
    Trackery są budowane od nowa, więc ich stan jest czyszczony.
    """
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return
    if not (1.0 <= fps <= 240.0):
        print(f"[TRACKING] nieprawidłowe fps={fps}, bez zmian")
        return

    with self._lock:
        for alg in TrackerAlg:
            config = self.get_config(alg)
            if config.get("frame_rate") == fps:
                continue
            try:
                new_tracker = self._TRACKER_CLASSES[alg](**{**config, "frame_rate": fps})
            except Exception as exc:
                print(f"[TRACKING] nie udało się ustawić fps dla {alg.value}: {exc}")
                continue
            config["frame_rate"] = fps
            self._replace_tracker(alg, new_tracker)
    print(f"[TRACKING] frame_rate trackerów = {fps}")

  def reset(self):
    """Czyści stan wszystkich trackerów (ślady, liczniki ID). Aktywny tracker zostaje wybrany."""
    with self._lock:
        for alg in TrackerAlg:
            getattr(self, alg.name).reset()
    print("[TRACKING] zresetowano stan trackerów")

  def set_track_alg(self, algtype):
    with self._lock:
        self.reset_track_alg()
        self.is_tracking_enabled = True
        if algtype == TrackerAlg.ByteTrack.value:
            self.loaded_tracker = self.ByteTrack
        elif algtype == TrackerAlg.BoTSORTTracker.value:
            self.loaded_tracker = self.BoTSORTTracker
        elif algtype == TrackerAlg.OCSORTTracker.value:
            self.loaded_tracker = self.OCSORTTracker
        elif algtype == TrackerAlg.SORTTracker.value:
            self.loaded_tracker = self.SORTTracker
        else:
            self.loaded_tracker = None
            print(f'nieznany typ trackera {algtype}')
            self.is_tracking_enabled = False

        # nowo włączany tracker mógł mieć ślady z wcześniejszego użycia
        if self.loaded_tracker is not None:
            self.loaded_tracker.reset()
        print(f"ustawiono tracker: {self.loaded_tracker.__class__.__name__}"
            f"tracking enabled?: {self.is_tracking_enabled}")

  def reset_track_alg(self):
    with self._lock:
        if self.loaded_tracker is not None:
            self.loaded_tracker.reset()
            print("zresetowano dane trackera")
        self.loaded_tracker = None
        self.is_tracking_enabled = False

  def deactivate_tracking(self):
    print("wylaczanie trackowania")
    self.reset_track_alg()

  def change_tracker(self, algtype):
    print(f"aktywny tracker: {self.loaded_tracker.__class__.__name__ }"
          f"zmiana na tracker {algtype}")
    if self.loaded_tracker.__class__.__name__ == algtype:
      self.deactivate_tracking()
    else:
       self.set_track_alg(algtype)