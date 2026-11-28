"""
Walidator parkowania.

Statusy:
    "Poprawne parkowanie"     – auto stoi i co najmniej overlap_threshold jego boxa leży
                                w obszarach parkowania (suma obszarów – auto może nachodzić
                                na kilka miejsc / stref naraz),
    "Niepoprawne parkowanie"  – auto stoi poza obszarami parkowania,
    "W ruchu"                 – auto jedzie (albo przed chwilą jechało i stanęło poza
                                obszarem, np. na światłach – przez moving_hold_s),
    "Nowe wykrycie"           – za krótka historia, żeby ocenić ruch,
    "Nieokreślone"            – brak trackingu (bez ID nie da się ocenić ruchu).

Obszary parkowania pochodzą z jednego z dwóch źródeł:
    * detekcje modelu miejsc parkingowych (boxy, argument parking_detections),
    * strefy wczytane z pliku (load_zones) – gdy są wczytane, ZASTĘPUJĄ detekcje.

Format pliku stref (JSON), współrzędne w pikselach klatki:
    {
      "image_size": [3840, 2160],      # opcjonalnie: rozdzielczość, do której odnoszą się punkty
      "normalized": false,             # opcjonalnie: true = współrzędne 0..1
      "zones": [
        {"name": "A", "points": [[x, y], [x, y], [x, y], ...]},   # wielokąt (min. 3 punkty)
        {"name": "B", "box": [x1, y1, x2, y2]}                      # prostokąt
      ]
    }
Obsługiwany jest też plik LabelMe (pola "shapes", "imageWidth", "imageHeight";
kształty "polygon" i "rectangle"). Gdy podano image_size, a klatka ma inną rozdzielczość,
strefy są przeskalowywane.
"""
import json
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TrackState:
    history: deque
    missed: int = 0
    was_moving: bool = False      # ostatni znany status = "W ruchu"
    stopped_frames: int = 0       # ile klatek stoi od momentu zatrzymania


@dataclass
class ValidationResult:
    """Wynik walidacji jednego pojazdu (wygodny do ewaluacji poza GUI)."""
    track_id: int | None
    status: str
    n_regions: int                # na ile obszarów parkowania nachodzi auto
    coverage: float               # część boxa auta leżąca w sumie obszarów parkowania


@dataclass
class ParkingZone:
    name: str
    points: np.ndarray            # (N, 2) wierzchołki wielokąta w pikselach (rozdzielczość image_size)


# --------------------------------------------------------------------------- #
# Wczytywanie stref
# --------------------------------------------------------------------------- #
def _polygon_from_spec(spec, normalized, size):
    if "points" in spec:
        pts = np.asarray(spec["points"], dtype=float).reshape(-1, 2)
        if spec.get("shape_type") == "rectangle" and len(pts) == 2:       # LabelMe: 2 narożniki
            (x1, y1), (x2, y2) = pts
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
    elif "box" in spec:
        x1, y1, x2, y2 = (float(v) for v in spec["box"])
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
    else:
        raise ValueError("strefa musi mieć pole 'points' albo 'box'")
    if len(pts) < 3:
        raise ValueError("wielokąt strefy musi mieć co najmniej 3 punkty")
    if normalized:
        if size is None:
            raise ValueError("współrzędne znormalizowane wymagają 'image_size'")
        pts = pts * np.asarray(size, float)
    return pts


def load_zones_file(path):
    """Zwraca (lista ParkingZone, image_size albo None). Rzuca ValueError z opisem błędu."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"nie można odczytać {path.name}: {exc}") from exc

    if isinstance(data, list):                         # sama lista stref
        data = {"zones": data}
    if not isinstance(data, dict):
        raise ValueError("plik stref musi zawierać obiekt JSON albo listę stref")

    if "shapes" in data:                               # LabelMe
        specs = [s for s in data["shapes"] if s.get("shape_type", "polygon") in ("polygon", "rectangle")]
        size = ((float(data["imageWidth"]), float(data["imageHeight"]))
                if "imageWidth" in data and "imageHeight" in data else None)
        normalized = False
        name_key = "label"
    else:
        specs = data.get("zones")
        if not isinstance(specs, list):
            raise ValueError("brak listy 'zones' w pliku stref")
        size = tuple(float(v) for v in data["image_size"]) if data.get("image_size") else None
        normalized = bool(data.get("normalized", False))
        name_key = "name"

    zones = []
    for i, spec in enumerate(specs, 1):
        if not isinstance(spec, dict):
            raise ValueError(f"strefa {i}: oczekiwano obiektu JSON")
        try:
            pts = _polygon_from_spec(spec, normalized, size)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"strefa {i}: {exc}") from exc
        zones.append(ParkingZone(str(spec.get(name_key) or f"strefa {i}"), pts))
    if not zones:
        raise ValueError("plik nie zawiera żadnej strefy")
    return zones, size


# --------------------------------------------------------------------------- #
# Geometria: pokrycie boxa auta sumą obszarów
# --------------------------------------------------------------------------- #
def _points_in_polygon(px, py, poly):
    """Test parzystości (ray casting) dla wielu punktów naraz."""
    inside = np.zeros(px.shape, dtype=bool)
    x, y = poly[:, 0], poly[:, 1]
    xj, yj = np.roll(x, 1), np.roll(y, 1)
    for xi_, yi_, xj_, yj_ in zip(x, y, xj, yj):
        crosses = (yi_ > py) != (yj_ > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = (xj_ - xi_) * (py - yi_) / (yj_ - yi_) + xi_
        inside ^= crosses & (px < x_at)
    return inside


class ParkingValidator:
    STATUS_OK = "Poprawne parkowanie"
    STATUS_BAD = "Niepoprawne parkowanie"
    STATUS_MOVING = "W ruchu"
    STATUS_NEW = "Nowe wykrycie"
    STATUS_UNKNOWN = "Nieokreślone"   # brak trackingu -> nie da się ocenić ruchu

    DEFAULT_FPS = 30.0
    GRID = 24                         # siatka GRID x GRID punktów do liczenia pokrycia boxa auta

    def __init__(
        self,
        fps: float = DEFAULT_FPS,
        overlap_threshold: float = 0.4,      # min. część auta w obszarach parkowania (suma), żeby uznać parkowanie
        movement_ratio: float = 0.10,        # przesunięcie / szerokość auta, od którego auto "jedzie"
        window_s: float = 1.5,               # okno oceny ruchu [s]
        grace_s: float = 3.0,                # po ilu sekundach bez detekcji usunąć stan auta
        moving_hold_s: float = 30.0,         # jak długo po zatrzymaniu poza obszarem trzymać "W ruchu"
        zones_file=None,                     # opcjonalnie: plik stref parkowania (zamiast detekcji miejsc)
    ):
        self.overlap_threshold = overlap_threshold
        self.movement_ratio = movement_ratio

        # czasy w sekundach – w klatkach przeliczane w set_fps()
        self.window_s = window_s
        self.grace_s = grace_s
        self.moving_hold_s = moving_hold_s

        self._lock = threading.RLock()
        self.tracks: dict[int, TrackState] = {}
        self.zones: list[ParkingZone] = []
        self.zones_image_size = None
        self.zones_path = None
        self.fps = None
        self.set_fps(fps)
        if zones_file:
            self.load_zones(zones_file)

    # ---------- konfiguracja ----------
    def set_fps(self, fps: float):
        """Przelicza okna czasowe na klatki. Zmiana fps czyści stan (historia ma inną długość)."""
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            fps = 0.0
        if not (1.0 <= fps <= 240.0):
            print(f"[VALIDATOR] nieprawidłowe fps={fps}, przyjęto {self.DEFAULT_FPS}")
            fps = self.DEFAULT_FPS

        with self._lock:
            if self.fps == fps:
                return
            self.fps = fps
            self.window = max(2, round(self.window_s * fps))
            self.grace = max(1, round(self.grace_s * fps))
            self.moving_hold = max(0, round(self.moving_hold_s * fps))
            self.smooth_k = max(1, self.window // 5)
            self.tracks = {}
        print(f"[VALIDATOR] fps={fps}: okno={self.window} kl., grace={self.grace} kl., "
              f"hold={self.moving_hold} kl.")

    def reset(self):
        with self._lock:
            self.tracks = {}

    # ---------- strefy parkowania z pliku ----------
    @property
    def has_zones(self) -> bool:
        return bool(self.zones)

    def load_zones(self, path) -> int:
        """Wczytuje strefy z pliku (zastępują detekcje miejsc). Zwraca liczbę stref; ValueError przy błędzie."""
        zones, size = load_zones_file(path)
        with self._lock:
            self.zones, self.zones_image_size, self.zones_path = zones, size, str(path)
            self.tracks = {}
        print(f"[VALIDATOR] wczytano {len(zones)} stref parkowania z {path}"
              + (f" (rozdzielczość {int(size[0])}x{int(size[1])})" if size else ""))
        return len(zones)

    def clear_zones(self):
        """Powrót do obszarów z detekcji miejsc parkingowych."""
        with self._lock:
            self.zones, self.zones_image_size, self.zones_path = [], None, None
            self.tracks = {}
        print("[VALIDATOR] strefy usunięte – obszary z detekcji miejsc")

    def zone_polygons(self, frame_shape=None) -> list[tuple[str, np.ndarray]]:
        """Strefy w pikselach danej klatki (frame_shape = (h, w, ...)); do rysowania i walidacji."""
        zones, size = self.zones, self.zones_image_size
        if not zones:
            return []
        sx = sy = 1.0
        if size is not None and frame_shape is not None:
            h, w = frame_shape[:2]
            sx, sy = w / size[0], h / size[1]
        return [(z.name, z.points * (sx, sy)) for z in zones]

    # ---------- geometria ----------
    @staticmethod
    def calculate_coverage(car_box, parking_box) -> float:
        """Jaka część auta znajduje się w jednym prostokątnym miejscu parkingowym."""
        cx1, cy1, cx2, cy2 = car_box
        px1, py1, px2, py2 = parking_box

        ix1 = max(cx1, px1); iy1 = max(cy1, py1)
        ix2 = min(cx2, px2); iy2 = min(cy2, py2)
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        car_area = max(0, cx2 - cx1) * max(0, cy2 - cy1)
        if car_area == 0:
            return 0.0
        return intersection / car_area

    def _regions(self, parking_detections, frame_shape):
        """Obszary parkowania jako wielokąty: strefy z pliku albo boxy z detekcji."""
        if self.zones:
            return [pts for _, pts in self.zone_polygons(frame_shape)]
        if parking_detections is None or len(parking_detections) == 0:
            return []
        return [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
                for x1, y1, x2, y2 in np.asarray(parking_detections.xyxy, float)]

    def _coverage(self, car_box, regions) -> tuple[int, float]:
        """
        (liczba obszarów, na które nachodzi auto, część boxa auta w SUMIE obszarów).
        Suma liczona na siatce punktów – nakładające się obszary (np. zdublowane
        detekcje miejsc) nie są liczone podwójnie.
        """
        x1, y1, x2, y2 = (float(v) for v in car_box)
        if x2 <= x1 or y2 <= y1 or not regions:
            return 0, 0.0
        g = self.GRID
        xs = x1 + (np.arange(g) + 0.5) * (x2 - x1) / g
        ys = y1 + (np.arange(g) + 0.5) * (y2 - y1) / g
        px, py = np.meshgrid(xs, ys)
        covered = np.zeros(px.shape, dtype=bool)
        n = 0
        for poly in regions:
            if (poly[:, 0].max() <= x1 or poly[:, 0].min() >= x2 or
                    poly[:, 1].max() <= y1 or poly[:, 1].min() >= y2):
                continue                                   # bez wspólnej części (szybki test)
            inside = _points_in_polygon(px, py, poly)
            if inside.any():
                n += 1
                covered |= inside
        return n, float(covered.mean())

    # ---------- ruch ----------
    def _update_track(self, track_id, car_box) -> TrackState:
        x1, y1, x2, y2 = car_box
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        state = self.tracks.get(track_id)
        if state is None:
            state = TrackState(history=deque(maxlen=self.window))
            self.tracks[track_id] = state
        state.history.append((center, max(x2 - x1, 1.0)))
        state.missed = 0
        return state

    def _has_moved(self, state: TrackState) -> bool:
        k = self.smooth_k
        centers = [c for c, _ in state.history]
        start = np.mean(centers[:k], axis=0)
        end = np.mean(centers[-k:], axis=0)
        size = np.median([s for _, s in state.history])
        return float(np.linalg.norm(end - start)) / size >= self.movement_ratio

    # ---------- główna logika ----------
    def classify(self, car_detections, parking_detections, tracking_enabled,
                 frame_shape=None) -> list[ValidationResult]:
        """
        Zwraca listę ValidationResult w kolejności car_detections.
        parking_detections – detekcje miejsc (ignorowane, gdy wczytano strefy z pliku),
        frame_shape        – kształt klatki (h, w, ...), potrzebny do skalowania stref.
        Bez trackingu (lub bez tracker_id) status każdego auta = "Nieokreślone".
        """
        with self._lock:
            if car_detections is None or len(car_detections) == 0:
                self._age_tracks(set())
                return []

            regions = self._regions(parking_detections, frame_shape)
            tracker_ids = car_detections.tracker_id if tracking_enabled else None
            active_ids = set()
            results: list[ValidationResult] = []

            for i, car_box in enumerate(car_detections.xyxy):
                n_regions, coverage = self._coverage(car_box, regions)

                track_id = None
                if tracker_ids is not None:
                    raw = tracker_ids[i]
                    if raw is not None and int(raw) != -1:
                        track_id = int(raw)

                state = None
                if track_id is not None:
                    active_ids.add(track_id)
                    state = self._update_track(track_id, car_box)

                status = self._decide_status(state, coverage)
                results.append(ValidationResult(track_id, status, n_regions, coverage))

            self._age_tracks(active_ids)
            return results

    def validate(self, car_detections, parking_detections, tracking_enabled, frame_shape=None):
        """
        Zwraca (car_detections, labels) tej samej długości.
        car_detections może być None/empty -> (car_detections, [])
        """
        results = self.classify(car_detections, parking_detections, tracking_enabled, frame_shape)
        labels = [
            f"ID {r.track_id}: {r.status}" if r.track_id is not None else r.status
            for r in results
        ]
        return car_detections, labels

    def _decide_status(self, state: TrackState | None, coverage: float) -> str:
        # Reguła parkowania wymaga informacji o ruchu, a tę daje tylko tracker
        if state is None:
            return self.STATUS_UNKNOWN

        # Za krótka historia, żeby ocenić ruch
        if len(state.history) < self.window:
            return self.STATUS_NEW

        # Auto jedzie -> to nie jest parkowanie (niezależnie od nakładania z obszarami)
        if self._has_moved(state):
            state.was_moving = True
            state.stopped_frames = 0
            return self.STATUS_MOVING

        # --- auto stoi ---
        # W obszarach parkowania (także na kilku miejscach naraz)
        if coverage >= self.overlap_threshold:
            state.was_moving = False
            state.stopped_frames = 0
            return self.STATUS_OK

        # Stoi poza obszarem, ale przed chwilą jechało (np. światła, korek) -> trzymaj "W ruchu"
        if state.was_moving and state.stopped_frames < self.moving_hold:
            state.stopped_frames += 1
            return self.STATUS_MOVING

        return self.STATUS_BAD

    def _age_tracks(self, active_ids: set):
        for tid in list(self.tracks):
            if tid in active_ids:
                continue
            state = self.tracks[tid]
            state.missed += 1
            if state.missed > self.grace:
                del self.tracks[tid]