# main_app/backend/visualization/annotators.py
"""
Rysowanie wyników na klatce (BGR, OpenCV). Bez zależności od Qt – można używać
także w skryptach ewaluacji i narzędziach.

Każdy annotator ma JEDEN kolor (ramka, tło etykiety, ślad, linia – wszystko w tym samym
kolorze), a kolory różnych annotatorów się nie powtarzają. Wyjątek: walidacja parkowania,
gdzie kolor niesie status – jej kolory są zarezerwowane tylko dla niej:
    zielony = poprawne, czerwony = niepoprawne, niebieski = w ruchu, szarości = brak oceny.

Wspólny styl: ramka o grubości 2 px, etykieta z wypełnionym tłem w kolorze annotatora,
tekst czarny albo biały (wg jasności tła), polskie znaki zamieniane na łacińskie
(czcionki Hershey w cv2.putText ich nie mają).
"""
import cv2
import numpy as np
import supervision as sv


# --------------------------------------------------------------------------- #
# Paleta (kolory RGB w zapisie hex)
# --------------------------------------------------------------------------- #
PALETTE = {
    "car":      "#FFD400",   # detekcja pojazdów – żółty
    "park":     "#B04CFF",   # detekcja miejsc parkingowych – fiolet
    "zone":     "#00D8FF",   # strefy parkowania z pliku – cyjan
    "track":    "#FF8A00",   # tracking – pomarańczowy
    "pred":     "#FF6FB5",   # predykcja ruchu – różowy
    # walidacja parkowania (kolory zarezerwowane dla statusów)
    "ok":       "#1FB84A",   # poprawne parkowanie – zielony
    "bad":      "#E02020",   # niepoprawne parkowanie – czerwony
    "moving":   "#2F6BFF",   # w ruchu – niebieski
    "new":      "#D9D9D9",   # nowe wykrycie – jasnoszary
    "unknown":  "#8C8C8C",   # nieokreślone (brak trackingu) – szary
}

THICKNESS = 2
TEXT_SCALE = 0.6
TEXT_THICKNESS = 2
TEXT_PAD = 4
FONT = cv2.FONT_HERSHEY_SIMPLEX
_ASCII_PL = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def bgr(name_or_hex: str) -> tuple[int, int, int]:
    """Kolor z palety (albo hex '#RRGGBB') w formacie BGR dla OpenCV."""
    h = PALETTE.get(name_or_hex, name_or_hex).lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def sv_color(name_or_hex: str) -> "sv.Color":
    """Kolor z palety jako sv.Color (dla annotatorów supervision)."""
    b, g, r = bgr(name_or_hex)
    return sv.Color(r=r, g=g, b=b)


def text_color_for(color_bgr) -> tuple[int, int, int]:
    """Czarny tekst na jasnym tle, biały na ciemnym (luminancja)."""
    b, g, r = color_bgr
    return (0, 0, 0) if (0.114 * b + 0.587 * g + 0.299 * r) > 150 else (255, 255, 255)


def ascii_pl(text) -> str:
    return str(text).translate(_ASCII_PL)


def draw_label(frame, x, y, text, color_bgr, above: bool = True):
    """Etykieta z tłem w kolorze annotatora; (x, y) = lewy górny róg obiektu."""
    if not text:
        return
    text = ascii_pl(text)
    h, w = frame.shape[:2]
    (tw, th), base = cv2.getTextSize(text, FONT, TEXT_SCALE, TEXT_THICKNESS)
    box_h = th + base + 2 * TEXT_PAD
    top = y - box_h if above else y
    if top < 0:                                     # brak miejsca nad obiektem -> pod górną krawędzią
        top = y
    top = min(top, max(h - box_h, 0))
    x = int(min(max(x, 0), max(w - tw - 2 * TEXT_PAD, 0)))
    cv2.rectangle(frame, (x, int(top)), (x + tw + 2 * TEXT_PAD, int(top) + box_h), color_bgr, -1)
    cv2.putText(frame, text, (x + TEXT_PAD, int(top) + box_h - base - TEXT_PAD),
                FONT, TEXT_SCALE, text_color_for(color_bgr), TEXT_THICKNESS, cv2.LINE_AA)


def draw_box(frame, box, color_bgr, label=None):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, THICKNESS)
    draw_label(frame, x1, y1, label, color_bgr)


# --------------------------------------------------------------------------- #
# Annotatory
# --------------------------------------------------------------------------- #
class BaseAnnotator:
    """Bazowy annotator – jedna odpowiedzialność: rysowanie jednego typu wyników."""
    def annotate(self, frame, detections, labels=None) -> np.ndarray:
        raise NotImplementedError


class _BoxesAnnotator(BaseAnnotator):
    """Ramki + etykiety w jednym kolorze."""
    COLOR = "car"

    def __init__(self, color: str | None = None):
        self.color = bgr(color or self.COLOR)

    def annotate(self, frame, detections, labels=None):
        if detections is None or len(detections) == 0:
            return frame
        use_labels = labels is not None and len(labels) == len(detections)
        for i, box in enumerate(detections.xyxy):
            draw_box(frame, box, self.color, labels[i] if use_labels else None)
        return frame


class CarDetectionAnnotator(_BoxesAnnotator):
    """Detekcje pojazdów (i pieszych): żółte ramki i etykiety."""
    COLOR = "car"


class ParkDetectionAnnotator(_BoxesAnnotator):
    """Detekcje miejsc parkingowych: fioletowe ramki i etykiety."""
    COLOR = "park"


class ZoneAnnotator(BaseAnnotator):
    """Strefy parkowania z pliku: półprzezroczyste wypełnienie, obrys i nazwa – cyjan."""

    def __init__(self, color: str = "zone", alpha: float = 0.18):
        self.color = bgr(color)
        self.alpha = alpha

    def annotate(self, frame, zones, labels=None):
        """zones: lista (nazwa, ndarray (N, 2)) w pikselach klatki – ParkingValidator.zone_polygons()."""
        if not zones:
            return frame
        polys = [np.round(pts).astype(np.int32).reshape(-1, 1, 2) for _, pts in zones]
        overlay = frame.copy()
        cv2.fillPoly(overlay, polys, self.color)
        frame = cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0)
        cv2.polylines(frame, polys, isClosed=True, color=self.color, thickness=THICKNESS, lineType=cv2.LINE_AA)
        for (name, _), poly in zip(zones, polys):
            draw_label(frame, int(poly[:, 0, 0].min()), int(poly[:, 0, 1].min()), name, self.color, above=False)
        return frame


class TrackingAnnotator(BaseAnnotator):
    """Tracking: ramki, etykiety (ID) i ślady – pomarańczowe."""
    TRACE_LENGTH = 40

    def __init__(self, color: str = "track"):
        self.color = bgr(color)
        self._sv_color = sv_color(color)
        self.trace_annotator = self._new_trace_annotator()

    def _new_trace_annotator(self):
        return sv.TraceAnnotator(color=self._sv_color, thickness=THICKNESS, trace_length=self.TRACE_LENGTH)

    def annotate(self, frame, detections, labels=None):
        if detections is None or len(detections) == 0:
            return frame
        # trace wymaga tracker_id; bez niego supervision rzuci błąd
        if detections.tracker_id is not None:
            frame = self.trace_annotator.annotate(scene=frame, detections=detections)
        use_labels = labels is not None and len(labels) == len(detections)
        for i, box in enumerate(detections.xyxy):
            draw_box(frame, box, self.color, labels[i] if use_labels else None)
        return frame

    def reset_traces(self):
        # sv.TraceAnnotator w wielu wersjach nie ma reset(), więc tworzymy nowy.
        # Podmiana referencji jest atomowa – bezpieczna przy wywołaniu z wątku GUI.
        self.trace_annotator = self._new_trace_annotator()


class ValidationAnnotator(BaseAnnotator):
    """Wyniki walidacji parkowania. Kolor wynika ze statusu w etykiecie."""

    # Kolejność jest istotna: "Niepoprawne" musi być sprawdzone przed "Poprawne",
    # bo "Niepoprawne parkowanie" zawiera fragment "poprawne parkowanie".
    _STATUS_COLORS = (
        ("niepoprawne parkowanie", "bad"),
        ("poprawne parkowanie",    "ok"),
        ("w ruchu",                "moving"),
        ("nowe wykrycie",          "new"),
        ("nieokreślone",           "unknown"),
    )
    _DEFAULT = "unknown"

    def __init__(self):
        self._colors = [(frag, bgr(key)) for frag, key in self._STATUS_COLORS]
        self._default = bgr(self._DEFAULT)

    def _color_for(self, label):
        if label:
            low = label.lower()
            for fragment, color in self._colors:
                if fragment in low:
                    return color
        return self._default

    def annotate(self, frame, detections, labels=None):
        if detections is None or len(detections) == 0:
            return frame
        out = frame.copy()
        use_labels = labels is not None and len(labels) == len(detections)
        for i, box in enumerate(detections.xyxy):
            label = labels[i] if use_labels else None
            draw_box(out, box, self._color_for(label), label)
        return out


class PredictionAnnotator(BaseAnnotator):
    """Przewidywane trajektorie: różowa linia od środka obiektu i kropka w punkcie końcowym."""

    def __init__(self, color: str = "pred"):
        self.color = bgr(color)

    def annotate(self, frame, trajectories, detections=None, labels=None):
        """
        trajectories: dict {track_id: ndarray (N, 2)} z Predictions.trajectories
        detections:   opcjonalnie sv.Detections z trackera. Gdy podane, linia
                      zaczyna się w środku aktualnego boxa danego obiektu.
        """
        if not trajectories:
            return frame

        starts = {}
        if detections is not None and detections.tracker_id is not None:
            for box, tid in zip(detections.xyxy, detections.tracker_id):
                starts[int(tid)] = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])

        h, w = frame.shape[:2]
        for tid, pts in trajectories.items():
            if pts is None or len(pts) == 0:
                continue
            pts = np.asarray(pts, dtype=np.float32)
            if tid in starts:
                pts = np.vstack([starts[tid], pts])
            if len(pts) < 2 or np.allclose(pts, pts[0]):      # obiekt stoi – nic do rysowania
                continue

            # ograniczenie do obrazu, żeby cv2 nie dostał wartości spoza int32
            pts[:, 0] = np.clip(pts[:, 0], -w, 2 * w)
            pts[:, 1] = np.clip(pts[:, 1], -h, 2 * h)
            ipts = pts.astype(np.int32)
            cv2.polylines(frame, [ipts.reshape(-1, 1, 2)], isClosed=False,
                          color=self.color, thickness=THICKNESS, lineType=cv2.LINE_AA)
            cv2.circle(frame, tuple(int(v) for v in ipts[-1]), THICKNESS + 2, self.color, -1, cv2.LINE_AA)
        return frame