#!/usr/bin/env python
# main_app/evaluation/eval_tracking.py
"""
Ewaluacja algorytmów śledzenia (SORT, OC-SORT, ByteTrack, BoT-SORT) na sekwencjach wideo
z ręcznie oznaczonymi trajektoriami (GT w formacie MOT 1.1, np. eksport z CVAT) – zgodna
z rozdz. 1.5.4 i podrozdz. 2.6 pracy.

Trackery są uruchamiane dokładnie tak jak w aplikacji – przez klasę Tracking_algorithms
z tracking.py (te same konfiguracje, set_frame_rate, reset, filtr tracker_id != -1).
Detekcje YOLO są liczone raz na sekwencję (rozmiar wejścia 640 px jak w aplikacji, stała
IMGSZ w app.py) i zapisywane w cache, więc każdy tracker dostaje IDENTYCZNE detekcje.

Oceniane konfiguracje progów (--modes, domyślnie obie):
  app – ustawienia aplikacji: detekcje odcięte progiem pewności 0,25, progi trackerów
        z tracking.py (tab. 2.11: track_activation_threshold 0,7, high_conf_det_threshold 0,6),
  f1  – progi dobrane do detektora: detekcje od 0,01 (słabe detekcje trafiają do 2. etapu
        ByteTrack / BoT-SORT), track_activation_threshold = high_conf_det_threshold = próg
        najlepszego F1 detektora z ewaluacji detekcji (best_f1_conf.json z wejścia 640 px).
Detekcje dla obu konfiguracji pochodzą z jednego przebiegu detektora (odcięcie po progu).

Metryki (implementacja wg TrackEval, Luiten i in. 2021; numery wzorów z pracy):
  * MOTA (1.29), MOTP, MODA, TP / FP / FN,
  * IDF1, IDP, IDR (1.30–1.31), IDTP / IDFP / IDFN,
  * HOTA, DetA, AssA (1.32–1.34) – średnia po progach α = 0,05 … 0,95, oraz DetRe, DetPr,
    AssRe, AssPr, LocA, HOTA(0,5),
  * IDSW, Frag, MT / PT / ML (MT: śledzone przez ponad 80% klatek, ML: przez mniej niż 20%),
  * czas aktualizacji trackera (ms / klatkę, bez detekcji) – tylko w tabelach CSV.
Jedyna świadoma różnica względem TrackEval: przerwa w śledzeniu w klatce, w której tracker
nie zwrócił żadnego obiektu, jest liczona jako fragmentacja. Wyniki są liczone osobno dla
każdej sekwencji i łącznie (sumy liczników, AssA / LocA ważone liczbą TP – jak w TrackEval).

Obiekty GT, które NIE są oceniane (ignorowane, jak w MOT17):
  not_ignored = 0, klasy spoza pojazdów i pieszych, piesi bez --pedestrians, visibility < --min-vis.
Predykcje dopasowane (IoU ≥ 0,5) do ignorowanego GT są usuwane, a nie liczone jako FP.

Układ danych (jeden podkatalog = jedna sekwencja):
    video_for_GT/
      ulica_01/
        ulica_01.mp4                        wideo (albo img1/000001.jpg …)
        2026-11-21-14-08_3840_2160_GT.zip   eksport z CVAT "MOT 1.1" albo "CVAT for video 1.1"
        seqinfo.ini                         opcjonalnie (frameRate)

Wyniki (domyślnie evaluation/results_tracking/):
  <model>_img640/ustawienia_aplikacji/  i  <model>_img640/progi_f1/
      metrics.csv          wszystkie metryki: tracker × klasa × sekwencja (+ COMBINED)
      tabela.tex           tabela do pracy: trackery × HOTA, DetA, AssA, MOTA, IDF1, IDSW, Frag, MT, ML
      summary.json         ustawienia, konfiguracje trackerów, krzywe HOTA(α)
      <tracker>/<sekw>.txt wyniki w formacie MOTChallenge (do sprawdzenia oficjalnym TrackEval)
      wykresy[_piesi]/     rysunki do pracy (PDF + PNG)
  _porownanie/             model × konfiguracja × tracker: CSV, porownanie.tex, macierze i słupki

Wykresy wg wytycznych redakcyjnych (prof. Jajszczyk, sekcje D–F): opisy po polsku od dużej
litery, przecinek dziesiętny, wartości w procentach, jednostki w nawiasach kwadratowych,
zmienne kursywą, Times New Roman, trackery rozróżnione kolorem ORAZ znacznikiem / kreskowaniem
(druk czarno-biały), bez tytułów (--titles je włącza).

Uruchomienie (z katalogu main_app):
    python evaluation/eval_tracking.py                       # każdy model × obie konfiguracje × każdy tracker
    python evaluation/eval_tracking.py --include-gt-dets     # j.w. + przebieg z detekcjami GT (sufit)
    python evaluation/eval_tracking.py --weights models/yolo_models/car_det_models/yolo26m.pt --modes app
    python evaluation/eval_tracking.py --pedestrians
    python evaluation/eval_tracking.py --tracker-params params.json --tag buffer60
"""

import argparse
import configparser
import csv
import importlib.util
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from scipy.optimize import linear_sum_assignment


# --------------------------------------------------------------------------- #
# Konfiguracje progów pewności
# --------------------------------------------------------------------------- #
APP_IMGSZ = 640          # app.py: IMGSZ – rozdzielczość, w której aplikacja podaje obrazy detektorom
APP_DET_CONF = 0.25      # próg pewności detektora w konfiguracji "app" (progi trackerów z tracking.py)
DET_CONF = 0.01          # próg detektora w konfiguracji "f1" (słabe detekcje dla 2. etapu kojarzenia)

# Próg najlepszego F1 detektorów pojazdów przy wejściu 640 px (ewaluacja detekcji, podrozdz. 3.1).
# Najpierw czytany z best_f1_conf.json (BEST_F1_JSON); te wartości są zapasowe.
# Klucz = fragment nazwy pliku wag, porównanie bez wielkości liter, "_" i "-".
BEST_F1_CONF = {
    "26x": 0.07,
    "26m": 0.07,
    "v10_vehicle": 0.10,
}
# track_activation_threshold = best_F1 + ACTIVATION_OFFSET, high_conf_det_threshold = best_F1
ACTIVATION_OFFSET = 0.0
# Wartości zapasowe dla modelu spoza BEST_F1_CONF (jak w tracking.py)
TRACK_ACTIVATION_THRESHOLD = 0.7
HIGH_CONF_DET_THRESHOLD = 0.6
# Który parametr danego trackera pełni daną rolę (nazwy jak w pakiecie `trackers`):
#   OC-SORT nie ma track_activation_threshold – high_conf_det_threshold pełni obie role.
TRACKER_THRESHOLD_PARAMS = {
    "SORTTracker":      {"activation": "track_activation_threshold"},
    "ByteTrackTracker": {"activation": "track_activation_threshold", "high_conf": "high_conf_det_threshold"},
    "BoTSORTTracker":   {"activation": "track_activation_threshold", "high_conf": "high_conf_det_threshold"},
    "OCSORTTracker":    {"high_conf": "high_conf_det_threshold"},
}
MODES = ("app", "f1")
MODE_LABEL = {"app": "ustawienia aplikacji", "f1": "progi z najlepszego F1", "gt": "detekcje referencyjne"}
MODE_DIR = {"app": "ustawienia_aplikacji", "f1": "progi_f1", "gt": "detekcje_gt"}
MODE_SHORT = {"app": "ustawienia aplikacji", "f1": "progi z F1", "gt": ""}   # krótkie opisy na osiach


def run_label(r, sep=", "):
    """Opis przebiegu na rysunkach: „YOLO26m, progi z F1”; przebieg z GT bez dopisku."""
    return r["model_label"] if r["mode"] == "gt" else f"{r['model_label']}{sep}{MODE_SHORT[r['mode']]}"


# --------------------------------------------------------------------------- #
# Konfiguracja
# --------------------------------------------------------------------------- #
APP_ROOT = Path(__file__).resolve().parents[1]                     # main_app
DEFAULT_DATA = Path(r"D:\studia_main\7_inzynierka\GT_for_tracking\video_for_GT_10fps")
BEST_F1_JSON = APP_ROOT / "evaluation" / "results_car_detection_640_original" / "best_f1_conf.json"

# GT poprawione w CVAT = zip z eksportu leżący w katalogu sekwencji; gdy kilka – najnowszy.
GT_ZIP_GLOB = "*cars_GT.zip"
GT_ZIP_EXCLUDE = ("park_valid",)          # zipy GT innych ewaluacji (statusy parkowania)
DEFAULT_WEIGHTS_DIR = APP_ROOT / "models" / "yolo_models" / "car_det_models"
DEFAULT_OUT = APP_ROOT / "evaluation" / "results_tracking"

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".ts"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

ALPHAS = np.arange(0.05, 0.99, 0.05)          # progi lokalizacji HOTA (19 wartości)
ALPHA_05 = int(np.argmin(np.abs(ALPHAS - 0.5)))
EPS = np.finfo("float").eps

# Takie same zbiory nazw jak w backend/detections/yolo_detection.py (trzymać w zgodzie)
VEHICLE_CLASS_NAMES = {"car", "truck", "bus", "van", "vehicle", "pickup", "minivan", "suv"}
PEDESTRIAN_CLASS_NAMES = {"person", "pedestrian", "people"}
GROUPS = ("vehicle", "pedestrian")
GROUP_LABEL = {"vehicle": "pojazdy", "pedestrian": "piesi", "class_avg": "średnia klas"}

TRACKER_ORDER = ["SORTTracker", "OCSORTTracker", "ByteTrackTracker", "BoTSORTTracker"]
TRACKER_LABEL = {"SORTTracker": "SORT", "OCSORTTracker": "OC-SORT",
                 "ByteTrackTracker": "ByteTrack", "BoTSORTTracker": "BoT-SORT"}
MODEL_NAMES = {"yolo26m": "YOLO26m", "yolo26x": "YOLO26x", "yolov10_vehicle_detection": "YOLOv10"}


def tlabel(name: str) -> str:
    return TRACKER_LABEL.get(name, name)


def mlabel(stem) -> str:
    if stem is None:
        return "Detekcje referencyjne (GT)"
    return MODEL_NAMES.get(stem, stem[:1].upper() + stem[1:])


# --------------------------------------------------------------------------- #
# Styl wykresów (jak w ewaluacji detekcji)
# --------------------------------------------------------------------------- #
# kolor, znacznik (linie), kreskowanie (słupki) – ten sam tracker zawsze tak samo
TRACKER_STYLE = {
    "SORTTracker":      ("#6a4c93", "o", None),
    "OCSORTTracker":    ("#d68910", "s", "///"),
    "ByteTrackTracker": ("#1f4e9c", "^", "..."),
    "BoTSORTTracker":   ("#c0392b", "D", "xxx"),
}
LW, MS, FONT_PT = 1.0, 3.5, 10


def tstyle(name):
    return TRACKER_STYLE.get(name, ("#555555", "P", "\\\\\\"))


def setup_style(font="Times New Roman"):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [font, "Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
        "xtick.labelsize": FONT_PT - 1, "ytick.labelsize": FONT_PT - 1, "legend.fontsize": FONT_PT - 1,
        "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "0.7",
        "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.6,
        "lines.linewidth": LW, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "hatch.linewidth": 0.6,
    })


def pl(v, d=1):
    """Liczba z przecinkiem dziesiętnym i znakiem minus (−), nie łącznikiem (-)."""
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",").replace("-", "\u2212")


def tex(s: str) -> str:
    """Znak minus w tabeli LaTeX."""
    return s.replace("\u2212", "$-$")


def plural(n, one, few, many):
    """Odmiana liczebnika: 1 sekwencja, 2 sekwencje, 5 sekwencji."""
    if n == 1:
        return f"{n} {one}"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} {few}"
    return f"{n} {many}"


def pct(v, d=1):
    return "–" if v is None or not np.isfinite(v) else pl(100 * v, d) + "%"


def pct_axis(axis, step=0.2):
    axis.set_major_locator(MultipleLocator(step))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}".replace("-", "\u2212")))


class Saver:
    def __init__(self, args):
        self.args = args

    def new(self, h_ratio=0.62, w_cm=None):
        w = (w_cm or self.args.width_cm) / 2.54
        return plt.subplots(figsize=(w, w * h_ratio))

    def save(self, fig, folder: Path, name, title=None):
        if title and self.args.titles:
            fig.axes[0].set_title(title)
        folder.mkdir(parents=True, exist_ok=True)
        for ext in self.args.formats:
            fig.savefig(folder / f"{name}.{ext}", dpi=300 if ext == "png" else None)
        plt.close(fig)



def _norm(name) -> str:
    return re.sub(r"[\s\-_]+", "", str(name).strip().lower())


def group_of_name(name):
    n = _norm(name)
    if n in {_norm(v) for v in VEHICLE_CLASS_NAMES}:
        return "vehicle"
    if n in {_norm(v) for v in PEDESTRIAN_CLASS_NAMES}:
        return "pedestrian"
    return None


# --------------------------------------------------------------------------- #
# Import Tracking_algorithms z aplikacji
# --------------------------------------------------------------------------- #
def load_tracking_module(explicit: Path | None):
    """Ładuje tracking.py z aplikacji po ścieżce pliku (bez zależności od struktury pakietów)."""
    if explicit is not None:
        candidates = [explicit]
    else:
        candidates = [p for p in sorted(APP_ROOT.rglob("tracking.py"))
                      if "evaluation" not in p.parts and "site-packages" not in p.parts]
        candidates = [p for p in candidates
                      if "class Tracking_algorithms" in p.read_text(encoding="utf-8", errors="ignore")]
    if not candidates:
        sys.exit(f"[BŁĄD] Nie znaleziono tracking.py z klasą Tracking_algorithms w {APP_ROOT}. "
                 "Podaj ścieżkę opcją --tracking-py.")
    if len(candidates) > 1:
        print(f"[TRACKING] znaleziono kilka plików tracking.py, używam {candidates[0]}")
    path = candidates[0]
    spec = importlib.util.spec_from_file_location("app_tracking", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"[TRACKING] moduł: {path}")
    return module


# --------------------------------------------------------------------------- #
# Sekwencje: klatki, fps, GT
# --------------------------------------------------------------------------- #
class Sequence:
    def __init__(self, seq_dir: Path, gt_source: str = "zip"):
        self.dir = seq_dir
        self.name = seq_dir.name
        self.gt_text, self.gt_labels, self.gt_origin = load_gt_files(seq_dir, gt_source)
        self.video = None
        self.images = None
        videos = sorted(p for p in seq_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)
        for sub in ("img1", "images", "frames"):
            d = seq_dir / sub
            if d.is_dir():
                imgs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
                if imgs:
                    self.images = imgs
                    break
        if self.images is None and videos:
            if len(videos) > 1:
                print(f"[DATA] {self.name}: kilka plików wideo, używam {videos[0].name}")
            self.video = videos[0]
        if self.images is None and self.video is None:
            raise FileNotFoundError(f"{seq_dir}: brak wideo i katalogu img1/ z klatkami")
        self.seqinfo = self._read_seqinfo()
        self.n_frames, self.fps_source = self._probe()

    def _read_seqinfo(self) -> dict:
        p = self.dir / "seqinfo.ini"
        if not p.exists():
            return {}
        cp = configparser.ConfigParser()
        cp.read(p, encoding="utf-8")
        return dict(cp["Sequence"]) if "Sequence" in cp else {}

    def _probe(self):
        import cv2
        fps = None
        if "framerate" in self.seqinfo:
            fps = float(self.seqinfo["framerate"])
        if self.images is not None:
            return len(self.images), fps
        cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            raise IOError(f"Nie można otworzyć {self.video}")
        vfps = cap.get(cv2.CAP_PROP_FPS)
        # CAP_PROP_FRAME_COUNT bywa niedokładne (zależy od kontenera) – liczymy klatki
        # dekodując, żeby numeracja na pewno zgadzała się z gt.txt
        n = 0
        while cap.grab():
            n += 1
        cap.release()
        if fps is None and vfps and vfps > 0:
            fps = float(vfps)
        return n, fps

    def frames(self):
        """Generator (nr_klatki od 1, klatka BGR) – numeracja jak w gt.txt."""
        import cv2
        if self.images is not None:
            for i, p in enumerate(self.images, 1):
                f = cv2.imread(str(p))
                if f is None:
                    raise IOError(f"Nie można wczytać {p}")
                yield i, f
            return
        cap = cv2.VideoCapture(str(self.video))
        i = 0
        try:
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                i += 1
                yield i, f
        finally:
            cap.release()


def _is_tracking_gt_zip(p: Path) -> bool:
    return p.is_file() and not any(x in p.name.lower() for x in GT_ZIP_EXCLUDE)


def find_gt_zip(seq_dir: Path):
    zips = [p for p in seq_dir.glob(GT_ZIP_GLOB) if _is_tracking_gt_zip(p)]
    return max(zips, key=lambda p: (p.stat().st_mtime, p.name)) if zips else None


def find_sequences(root: Path, gt_source: str) -> list[Path]:
    if gt_source == "zip":
        dirs = {p.parent for p in root.rglob(GT_ZIP_GLOB) if _is_tracking_gt_zip(p)}
        dirs = {d for d in dirs if not d.name.startswith("_")}
    else:
        dirs = {p.parent.parent for p in root.rglob("gt.txt") if p.parent.name == "gt"}
    return sorted(dirs)


def _norm_member(name: str) -> str:
    return name.replace("\\", "/").strip("/").lower()


def cvat_xml_to_mot(xml_bytes: bytes, origin: str):
    """
    Eksport CVAT "for video 1.1" (annotations.xml) -> tekst w formacie MOT 1.1 + lista klas.
      * klatki w XML są od 0, w MOT od 1,
      * ID śladu = id tracka + 1,
      * boxy z outside="1" są pomijane (obiektu nie ma w kadrze),
      * occluded="1" -> visibility 0.0 (domyślnie i tak oceniane; --min-vis 0.5 je pominie).
    """
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_bytes)
    labels = [el.findtext("name") for el in root.iter("label") if el.findtext("name")]
    seen, labels_u = set(), []
    for l in labels:                       # skeletony mogą powtarzać nazwy – zostaw unikalne
        if l not in seen:
            seen.add(l)
            labels_u.append(l)
    labels = labels_u

    task = root.find("meta/task")
    if task is None:
        task = root.find("meta/job")
    if task is not None:
        start = int(task.findtext("start_frame") or 0)
        ffilter = (task.findtext("frame_filter") or "").strip()
        if start != 0 or ffilter:
            print(f"[GT] UWAGA {origin}: start_frame={start}, frame_filter='{ffilter}' – numeracja "
                  "klatek może nie zgadzać się z wideo (zadanie powinno mieć start 0 i krok 1)")

    if root.find("image") is not None and root.find("track") is None:
        sys.exit(f"[BŁĄD] {origin}: to eksport 'CVAT for images' (bez śladów). Do trackingu "
                 "wyeksportuj 'MOT 1.1' albo 'CVAT for video 1.1'.")

    lines, n_outside, n_tracks = [], 0, 0
    for tr in root.iter("track"):
        lab = tr.get("label")
        if lab not in labels:
            labels.append(lab)
        cls = labels.index(lab) + 1
        tid = int(tr.get("id")) + 1
        n_tracks += 1
        for b in tr.iter("box"):
            if b.get("outside") == "1":
                n_outside += 1
                continue
            x1, y1 = float(b.get("xtl")), float(b.get("ytl"))
            x2, y2 = float(b.get("xbr")), float(b.get("ybr"))
            vis = 0.0 if b.get("occluded") == "1" else 1.0
            lines.append(f"{int(b.get('frame')) + 1},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},"
                         f"1,{cls},{vis}")
    if not lines:
        sys.exit(f"[BŁĄD] {origin}: w annotations.xml nie ma żadnych boxów w śladach.")
    print(f"[GT] {origin}: CVAT XML -> {n_tracks} śladów, {len(lines)} boxów "
          f"(pominięte outside: {n_outside})")
    return "\n".join(lines) + "\n", labels


def _read_gt_from_zip(z, origin: str, depth: int = 0):
    """
    Szuka gt.txt w zipie: najpierw .../gt/gt.txt, potem dowolny gt.txt (bez względu na
    wielkość liter). Obsługuje też zip w zipie. Zwraca (tekst, labels | None, opis) albo None.
    """
    import io
    import zipfile
    names = [n for n in z.namelist() if not n.endswith("/")]
    norm = {n: _norm_member(n) for n in names}
    gt_member = next((n for n in names if norm[n].endswith("gt/gt.txt")), None) \
        or next((n for n in names if norm[n].split("/")[-1] == "gt.txt"), None)
    if gt_member is not None:
        prefix = norm[gt_member][:-len("gt.txt")]
        lab_member = next((n for n in names if norm[n] == prefix + "labels.txt"), None)
        text = z.read(gt_member).decode("utf-8-sig")
        labels = None
        if lab_member is not None:
            labels = [ln.strip() for ln in z.read(lab_member).decode("utf-8-sig").splitlines()
                      if ln.strip()] or None
        return text, labels, f"{origin}:{gt_member}"
    xml_member = next((n for n in names if norm[n].split("/")[-1] == "annotations.xml"), None)
    if xml_member is not None:                      # eksport "CVAT for video 1.1"
        text, labels = cvat_xml_to_mot(z.read(xml_member), origin)
        return text, labels, f"{origin}:{xml_member} (CVAT for video)"
    if depth < 2:                                   # zip w zipie (np. paczka pobrana z CVAT)
        for n in names:
            if norm[n].endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner:
                    found = _read_gt_from_zip(inner, f"{origin}:{n}", depth + 1)
                if found is not None:
                    return found
    return None


def load_gt_files(seq_dir: Path, gt_source: str):
    """(tekst gt.txt, lista nazw klas lub None, opis źródła)."""
    import zipfile
    if gt_source == "dir":
        gt = seq_dir / "gt" / "gt.txt"
        return (gt.read_text(encoding="utf-8-sig"), read_labels_txt(seq_dir / "gt" / "labels.txt"),
                str(gt.relative_to(seq_dir.parent)))
    zp = find_gt_zip(seq_dir)
    if zp is None:
        raise FileNotFoundError(f"{seq_dir}: brak pliku {GT_ZIP_GLOB}")
    others = [p.name for p in seq_dir.glob(GT_ZIP_GLOB) if p != zp and _is_tracking_gt_zip(p)]
    if others:
        print(f"[GT] {seq_dir.name}: kilka zipów GT, używam najnowszego {zp.name} (pominięte: {others})")
    with zipfile.ZipFile(zp) as z:
        found = _read_gt_from_zip(z, f"{seq_dir.name}/{zp.name}")
        listing = z.namelist()
    if found is None:
        shown = "\n    ".join(listing[:30]) + ("\n    …" if len(listing) > 30 else "")
        sys.exit(f"[BŁĄD] {zp}: nie znaleziono gt.txt. Zawartość zipa ({len(listing)} pozycji):\n    {shown}\n"
                 "Obsługiwane eksporty CVAT: \"MOT 1.1\" (gt/gt.txt) i \"CVAT for video 1.1\" (annotations.xml).")
    return found


def read_labels_txt(path: Path):
    if not path.exists():
        return None
    names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return names or None


def read_gt(seq: Sequence, args) -> dict:
    """
    Zwraca słownik tablic (po jednym wierszu na obiekt w klatce):
      frame, id, xyxy, group ("vehicle" / "pedestrian" / None), ignore (bool).
    """
    names = seq.gt_labels or args.gt_class_names
    raw = [ln for ln in seq.gt_text.splitlines() if ln.strip()]
    rows = []
    for ln_no, ln in enumerate(raw, 1):
        vals = [v for v in re.split(r"[,\s]+", ln.strip()) if v]
        if len(vals) < 6:
            print(f"[GT] {seq.name}: pominięto błędną linię {ln_no}: {ln}")
            continue
        rows.append([float(v) for v in vals[:9]] + [np.nan] * (9 - min(len(vals), 9)))
    arr = np.array(rows, dtype=float).reshape(-1, 9)

    frame = arr[:, 0].astype(int)
    tid = arr[:, 1].astype(int)
    x, y, w, h = arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
    flag = np.where(np.isnan(arr[:, 6]), 1, arr[:, 6])
    cls = np.where(np.isnan(arr[:, 7]), -1, arr[:, 7]).astype(int)
    vis = np.where(np.isnan(arr[:, 8]), 1.0, arr[:, 8])

    unknown = {}
    if names is not None:
        groups = []
        for c in cls:
            nm = names[c - 1] if 1 <= c <= len(names) else f"<klasa {c}>"
            g = group_of_name(nm)
            if g is None:
                unknown[nm] = unknown.get(nm, 0) + 1
            groups.append(g)
        groups = np.array(groups, dtype=object)
    else:
        print(f"[GT] {seq.name}: brak gt/labels.txt i --gt-class-names – wszystkie obiekty "
              f"traktowane jako '{args.gt_default_group}'")
        groups = np.full(len(frame), args.gt_default_group, dtype=object)

    ignore = (flag == 0) | (vis < args.min_vis) | np.array([g is None for g in groups], dtype=bool)
    if not args.pedestrians:
        ignore |= groups == "pedestrian"

    beyond = frame > seq.n_frames
    if beyond.any():
        print(f"[GT] {seq.name}: {beyond.sum()} wierszy GT poza zakresem wideo "
              f"({seq.n_frames} klatek) – pominięte")
    keep = (frame >= 1) & ~beyond
    gt = {"frame": frame[keep], "id": tid[keep],
          "xyxy": np.c_[x, y, x + w, y + h][keep],
          "group": groups[keep], "ignore": ignore[keep]}

    n_eval = int((~gt["ignore"]).sum())
    msg = f"[GT] {seq.name} ({seq.gt_origin}): {len(gt['frame'])} boxów, {len(np.unique(gt['id']))} trajektorii, " \
          f"ocenianych boxów {n_eval}"
    if unknown:
        msg += f"; ignorowane klasy: {unknown}"
    print(msg)
    if names is not None and np.all(groups == None):  # noqa: E711
        sys.exit(f"[BŁĄD] {seq.name}: żadna klasa z labels.txt ({names}) nie jest pojazdem ani pieszym.")
    return gt


# --------------------------------------------------------------------------- #
# Detekcje (cache)
# --------------------------------------------------------------------------- #
def model_class_groups(model_names: dict) -> dict[int, str]:
    """ID klasy modelu -> grupa; ta sama logika co YOLODetection._update_car_classes."""
    groups = {int(i): group_of_name(n) for i, n in model_names.items()}
    if not any(g == "vehicle" for g in groups.values()):
        print(f"[YOLO] brak znanych nazw pojazdów w {model_names}; wszystkie klasy poza pieszymi = pojazdy")
        groups = {i: ("pedestrian" if g == "pedestrian" else "vehicle") for i, g in groups.items()}
    return groups


def detect_sequence(model, seq: Sequence, classes, args, cache_path: Path):
    if cache_path.exists() and not args.no_cache:
        z = np.load(cache_path)
        print(f"[DETEKCJA] {seq.name}: wczytano z cache ({cache_path.name})")
        return z["frame"], z["xyxy"], z["conf"], z["cls"]

    fr, bx, cf, cl, times = [], [], [], [], []
    t0 = time.perf_counter()
    kw = dict(conf=args.cache_conf, classes=classes, verbose=False)   # jeden przebieg dla obu konfiguracji
    if args.imgsz:
        kw["imgsz"] = args.imgsz
    if args.device is not None:
        kw["device"] = args.device
    for fno, frame in seq.frames():
        r = model(frame, **kw)[0]
        b = r.boxes
        n = len(b)
        if n:
            fr.append(np.full(n, fno))
            bx.append(b.xyxy.cpu().numpy().astype(np.float32))
            cf.append(b.conf.cpu().numpy().astype(np.float32))
            cl.append(b.cls.cpu().numpy().astype(int))
        times.append(sum(r.speed.values()) if getattr(r, "speed", None) else np.nan)
        if fno % 50 == 0:
            print(f"\r[DETEKCJA] {seq.name}: {fno}/{seq.n_frames} klatek "
                  f"({time.perf_counter() - t0:.1f} s)", end="", flush=True)
    print(f"\r[DETEKCJA] {seq.name}: gotowe, {seq.n_frames} klatek ({time.perf_counter() - t0:.1f} s)")
    out = (np.concatenate(fr) if fr else np.zeros(0, int),
           np.concatenate(bx) if bx else np.zeros((0, 4), np.float32),
           np.concatenate(cf) if cf else np.zeros(0, np.float32),
           np.concatenate(cl) if cl else np.zeros(0, int))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, frame=out[0], xyxy=out[1], conf=out[2], cls=out[3])
    return out


def gt_as_detections(gt):
    """Detekcje = oceniane obiekty GT (conf 1.0). Klasy: 0 = pojazd, 1 = pieszy."""
    m = ~gt["ignore"]
    cls = np.array([GROUPS.index(g) for g in gt["group"][m]], dtype=int)
    return gt["frame"][m], gt["xyxy"][m].astype(np.float32), np.ones(m.sum(), np.float32), cls


def split_by_frame(frame, *arrays, n_frames):
    """Lista długości n_frames+1 (indeks = nr klatki) krotek tablic."""
    order = np.argsort(frame, kind="stable")
    frame = frame[order]
    arrays = [a[order] for a in arrays]
    starts = np.searchsorted(frame, np.arange(n_frames + 2))
    return [tuple(a[starts[f]:starts[f + 1]] for a in arrays) for f in range(n_frames + 1)]


# --------------------------------------------------------------------------- #
# Uruchomienie trackera
# --------------------------------------------------------------------------- #
def run_tracker(tracking, alg_name, seq, dets_by_frame, class_names, fps, sv):
    tracking.set_frame_rate(fps)
    tracking.set_track_alg(alg_name)          # wybór + reset stanu (jak w aplikacji)

    cfg = tracking.get_config(tracking.trackers(alg_name))
    need_frames = alg_name == "BoTSORTTracker" and cfg.get("enable_cmc", False)
    source = seq.frames() if need_frames else ((f, None) for f in range(1, seq.n_frames + 1))

    rows, times = [], []
    for fno, frame in source:
        if fno > seq.n_frames:
            break
        xyxy, conf, cls = dets_by_frame[fno]
        d = sv.Detections(xyxy=np.asarray(xyxy, np.float32).reshape(-1, 4),
                          confidence=np.asarray(conf, np.float32),
                          class_id=np.asarray(cls, int))
        t0 = time.perf_counter()
        tracked, _ = tracking.track_cars(d, class_names, frame)
        times.append((time.perf_counter() - t0) * 1000.0)
        if tracked is not None and len(tracked):
            for b, tid, c in zip(tracked.xyxy, tracked.tracker_id, tracked.class_id):
                rows.append((fno, int(tid), *map(float, b), int(c)))
    tracking.reset_track_alg()

    res = np.array(rows, dtype=float).reshape(-1, 7)
    return {"frame": res[:, 0].astype(int), "id": res[:, 1].astype(int),
            "xyxy": res[:, 2:6], "cls": res[:, 6].astype(int),
            "ms": np.asarray(times, dtype=float)}


def write_mot(trk, path: Path):
    """Wynik w formacie MOTChallenge: frame,id,x,y,w,h,conf,cls,-1,-1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for fr, tid, b, c in zip(trk["frame"], trk["id"], trk["xyxy"], trk["cls"]):
            f.write(f"{fr},{tid},{b[0]:.2f},{b[1]:.2f},{b[2] - b[0]:.2f},{b[3] - b[1]:.2f},1,{c},-1,-1\n")


# --------------------------------------------------------------------------- #
# Przygotowanie danych do metryk
# --------------------------------------------------------------------------- #
def box_iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return inter / np.maximum(union, EPS)


def build_timesteps(gt, trk, trk_groups, group, n_frames):
    """
    Dane jednej sekwencji dla jednej grupy klas, w postaci jak w TrackEval:
    lista (gt_ids_t, trk_ids_t, IoU_t) dla każdej klatki, ID przenumerowane 0..N-1.
    Predykcje dopasowane do ignorowanego GT (IoU >= 0.5, Hungarian) są usuwane.
    """
    g_valid = (~gt["ignore"]) & (gt["group"] == group)
    g_ign = gt["ignore"]
    t_mask = np.array([trk_groups.get(int(c)) == group for c in trk["cls"]], dtype=bool)

    gt_f = split_by_frame(gt["frame"], gt["id"], gt["xyxy"], g_valid, g_ign, n_frames=n_frames)
    tr_f = split_by_frame(trk["frame"][t_mask], trk["id"][t_mask], trk["xyxy"][t_mask], n_frames=n_frames)

    steps, removed = [], 0
    for f in range(1, n_frames + 1):
        g_id, g_box, g_val, g_ig = gt_f[f]
        t_id, t_box = tr_f[f]
        keep_g = g_val
        if g_ig.any() and len(t_id):
            # jak w TrackEval (MOT17): dopasowanie do wszystkich GT, usunięcie predykcji,
            # które trafiły na ignorowany GT
            sel = g_val | g_ig
            iou = box_iou(g_box[sel], t_box)
            sc = np.where(iou >= 0.5 - EPS, iou, 0.0)
            r, c = linear_sum_assignment(-sc)
            ok = sc[r, c] > EPS
            hit_ign = g_ig[sel][r[ok]]
            drop = np.zeros(len(t_id), bool)
            drop[c[ok][hit_ign]] = True
            removed += int(drop.sum())
            t_id, t_box = t_id[~drop], t_box[~drop]
        g_id, g_box = g_id[keep_g], g_box[keep_g]
        steps.append([g_id, t_id, box_iou(g_box, t_box)])

    # przenumerowanie ID na 0..N-1
    u_g = np.unique(np.concatenate([s[0] for s in steps])) if steps else np.zeros(0, int)
    u_t = np.unique(np.concatenate([s[1] for s in steps])) if steps else np.zeros(0, int)
    for s in steps:
        s[0] = np.searchsorted(u_g, s[0])
        s[1] = np.searchsorted(u_t, s[1])
    data = {"steps": steps, "num_gt_ids": len(u_g), "num_tracker_ids": len(u_t),
            "num_gt_dets": int(sum(len(s[0]) for s in steps)),
            "num_tracker_dets": int(sum(len(s[1]) for s in steps)),
            "removed_by_ignore": removed}
    return data


# --------------------------------------------------------------------------- #
# Metryki (wg TrackEval: hota.py, clear.py, identity.py)
# --------------------------------------------------------------------------- #
def hota_seq(data):
    A = len(ALPHAS)
    res = {k: np.zeros(A) for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA", "AssRe", "AssPr", "LocA")}
    G, T = data["num_gt_ids"], data["num_tracker_ids"]
    if data["num_tracker_dets"] == 0 or data["num_gt_dets"] == 0:
        res["HOTA_FN"][:] = data["num_gt_dets"]
        res["HOTA_FP"][:] = data["num_tracker_dets"]
        res["LocA"][:] = 1.0
        return res

    potential = np.zeros((G, T))
    gt_cnt = np.zeros((G, 1))
    tr_cnt = np.zeros((1, T))
    for g, t, sim in data["steps"]:
        if len(g) == 0 or len(t) == 0:
            gt_cnt[g] += 1
            tr_cnt[0, t] += 1
            continue
        denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
        sim_iou = np.zeros_like(sim)
        m = denom > EPS
        sim_iou[m] = sim[m] / denom[m]
        potential[g[:, None], t[None, :]] += sim_iou
        gt_cnt[g] += 1
        tr_cnt[0, t] += 1
    global_score = potential / (gt_cnt + tr_cnt - potential)

    matches = [np.zeros((G, T)) for _ in ALPHAS]
    for g, t, sim in data["steps"]:
        if len(g) == 0:
            res["HOTA_FP"] += len(t)
            continue
        if len(t) == 0:
            res["HOTA_FN"] += len(g)
            continue
        score = global_score[g[:, None], t[None, :]] * sim
        r, c = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[r, c] >= alpha - EPS
            ar, ac = r[ok], c[ok]
            n = len(ar)
            res["HOTA_TP"][a] += n
            res["HOTA_FN"][a] += len(g) - n
            res["HOTA_FP"][a] += len(t) - n
            if n:
                res["LocA"][a] += sim[ar, ac].sum()
                matches[a][g[ar], t[ac]] += 1

    for a in range(A):
        mc = matches[a]
        tp = max(1.0, res["HOTA_TP"][a])
        res["AssA"][a] = np.sum(mc * (mc / np.maximum(1, gt_cnt + tr_cnt - mc))) / tp
        res["AssRe"][a] = np.sum(mc * (mc / np.maximum(1, gt_cnt))) / tp
        res["AssPr"][a] = np.sum(mc * (mc / np.maximum(1, tr_cnt))) / tp
    res["LocA"] = np.maximum(1e-10, res["LocA"]) / np.maximum(1e-10, res["HOTA_TP"])
    return res


def hota_combine(list_res):
    res = {k: sum(r[k] for r in list_res) for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP")}
    tp = res["HOTA_TP"]
    for k in ("AssA", "AssRe", "AssPr"):
        res[k] = sum(r[k] * r["HOTA_TP"] for r in list_res) / np.maximum(1e-10, tp)
    loca = sum(r["LocA"] * r["HOTA_TP"] for r in list_res)
    res["LocA"] = np.maximum(1e-10, loca) / np.maximum(1e-10, tp)
    return res


def hota_final(res):
    tp, fn, fp = res["HOTA_TP"], res["HOTA_FN"], res["HOTA_FP"]
    out = dict(res)
    out["DetRe"] = tp / np.maximum(1, tp + fn)
    out["DetPr"] = tp / np.maximum(1, tp + fp)
    out["DetA"] = tp / np.maximum(1, tp + fn + fp)
    out["HOTA"] = np.sqrt(out["DetA"] * res["AssA"])
    out["OWTA"] = np.sqrt(out["DetRe"] * res["AssA"])
    return out


def clear_seq(data, thr):
    G = data["num_gt_ids"]
    r = dict(CLR_TP=0, CLR_FN=0, CLR_FP=0, IDSW=0, MOTP_sum=0.0)
    gt_id_count = np.zeros(G)
    gt_matched_count = np.zeros(G)
    gt_frag_count = np.zeros(G)
    prev_tracker = np.full(G, np.nan)
    prev_step = np.full(G, np.nan)
    for g, t, sim in data["steps"]:
        if len(g) == 0:
            r["CLR_FP"] += len(t)
            continue
        if len(t) == 0:
            r["CLR_FN"] += len(g)
            gt_id_count[g] += 1
            # TrackEval w tym miejscu nie zeruje prev_step, przez co przerwa w klatce bez
            # żadnej predykcji nie jest liczona jako fragmentacja – tu liczymy ją poprawnie
            prev_step[:] = np.nan
            continue
        # pierwszeństwo dla par dopasowanych w poprzedniej klatce (definicja CLEAR MOT)
        score = 1000.0 * (t[None, :] == prev_step[g[:, None]]) + sim
        score[sim < thr - EPS] = 0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]
        m_g, m_t = g[rows], t[cols]
        prev_m = prev_tracker[m_g]
        r["IDSW"] += int(np.sum(~np.isnan(prev_m) & (m_t != prev_m)))
        gt_id_count[g] += 1
        gt_matched_count[m_g] += 1
        not_prev = np.isnan(prev_step)
        prev_tracker[m_g] = m_t
        prev_step[:] = np.nan
        prev_step[m_g] = m_t
        gt_frag_count += not_prev & ~np.isnan(prev_step)
        n = len(rows)
        r["CLR_TP"] += n
        r["CLR_FN"] += len(g) - n
        r["CLR_FP"] += len(t) - n
        if n:
            r["MOTP_sum"] += float(sim[rows, cols].sum())

    present = gt_id_count > 0
    ratio = gt_matched_count[present] / gt_id_count[present]
    r["MT"] = int(np.sum(ratio > 0.8))
    r["PT"] = int(np.sum(ratio >= 0.2)) - r["MT"]
    r["ML"] = int(present.sum()) - r["MT"] - r["PT"]
    r["Frag"] = int(np.sum(np.maximum(gt_frag_count[gt_frag_count > 0] - 1, 0)))
    r["GT_traj"] = int(present.sum())
    return r


def clear_final(r):
    out = dict(r)
    tp, fn, fp, idsw = r["CLR_TP"], r["CLR_FN"], r["CLR_FP"], r["IDSW"]
    n_gt = max(1, tp + fn)
    out["MOTA"] = (tp - fp - idsw) / n_gt
    out["MODA"] = (tp - fp) / n_gt
    out["MOTP"] = r["MOTP_sum"] / max(1, tp)
    out["CLR_Re"] = tp / n_gt
    out["CLR_Pr"] = tp / max(1, tp + fp)
    traj = max(1, r["GT_traj"])
    out["MTR"], out["PTR"], out["MLR"] = r["MT"] / traj, r["PT"] / traj, r["ML"] / traj
    return out


def identity_seq(data, thr):
    G, T = data["num_gt_ids"], data["num_tracker_ids"]
    if data["num_tracker_dets"] == 0:
        return dict(IDTP=0, IDFN=data["num_gt_dets"], IDFP=0)
    if data["num_gt_dets"] == 0:
        return dict(IDTP=0, IDFN=0, IDFP=data["num_tracker_dets"])
    potential = np.zeros((G, T))
    gt_cnt = np.zeros(G)
    tr_cnt = np.zeros(T)
    for g, t, sim in data["steps"]:
        if len(g) and len(t):
            rr, cc = np.nonzero(sim >= thr - EPS)
            np.add.at(potential, (g[rr], t[cc]), 1)
        gt_cnt[g] += 1
        tr_cnt[t] += 1
    fp_mat = np.zeros((G + T, G + T))
    fn_mat = np.zeros((G + T, G + T))
    fp_mat[G:, :T] = 1e10
    fn_mat[:G, T:] = 1e10
    for gi in range(G):
        fn_mat[gi, :T] = gt_cnt[gi]
        fn_mat[gi, T + gi] = gt_cnt[gi]
    for ti in range(T):
        fp_mat[:G, ti] = tr_cnt[ti]
        fp_mat[ti + G, ti] = tr_cnt[ti]
    fn_mat[:G, :T] -= potential
    fp_mat[:G, :T] -= potential
    rows, cols = linear_sum_assignment(fn_mat + fp_mat)
    idfn = int(fn_mat[rows, cols].sum())
    idfp = int(fp_mat[rows, cols].sum())
    return dict(IDTP=int(gt_cnt.sum()) - idfn, IDFN=idfn, IDFP=idfp)


def identity_final(r):
    out = dict(r)
    tp, fn, fp = r["IDTP"], r["IDFN"], r["IDFP"]
    out["IDR"] = tp / max(1, tp + fn)
    out["IDP"] = tp / max(1, tp + fp)
    out["IDF1"] = tp / max(1, tp + 0.5 * fp + 0.5 * fn)
    return out


def evaluate_data(data, thr):
    return {"hota": hota_seq(data), "clear": clear_seq(data, thr), "identity": identity_seq(data, thr),
            "counts": {k: data[k] for k in ("num_gt_dets", "num_tracker_dets", "num_gt_ids",
                                            "num_tracker_ids", "removed_by_ignore")}}


def combine(list_raw):
    return {"hota": hota_combine([r["hota"] for r in list_raw]),
            "clear": {k: sum(r["clear"][k] for r in list_raw) for k in list_raw[0]["clear"]},
            "identity": {k: sum(r["identity"][k] for r in list_raw) for k in list_raw[0]["identity"]},
            "counts": {k: sum(r["counts"][k] for r in list_raw) for k in list_raw[0]["counts"]}}


def summarize(raw, ms=None):
    """Słownik metryk końcowych (skalarnych) + krzywe HOTA(alfa)."""
    h, c, i = hota_final(raw["hota"]), clear_final(raw["clear"]), identity_final(raw["identity"])
    row = {
        "HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])), "AssA": float(np.mean(h["AssA"])),
        "DetRe": float(np.mean(h["DetRe"])), "DetPr": float(np.mean(h["DetPr"])),
        "AssRe": float(np.mean(h["AssRe"])), "AssPr": float(np.mean(h["AssPr"])),
        "LocA": float(np.mean(h["LocA"])), "HOTA(0.5)": float(h["HOTA"][ALPHA_05]),
        "MOTA": c["MOTA"], "MOTP": c["MOTP"], "MODA": c["MODA"],
        "IDF1": i["IDF1"], "IDP": i["IDP"], "IDR": i["IDR"],
        "IDSW": c["IDSW"], "Frag": c["Frag"], "MT": c["MT"], "PT": c["PT"], "ML": c["ML"],
        "MTR": c["MTR"], "MLR": c["MLR"],
        "TP": c["CLR_TP"], "FP": c["CLR_FP"], "FN": c["CLR_FN"],
        "IDTP": i["IDTP"], "IDFP": i["IDFP"], "IDFN": i["IDFN"],
        "GT_dets": raw["counts"]["num_gt_dets"], "GT_ids": raw["counts"]["num_gt_ids"],
        "Trk_dets": raw["counts"]["num_tracker_dets"], "Trk_ids": raw["counts"]["num_tracker_ids"],
        "removed_by_ignore": raw["counts"]["removed_by_ignore"],
    }
    if ms is not None and len(ms):
        row["track_ms_mean"] = float(np.mean(ms))
        row["track_ms_p95"] = float(np.percentile(ms, 95))
        row["track_fps"] = 1000.0 / row["track_ms_mean"] if row["track_ms_mean"] > 0 else float("nan")
    curves = {k: h[k].tolist() for k in ("HOTA", "DetA", "AssA", "LocA")}
    return row, curves

# --------------------------------------------------------------------------- #
# Wykresy (wytyczne redakcyjne)
# --------------------------------------------------------------------------- #
MAIN_METRICS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1")


def grouped_bars(ax, group_labels, series, fmt, label_size=FONT_PT - 3):
    """series: [(etykieta, wartości, kolor, kreskowanie)]; obsługuje wartości ujemne (MOTA)."""
    k = len(series)
    width = 0.84 / max(k, 1)
    x = np.arange(len(group_labels))
    for i, (label, vals, color, hatch) in enumerate(series):
        vals = np.asarray(vals, dtype=float)
        bars = ax.bar(x - 0.42 + width / 2 + i * width, np.nan_to_num(vals), width, label=label,
                      color=color, hatch=hatch, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if not np.isfinite(v):
                continue
            y = b.get_height()
            ax.annotate(fmt(v).replace("-", "\u2212"), (b.get_x() + b.get_width() / 2, y),
                        xytext=(0, 2 if y >= 0 else -2), textcoords="offset points",
                        ha="center", va="bottom" if y >= 0 else "top", fontsize=label_size,
                        rotation=90 if k > 4 else 0)
    ax.set_xticks(x, group_labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    return x


def plot_main_metrics(S, folder, comb, trackers):
    fig, ax = S.new(h_ratio=0.5)
    series = [(tlabel(t), [comb[t][m] for m in MAIN_METRICS], tstyle(t)[0], tstyle(t)[2]) for t in trackers]
    grouped_bars(ax, list(MAIN_METRICS), series, lambda v: f"{100 * v:.0f}")
    lo = min(0.0, min(comb[t]["MOTA"] for t in trackers) - 0.08)
    ax.set_ylim(lo, 1.1)
    pct_axis(ax.yaxis)
    if lo < 0:
        ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("Wartość metryki [%]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(trackers), frameon=False)
    S.save(fig, folder, "metryki_glowne", "Główne metryki śledzenia")


def plot_alpha_curve(S, folder, curves, comb, trackers, key):
    fig, ax = S.new()
    for t in trackers:
        col, mk, _ = tstyle(t)
        ax.plot(ALPHAS, curves[t][key], color=col, marker=mk, ms=MS, lw=LW,
                label=f"{tlabel(t)} ({key} = {pct(comb[t][key])})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, 1)))
    pct_axis(ax.yaxis)
    ax.set_xlabel(r"Próg lokalizacji $\alpha$")
    ax.set_ylabel(rf"{key}$_\alpha$ [%]")
    ax.legend(loc="upper right")
    S.save(fig, folder, f"{key.lower()}_od_alfa", f"{key} w funkcji progu α")


def plot_counts(S, folder, comb, trackers):
    fig, ax = S.new(h_ratio=0.5)
    series = [(tlabel(t), [comb[t]["IDSW"], comb[t]["Frag"]], tstyle(t)[0], tstyle(t)[2]) for t in trackers]
    grouped_bars(ax, ["Zmiany identyfikatora (IDSW)", "Fragmentacje (Frag)"], series,
                 lambda v: f"{int(round(v))}", FONT_PT - 2)
    top = max([comb[t][k] for t in trackers for k in ("IDSW", "Frag")] + [1])
    ax.set_ylim(0, top * 1.18)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Liczba zdarzeń")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(trackers), frameon=False)
    S.save(fig, folder, "idsw_frag", "Zmiany identyfikatora i fragmentacje")


def plot_mt_pt_ml(S, folder, comb, trackers):
    """Udział trajektorii referencyjnych: MT (> 80% klatek), PT (20–80%), ML (< 20%)."""
    fig, ax = S.new(h_ratio=0.12 + 0.09 * len(trackers))
    parts = (("MT", "MT – śledzone przez ponad 80% czasu", "#2e8b57", None),
             ("PT", "PT – śledzone przez 20–80% czasu", "#d4a017", "///"),
             ("ML", "ML – śledzone przez mniej niż 20% czasu", "#c0392b", "xxx"))
    y = np.arange(len(trackers))
    left = np.zeros(len(trackers))
    tot = np.array([max(1, comb[t]["MT"] + comb[t]["PT"] + comb[t]["ML"]) for t in trackers])
    for key, lab, col, hatch in parts:
        v = np.array([comb[t][key] for t in trackers]) / tot
        ax.barh(y, v, left=left, color=col, hatch=hatch, edgecolor="white", linewidth=0.8, label=lab)
        for yi, (l, vi) in enumerate(zip(left, v)):
            if vi >= 0.07:
                ax.text(l + vi / 2, yi, f"{100 * vi:.0f}", ha="center", va="center", color="white",
                        fontsize=FONT_PT - 1, bbox=dict(boxstyle="round,pad=0.12", fc=col, ec="none"))
        left += v
    ax.set_yticks(y, [tlabel(t) for t in trackers])
    ax.set_xlim(0, 1)
    pct_axis(ax.xaxis)
    ax.set_xlabel("Udział trajektorii referencyjnych [%]")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32 - 0.02 * len(trackers)), ncol=1, frameon=False)
    S.save(fig, folder, "mt_pt_ml", "Pokrycie trajektorii referencyjnych")


def plot_heatmap(S, folder, M, row_labels, col_labels, name, cbar_label, title=None, rotate=True):
    """Macierz wartości w [%] (dane jako ułamki); wartości z przecinkiem w komórkach."""
    M = np.asarray(M, dtype=float)
    vmin = min(0.0, np.nanmin(M)) if np.isfinite(M).any() else 0.0
    fig, ax = S.new(h_ratio=0.2 + 0.075 * len(row_labels))
    im = ax.imshow(M, cmap="Blues", vmin=vmin, vmax=1.0, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=25 if rotate else 0,
                  ha="right" if rotate else "center")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.tick_params(length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, pl(100 * v, 1), ha="center", va="center", fontsize=FONT_PT - 1,
                    color="white" if np.isfinite(v) and v > vmin + 0.6 * (1 - vmin) else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(cbar_label)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}"))
    cb.outline.set_linewidth(0.5)
    S.save(fig, folder, name, title)


def plot_run(S, folder, comb, curves, per_seq, trackers, seq_names):
    plot_main_metrics(S, folder, comb, trackers)
    for key in ("HOTA", "DetA", "AssA"):
        plot_alpha_curve(S, folder, curves, comb, trackers, key)
    plot_counts(S, folder, comb, trackers)
    plot_mt_pt_ml(S, folder, comb, trackers)
    if len(seq_names) > 1:
        for m in ("HOTA", "IDF1", "MOTA"):
            M = [[per_seq[t][s][m] for s in seq_names] for t in trackers]
            plot_heatmap(S, folder, M, [tlabel(t) for t in trackers], seq_names,
                         f"{m.lower()}_wg_sekwencji", f"{m} [%]", f"{m} dla poszczególnych sekwencji")


# --------------------------------------------------------------------------- #
# Tabele LaTeX
# --------------------------------------------------------------------------- #
def run_table_tex(comb, trackers, caption, label, path):
    head = (r"\textbf{Algorytm} & \textbf{HOTA} & \textbf{DetA} & \textbf{AssA} & \textbf{MOTA} & "
            r"\textbf{IDF1} & \textbf{IDSW} & \textbf{Frag} & \textbf{MT} & \textbf{ML} \\")
    lines = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\small", r"\renewcommand{\arraystretch}{1.3}", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{lccccccccc}", r"\toprule", head, r"\midrule"]
    for t in trackers:
        c = comb[t]
        lines.append(f"{tlabel(t)} & " + " & ".join(tex(pl(100 * c[m], 1)) for m in MAIN_METRICS)
                     + f" & {int(c['IDSW'])} & {int(c['Frag'])} & {pl(100 * c['MTR'], 1)} & "
                       f"{pl(100 * c['MLR'], 1)}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison_table_tex(results, trackers, path, group="vehicle"):
    cols = "l" + "cc" * len(trackers)
    top = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{tlabel(t)}}}}}" for t in trackers)
    rules = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(trackers)))
    sub = " & ".join(r"\textbf{HOTA} & \textbf{IDF1}" for _ in trackers)
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{HOTA i~IDF1 algorytmów śledzenia pojazdów dla poszczególnych detektorów "
             r"i~konfiguracji progów pewności [\%]}",
             r"\label{tab:sledzenie_porownanie}", r"\small", r"\renewcommand{\arraystretch}{1.3}",
             r"\setlength{\tabcolsep}{4pt}", rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             f"& {top} " + r"\\", rules, rf"\textbf{{Detektor}} & {sub} " + r"\\", r"\midrule"]
    last_mode = None
    for r in sorted(results, key=lambda r: (["app", "f1", "gt"].index(r["mode"]), r["model_label"])):
        if r["mode"] != last_mode:
            if last_mode is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{{1 + 2 * len(trackers)}}}{{l}}{{\textit{{{MODE_LABEL[r['mode']]}}}}} \\")
            last_mode = r["mode"]
        c = r["comb"][group]
        lines.append(f"{r['model_label']} & " + " & ".join(f"{tex(pl(100 * c[t]['HOTA'], 1))} & {tex(pl(100 * c[t]['IDF1'], 1))}"
                                                       for t in trackers) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")



def _fmt(v, nd=3):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


# --------------------------------------------------------------------------- #
# Zapis i wydruk
# --------------------------------------------------------------------------- #
def write_csv(rows, path):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def print_summary(rows):
    head = (f"{'tracker':<11} {'klasa':<11} {'sekwencja':<14} {'HOTA':>6} {'DetA':>6} {'AssA':>6} "
            f"{'MOTA':>7} {'IDF1':>6} {'IDSW':>5} {'Frag':>5} {'MT':>4} {'ML':>4} {'ms':>6}")
    print("\n" + head)
    print("-" * len(head))
    for r in rows:
        if r["sequence"] != "COMBINED":
            continue
        print(f"{tlabel(r['tracker']):<11} {GROUP_LABEL.get(r['class'], r['class'])[:11]:<11} "
              f"{r['sequence'][:14]:<14} {_fmt(r['HOTA']):>6} {_fmt(r['DetA']):>6} {_fmt(r['AssA']):>6} "
              f"{_fmt(r['MOTA']):>7} {_fmt(r['IDF1']):>6} {r.get('IDSW', '–'):>5} {r.get('Frag', '–'):>5} "
              f"{r.get('MT', '–'):>4} {r.get('ML', '–'):>4} {_fmt(r.get('track_ms_mean', np.nan), 2):>6}")
    print("Wiersze per sekwencja: metrics.csv\n")

# --------------------------------------------------------------------------- #
# Progi
# --------------------------------------------------------------------------- #
def load_params(spec):
    if spec is None:
        return {}
    p = Path(spec)
    text = p.read_text(encoding="utf-8") if p.is_file() else spec
    params = json.loads(text)
    bad = set(params) - set(TRACKER_ORDER)
    if bad:
        sys.exit(f"[BŁĄD] Nieznane nazwy trackerów w --tracker-params: {bad}. Dozwolone: {TRACKER_ORDER}")
    return params


def load_best_f1_json(path: Path) -> dict:
    """{nazwa wag bez .pt: próg najlepszego F1 dla pojazdów} z best_f1_conf.json ewaluacji detekcji."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        out = {k: float(v["vehicle"]) for k, v in d.items()
               if isinstance(v, dict) and v.get("vehicle") is not None and np.isfinite(float(v["vehicle"]))}
        print(f"[PROGI] progi najlepszego F1 z {path}: {out}")
        return out
    except FileNotFoundError:
        print(f"[PROGI] brak {path} – używam BEST_F1_CONF z początku pliku")
    except Exception as exc:
        print(f"[PROGI] nie udało się wczytać {path}: {exc} – używam BEST_F1_CONF")
    return {}


def best_f1_for(stem, from_json):
    if stem in from_json:
        return f"best_f1_conf.json['{stem}']", from_json[stem]
    s = _norm(stem)
    for key, val in BEST_F1_CONF.items():
        if _norm(key) in s:
            return f"BEST_F1_CONF['{key}']", float(val)
    return None, None


def resolve_mode(args, mode, stem, from_json):
    """Progi jednej konfiguracji: dict(det_conf, activation, high, source); None = wartość z tracking.py."""
    if mode == "gt":
        return {"det_conf": None, "activation": None, "high": None,
                "source": "detekcje referencyjne (pewność 1,0), progi trackerów z tracking.py"}
    if mode == "app":
        return {"det_conf": args.app_det_conf, "activation": None, "high": None,
                "source": f"próg detektora {args.app_det_conf:g}, progi trackerów "
                          "z tracking.py (tab. 2.11)"}
    key, f1 = best_f1_for(stem, from_json)
    if f1 is None:
        print(f"[PROGI] UWAGA: brak progu najlepszego F1 dla '{stem}' – używam "
              f"{TRACK_ACTIVATION_THRESHOLD} / {HIGH_CONF_DET_THRESHOLD}")
        act, high, src = TRACK_ACTIVATION_THRESHOLD, HIGH_CONF_DET_THRESHOLD, "wartości zapasowe"
    else:
        act, high = round(f1 + ACTIVATION_OFFSET, 4), f1
        src = f"najlepszy F1 = {f1:g} ({key}), offset aktywacji {ACTIVATION_OFFSET:+g}"
    if args.activation_thr is not None:
        act, src = (None if args.activation_thr < 0 else args.activation_thr), src + "; aktywacja z CLI"
    if args.high_conf_thr is not None:
        high, src = (None if args.high_conf_thr < 0 else args.high_conf_thr), src + "; high_conf z CLI"
    return {"det_conf": args.det_conf, "activation": act, "high": high,
            "source": f"próg detektora {args.det_conf:g}, {src}"}


def apply_thresholds(tracking, trackers, thr):
    values = {"activation": thr["activation"], "high_conf": thr["high"]}
    applied = {}
    for tr in trackers:
        params = {p: float(values[role]) for role, p in TRACKER_THRESHOLD_PARAMS.get(tr, {}).items()
                  if values[role] is not None}
        if params and not tracking.update_config(tr, params):
            sys.exit(f"[BŁĄD] Tracker {tr} odrzucił progi {params}")
        applied[tr] = params
    print(f"[PROGI] {thr['source']}")
    for tr in trackers:
        cfg = tracking.get_config(tracking.trackers(tr))
        shown = {p: cfg.get(p) for p in TRACKER_THRESHOLD_PARAMS.get(tr, {}).values()}
        print(f"[PROGI] {tlabel(tr):<10} " + ", ".join(f"{k} = {v}" for k, v in shown.items())
              + ("  (ustawione)" if applied[tr] else "  (z tracking.py)"))
    det, high = thr["det_conf"], thr["high"]
    if det is not None and high is not None and det >= high:
        print(f"[PROGI] UWAGA: próg detektora ({det:g}) ≥ high_conf_det_threshold ({high:g}) – "
              "do 2. etapu ByteTrack / BoT-SORT nie trafi żadna słaba detekcja.")
    return applied


# --------------------------------------------------------------------------- #
# Model i przebieg
# --------------------------------------------------------------------------- #
def prepare_model(args, weights, groups):
    """(model, class_names, trk_groups, classes, det_tag) albo wariant z detekcjami GT."""
    if weights is None:
        return None, {0: "vehicle", 1: "pedestrian"}, {0: "vehicle", 1: "pedestrian"}, None, "gt_dets"
    from ultralytics import YOLO
    model = YOLO(str(weights))
    class_names = {int(k): str(v) for k, v in model.names.items()}
    trk_groups = model_class_groups(class_names)
    classes = sorted(i for i, g in trk_groups.items() if g in groups)
    det_tag = f"{weights.stem}_img{args.imgsz}_conf{args.cache_conf:g}"
    print(f"[MODEL] {weights.name}, klasy użyte: {[class_names[i] for i in classes]}, imgsz = {args.imgsz}")
    if not classes:
        sys.exit(f"[BŁĄD] Model {weights.name} nie ma klas pojazdów/pieszych.")
    return model, class_names, trk_groups, classes, det_tag


def evaluate_run(args, weights, mode, prepared, tracking_mod, seqs, trackers, groups, sv, base_out,
                 from_json, S):
    """Wszystkie trackery dla jednego detektora i jednej konfiguracji progów."""
    stem = None if weights is None else weights.stem
    model_label = mlabel(stem)
    print("\n" + "=" * 78 + f"\n[PRZEBIEG] {model_label} – {MODE_LABEL[mode]}\n" + "=" * 78)
    model, class_names, trk_groups, classes, det_tag = prepared
    tracking = tracking_mod.Tracking_algorithms()          # świeże konfiguracje dla każdego przebiegu
    thr = resolve_mode(args, mode, stem, from_json)
    applied = apply_thresholds(tracking, trackers, thr)
    params = load_params(args.tracker_params)
    for name, p in params.items():
        if not tracking.update_config(name, p):
            sys.exit(f"[BŁĄD] Nieprawidłowe parametry dla {name}: {p}")

    run_dir = (f"{stem}_img{args.imgsz}" if stem else "detekcje_gt") \
        + ("_piesi" if args.pedestrians else "") + (f"_{args.tag}" if args.tag else "")
    out_dir = base_out / run_dir if mode == "gt" else base_out / run_dir / MODE_DIR[mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = DEFAULT_OUT / "_det_cache"
    print(f"[WYNIKI] katalog: {out_dir}")

    raw = {t: {g: {} for g in groups} for t in trackers}
    times = {t: {} for t in trackers}
    seq_info = {}
    for seq, gt, fps in seqs:
        seq_info[seq.name] = {"frames": seq.n_frames, "fps": fps, "gt": seq.gt_origin,
                              "source": str(seq.video or seq.images[0].parent)}
        if weights is None:
            det = gt_as_detections(gt)
        else:
            peds = "_ped" if args.pedestrians else ""
            det = detect_sequence(model, seq, classes, args, cache_dir / f"{seq.name}__{det_tag}{peds}.npz")
            keep = det[2] >= thr["det_conf"] - 1e-9            # odcięcie progiem detektora tej konfiguracji
            det = tuple(a[keep] for a in det)
        dets_by_frame = split_by_frame(det[0], det[1], det[2], det[3], n_frames=seq.n_frames)
        seq_info[seq.name]["detections"] = int(len(det[0]))
        for tr in trackers:
            t0 = time.perf_counter()
            trk = run_tracker(tracking, tr, seq, dets_by_frame, class_names, fps, sv)
            write_mot(trk, out_dir / tr / f"{seq.name}.txt")
            times[tr][seq.name] = trk["ms"]
            for g in groups:
                raw[tr][g][seq.name] = evaluate_data(build_timesteps(gt, trk, trk_groups, g, seq.n_frames),
                                                     args.iou_thr)
            print(f"[TRACKING] {seq.name} / {tlabel(tr)}: {len(np.unique(trk['id']))} ID, "
                  f"{time.perf_counter() - t0:.1f} s")

    # --- metryki ---
    seq_names = list(seq_info)
    rows, curves_all = [], {}
    comb = {g: {} for g in groups}
    per_seq = {g: {t: {} for t in trackers} for g in groups}
    for tr in trackers:
        all_ms = np.concatenate([times[tr][s] for s in seq_names])
        for g in groups:
            for s in seq_names:
                row, _ = summarize(raw[tr][g][s], times[tr][s])
                per_seq[g][tr][s] = row
                rows.append({"model": model_label, "mode": mode, "tracker": tr, "class": g, "sequence": s, **row})
            row, curves = summarize(combine([raw[tr][g][s] for s in seq_names]), all_ms)
            comb[g][tr] = row
            curves_all.setdefault(g, {})[tr] = curves
            rows.append({"model": model_label, "mode": mode, "tracker": tr, "class": g,
                         "sequence": "COMBINED", **row})
    write_csv(rows, out_dir / "metrics.csv")

    n_frames_total = sum(v["frames"] for v in seq_info.values())
    report = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model_label, "weights": str(weights),
        "mode": mode, "mode_label": MODE_LABEL[mode], "imgsz": args.imgsz,
        "pedestrians": args.pedestrians, "iou_thr": args.iou_thr, "min_vis": args.min_vis,
        "thresholds": {**thr, "applied_per_tracker": applied},
        "tracker_configs": {t: tracking.get_config(tracking.trackers(t)) for t in trackers},
        "tracker_params_override": params, "sequences": seq_info, "frames_total": n_frames_total,
        "alphas": ALPHAS.round(2).tolist(), "hota_curves": curves_all, "metrics": rows,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)

    # --- tabele i wykresy ---
    for g in groups:
        sfx = "" if g == "vehicle" else "_piesi"
        run_table_tex(comb[g], trackers,
                      f"Wyniki algorytmów śledzenia ({GROUP_LABEL[g]}, detektor {model_label}, "
                      f"{MODE_LABEL[mode]}, {plural(len(seq_names), 'sekwencja', 'sekwencje', 'sekwencji')}, "
                      f"{plural(n_frames_total, 'klatka', 'klatki', 'klatek')}; "
                      r"wartości w~[\%], IDSW i~Frag w~zdarzeniach)",
                      f"tab:sledzenie_{(stem or 'gt')}_{mode}{sfx}", out_dir / f"tabela{sfx}.tex")
        plot_run(S, out_dir / f"wykresy{sfx}", comb[g], curves_all[g], per_seq[g], trackers, seq_names)

    print_summary(rows)
    print(f"[WYNIKI] zapisano w {out_dir}")
    return {"model_label": model_label, "stem": stem, "mode": mode, "out_dir": out_dir, "comb": comb,
            "thresholds": thr, "tracker_configs": report["tracker_configs"]}


# --------------------------------------------------------------------------- #
# Porównanie przebiegów (detektor × konfiguracja × tracker)
# --------------------------------------------------------------------------- #
def write_comparison(results, trackers, groups, base_out, args, seq_names, S):
    cmp_dir = base_out / ("_porownanie" + (f"_{args.tag}" if args.tag else ""))
    cmp_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        for g in groups:
            for t in trackers:
                rows.append({"model": r["model_label"], "mode": r["mode"], "tracker": t, "class": g,
                             "det_conf": r["thresholds"]["det_conf"],
                             "activation": r["thresholds"]["activation"], "high_conf": r["thresholds"]["high"],
                             **r["comb"][g][t], "results_dir": str(r["out_dir"])})
    write_csv(rows, cmp_dir / "porownanie.csv")
    comparison_table_tex(results, trackers, cmp_dir / "porownanie.tex")

    order = sorted(results, key=lambda r: (["app", "f1", "gt"].index(r["mode"]), r["model_label"]))
    row_labels = [run_label(r) for r in order]
    for g in groups:
        sfx = "" if g == "vehicle" else "_piesi"
        for m in ("HOTA", "IDF1", "MOTA", "DetA", "AssA"):
            M = [[r["comb"][g][t][m] for t in trackers] for r in order]
            plot_heatmap(S, cmp_dir, M, row_labels, [tlabel(t) for t in trackers],
                         f"{m.lower()}_detektor_tracker{sfx}", f"{m} [%]", rotate=False,
                         title=f"{m}: detektor × algorytm śledzenia")
        # słupki: grupy = detektor + konfiguracja, serie = trackery
        for m in ("HOTA", "IDF1", "MOTA"):
            fig, ax = S.new(h_ratio=0.6)
            series = [(tlabel(t), [r["comb"][g][t][m] for r in order], tstyle(t)[0], tstyle(t)[2])
                      for t in trackers]
            ticks = [("Detekcje\nreferencyjne\n(GT)" if r["mode"] == "gt"
                      else r["model_label"] + "\n" + MODE_SHORT[r["mode"]].replace(" ", "\n", 1)) for r in order]
            grouped_bars(ax, ticks, series,
                         lambda v: f"{100 * v:.0f}")
            lo = min(0.0, min(r["comb"][g][t][m] for r in order for t in trackers) - 0.08)
            ax.set_ylim(lo, 1.1)
            pct_axis(ax.yaxis)
            if lo < 0:
                ax.axhline(0, color="0.3", lw=0.8)
            ax.tick_params(axis="x", labelsize=FONT_PT - 2)
            ax.set_ylabel(f"{m} [%]")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(trackers), frameon=False)
            S.save(fig, cmp_dir, f"{m.lower()}_slupki{sfx}", f"{m} dla każdego detektora i konfiguracji")

    with open(cmp_dir / "porownanie.json", "w", encoding="utf-8") as f:
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "sequences": seq_names,
                   "runs": [{"model": r["model_label"], "mode": r["mode"], "results_dir": str(r["out_dir"]),
                             "thresholds": r["thresholds"], "tracker_configs": r["tracker_configs"]}
                            for r in results], "metrics": rows}, f, ensure_ascii=False, indent=2, default=float)

    head = f"{'detektor':<12} {'konfiguracja':<24} {'tracker':<10} {'HOTA':>6} {'DetA':>6} {'AssA':>6} " \
           f"{'MOTA':>7} {'IDF1':>6} {'IDSW':>5}"
    print("\n[PORÓWNANIE] pojazdy, wszystkie sekwencje\n" + head + "\n" + "-" * len(head))
    for r in order:
        for t in trackers:
            c = r["comb"]["vehicle"][t]
            print(f"{r['model_label'][:12]:<12} {MODE_LABEL[r['mode']][:24]:<24} {tlabel(t):<10} "
                  f"{pl(c['HOTA'], 3):>6} {pl(c['DetA'], 3):>6} {pl(c['AssA'], 3):>6} {pl(c['MOTA'], 3):>7} "
                  f"{pl(c['IDF1'], 3):>6} {c['IDSW']:>5}")
    real = [r for r in results if r["mode"] != "gt"] or results
    best = max(((r, t) for r in real for t in trackers), key=lambda x: x[0]["comb"]["vehicle"][x[1]]["HOTA"])
    print(f"\n[PORÓWNANIE] najwyższe HOTA: {best[0]['model_label']} ({MODE_LABEL[best[0]['mode']]}) + "
          f"{tlabel(best[1])} = {pl(best[0]['comb']['vehicle'][best[1]]['HOTA'], 3)}")
    print(f"[PORÓWNANIE] zapisano w {cmp_dir}")


# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description="Ewaluacja trackerów (HOTA, CLEAR MOT, IDF1).")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="katalog z sekwencjami")
    ap.add_argument("--weights", type=Path, nargs="+", default=None,
                    help="wagi detektora (jeden lub kilka plików .pt); domyślnie WSZYSTKIE z car_det_models")
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES),
                    help="konfiguracje progów: app = ustawienia aplikacji, f1 = progi z najlepszego F1")
    ap.add_argument("--include-gt-dets", action="store_true",
                    help="dodaj przebieg z detekcjami GT (górna granica trackerów)")
    ap.add_argument("--gt-dets", action="store_true", help="tylko przebieg z detekcjami GT")
    ap.add_argument("--out", type=Path, default=None, help="katalog wyników (domyślnie evaluation/results_tracking)")
    ap.add_argument("--tag", default="", help="dopisek do nazw katalogów (np. wariant parametrów)")
    ap.add_argument("--trackers", nargs="+", default=TRACKER_ORDER, choices=TRACKER_ORDER)
    ap.add_argument("--tracker-params", default=None,
                    help='JSON (plik albo tekst) z nadpisaniem konfiguracji, np. '
                         '\'{"ByteTrackTracker": {"lost_track_buffer": 60}}\'')
    ap.add_argument("--app-det-conf", type=float, default=APP_DET_CONF,
                    help=f"próg detektora w konfiguracji app (domyślnie {APP_DET_CONF})")
    ap.add_argument("--det-conf", type=float, default=DET_CONF,
                    help=f"próg detektora w konfiguracji f1 (domyślnie {DET_CONF})")
    ap.add_argument("--activation-thr", type=float, default=None,
                    help="konfiguracja f1: próg zakładania śladu zamiast best_F1; ujemny = z tracking.py")
    ap.add_argument("--high-conf-thr", type=float, default=None,
                    help="konfiguracja f1: próg podziału pewne/słabe zamiast best_F1; ujemny = z tracking.py")
    ap.add_argument("--best-f1-json", type=Path, default=BEST_F1_JSON,
                    help="best_f1_conf.json z ewaluacji detekcji (wejście 640 px)")
    ap.add_argument("--gt-source", choices=("zip", "dir"), default="zip",
                    help=f"zip = poprawione GT z CVAT ({GT_ZIP_GLOB}), dir = gt/gt.txt")
    ap.add_argument("--imgsz", type=int, default=APP_IMGSZ, help=f"rozmiar wejścia detektora (domyślnie {APP_IMGSZ})")
    ap.add_argument("--device", default=None, help="np. 0 (GPU) albo cpu")
    ap.add_argument("--pedestrians", action="store_true",
                    help="wykrywaj i oceniaj też pieszych (bez tego piesi w GT są ignorowani)")
    ap.add_argument("--iou-thr", type=float, default=0.5, help="próg IoU dla CLEAR MOT i IDF1")
    ap.add_argument("--min-vis", type=float, default=0.0, help="GT o widoczności poniżej progu są ignorowane")
    ap.add_argument("--fps", type=float, default=None, help="wymuszone fps (domyślnie z seqinfo.ini / wideo)")
    ap.add_argument("--gt-class-names", nargs="+", default=None,
                    help="nazwy klas GT, gdy brak labels.txt (kolejność = numer klasy od 1)")
    ap.add_argument("--gt-default-group", choices=GROUPS, default="vehicle",
                    help="grupa obiektów GT, gdy nazwy klas są nieznane")
    ap.add_argument("--tracking-py", type=Path, default=None, help="ścieżka do tracking.py aplikacji")
    ap.add_argument("--no-cache", action="store_true", help="licz detekcje od nowa")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    ap.add_argument("--width-cm", type=float, default=15.0,
                    help="szerokość rysunku [cm]; ~15 na całą szerokość, ~7,5 do podrysunków obok siebie")
    ap.add_argument("--font", default="Times New Roman")
    ap.add_argument("--titles", action="store_true", help="tytuły na rysunkach (domyślnie bez)")
    return ap.parse_args()


def resolve_runs(args):
    """Lista (wagi | None, konfiguracja)."""
    if args.gt_dets:
        return [(None, "gt")]
    if args.weights:
        for w in args.weights:
            if not w.is_file():
                sys.exit(f"[BŁĄD] Brak pliku wag: {w}")
        models = list(args.weights)
    else:
        models = sorted(DEFAULT_WEIGHTS_DIR.glob("*.pt")) if DEFAULT_WEIGHTS_DIR.is_dir() else []
        if not models:
            sys.exit(f"[BŁĄD] Brak wag *.pt w {DEFAULT_WEIGHTS_DIR} (albo podaj --weights)")
    runs = [(w, m) for w in models for m in args.modes]
    if args.include_gt_dets:
        runs.append((None, "gt"))
    return runs


def main():
    args = parse_args()
    if not args.data.is_dir():
        sys.exit(f"[BŁĄD] Brak katalogu danych: {args.data}")
    seq_dirs = find_sequences(args.data, args.gt_source)
    if not seq_dirs:
        what = GT_ZIP_GLOB if args.gt_source == "zip" else "…/gt/gt.txt"
        sys.exit(f"[BŁĄD] Nie znaleziono sekwencji ({what}) w {args.data}")
    print(f"[DATA] {len(seq_dirs)} sekwencji z GT ({args.gt_source}): {[d.name for d in seq_dirs]}")

    args.cache_conf = min(DET_CONF, args.det_conf, args.app_det_conf)   # jeden przebieg detektora
    runs = resolve_runs(args)
    print(f"[PRZEBIEGI] {len(runs)}: " + ", ".join(f"{mlabel(None if w is None else w.stem)}/{m}" for w, m in runs))

    import supervision as sv
    tracking_mod = load_tracking_module(args.tracking_py)
    trackers = [t for t in TRACKER_ORDER if t in args.trackers]
    groups = ["vehicle"] + (["pedestrian"] if args.pedestrians else [])
    base_out = args.out or DEFAULT_OUT
    from_json = load_best_f1_json(args.best_f1_json)
    setup_style(args.font)
    S = Saver(args)

    seqs = []
    for sd in seq_dirs:
        seq = Sequence(sd, args.gt_source)
        fps = args.fps or seq.fps_source
        if not fps:
            print(f"[DATA] {seq.name}: nieznane fps – przyjęto 30 (użyj --fps)")
            fps = 30.0
        seqs.append((seq, read_gt(seq, args), fps))

    results, prepared = [], {}
    for w, mode in runs:
        key = None if w is None else str(w)
        if key not in prepared:                     # model wczytywany raz dla obu konfiguracji
            prepared[key] = prepare_model(args, w, groups)
        results.append(evaluate_run(args, w, mode, prepared[key], tracking_mod, seqs, trackers, groups,
                                    sv, base_out, from_json, S))
    if len(results) > 1:
        write_comparison(results, trackers, groups, base_out, args, [s[0].name for s in seqs], S)


if __name__ == "__main__":
    main()