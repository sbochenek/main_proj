#!/usr/bin/env python
# main_app/evaluation/eval_parking_val.py
"""
Ewaluacja walidatora parkowania (backend/.../parking_validator.py) na nagraniach
z GT, w którym pojazdy mają etykiety ze statusem parkowania.

GT: w każdym katalogu sekwencji zip *parkval_GT.zip (albo starsza nazwa *park_valid_GT.zip;
eksport CVAT "MOT 1.1" albo "CVAT for video 1.1"), obok pliku stref *zones*.json, np.
    video_for_GT_10fps/2026-11-21-14-04_3840_2160/
        2026-11-21-14-04_3840_2160.mp4
        2026-11-21-14-04_3840_2160_mot11_parkval_GT.zip
        2026-11-21-14-04_3840_2160_zones.json          <- z zone_editor.py
Etykiety oceniane (wielkość liter i spacje bez znaczenia):
    poprawne, niepoprawne, w ruchu
    wiele miejsc – liczone jako "poprawne" (walidator uznaje auto nachodzące na kilka
                   miejsc za poprawnie zaparkowane)
Każda inna etykieta (np. car / truck / bus, czyli auto bez nadanego statusu) jest
IGNOROWANA: takie auto nie jest oceniane, a decyzja walidatora dla niego nie jest
liczona jako błąd.

Ślad rozcięty w CVAT przy zmianie statusu (np. w ruchu -> niepoprawne) dostaje w eksporcie
nowe ID. Dla walidatora takie kawałki są sklejane z powrotem (ślad kończący się w klatce t
i ślad zaczynający się w t+1..t+STITCH_GAP w tym samym miejscu), żeby miał ciągłą historię ruchu.

Warianty (domyślnie wszystkie kombinacje):
    pojazdy:  "GT"             – boxy i ID z GT (ocena reguł + obszarów parkowania),
              <model pojazdów> – detekcja YOLO + ByteTrack, jak w aplikacji (cały system),
    obszary:  każdy model z park_det_models (detekcja miejsc)
              ORAZ dodatkowy przebieg na strefach z pliku stref sekwencji
              (*zones*.json w katalogu nagrania, narysowane w zone_editor.py).
              Sekwencje bez pliku stref są w przebiegu na strefach pomijane.
Progi detektora pojazdów i ByteTracka (--vehicle-mode, jak --modes w eval_tracking.py):
    app (domyślnie) – ustawienia aplikacji: detekcje od APP_DET_CONF (0,25), progi ByteTracka
                      z tracking.py (track_activation_threshold 0,7, high_conf_det_threshold 0,6),
    f1              – detekcje od VEHICLE_DET_CONF (0,01), oba progi ByteTracka = najlepsze F1
                      detektora (best_f1_conf.json / BEST_F1_CONF).
Detekcje są liczone raz z progiem 0,01 (wspólny cache), a w trybie app odcinane progiem 0,25.

Liczenie (auto × klatka):
    * decyzja walidatora jest dopasowywana do auta z GT po IoU >= MATCH_IOU (Hungarian),
    * ±BOUNDARY_TOL_S wokół zmiany statusu w GT nie jest oceniane (moment zmiany jest umowny),
    * auto z GT dopasowane, ale BEZ OCENY walidatora ("Nowe wykrycie", "Nieokreślone" albo
      inny status nie będący oceną) -> kolumna "brak oceny"; powody są zliczane osobno,
    * auto z GT bez decyzji (niewykryte przez model)  -> kolumna "niewykryte" (FN),
    * decyzja dla auta, którego nie ma w GT (fałszywa detekcja) -> wiersz "brak auta w GT" (FP).
Dodatkowo dla każdego auta z GT: czas od pierwszego dopasowania do pierwszej oceny
oraz liczba aut, które nie dostały żadnej oceny.

Wyniki (evaluation/results_parking/<pojazdy>__<obszary>/):
    confusion_matrix.png / .csv   macierz pomyłek (liczności i % wiersza) z kolumną "brak oceny"
    mistakes.png / .csv           przekłamania posortowane wg liczby, np. "poprawne -> niepoprawne"
    no_decision.png / .csv        kiedy walidator nie wydał oceny: status w GT × powód
    first_decision.csv            dla każdego auta z GT: czas do pierwszej oceny [s]
    class_metrics.png             precision / recall / F1 każdego statusu
    metrics.csv                   metryki łącznie i per sekwencja
    summary.json                  ustawienia i wszystkie liczby
oraz przy kilku kombinacjach evaluation/results_parking/_porownanie/ (tabela i mapy cieplne).

Uruchomienie (z katalogu main_app):
    python evaluation/eval_parking_val.py
    python evaluation/eval_parking_val.py --car-models yolo26x.pt --park-models YOLO_DET_26_m_mixed_dataset.pt
    python evaluation/eval_parking_val.py --no-gt-vehicles --imgsz 1280
    python evaluation/eval_parking_val.py --zones-only            # tylko strefy z plików
    python evaluation/eval_parking_val.py --no-zones              # tylko modele miejsc
    python evaluation/eval_parking_val.py --zones strefy/wspolne.json   # jeden plik dla wszystkich
    python evaluation/eval_parking_val.py --vehicle-mode f1            # progi z najlepszego F1

Wymaga eval_trackers.py (albo eval_tracking.py) w tym samym katalogu – stamtąd jest
uruchamianie detektora pojazdów i trackera, odczyt zipów i styl wykresów.
"""

import argparse
import csv
import importlib.util
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment


# =========================================================================== #
# KONFIGURACJA
# =========================================================================== #
DATA_DIR = Path(r"D:\studia_main\7_inzynierka\GT_for_tracking\video_for_GT_10fps")
CAR_MODELS_DIR = Path(r"D:\studia_main\7_inzynierka\main_app\models\yolo_models\car_det_models")
PARK_MODELS_DIR = Path(r"D:\studia_main\7_inzynierka\main_app\models\yolo_models\park_det_models")
PARK_GT_GLOBS = ("*parkval_GT.zip", "*park_valid_GT.zip")
ZONES_GLOB = "*zones*.json"         # plik stref w katalogu sekwencji (z zone_editor.py)
ZONES_TAG = "strefy_z_pliku"        # nazwa wariantu obszarów "strefy" w wynikach

# --- detekcja pojazdów + ByteTrack ---
TRACKER = "ByteTrackTracker"
VEHICLE_DET_CONF = 0.01             # próg detektora w trybie f1 i próg liczenia detekcji do cache
APP_DET_CONF = 0.25                 # próg detektora w trybie app (jak APP_DET_CONF w eval_tracking.py)
VEHICLE_MODES = ("app", "f1")
VEHICLE_MODE_DIR = {"app": "ustawienia_aplikacji", "f1": "progi_f1"}
VEHICLE_IMGSZ = None                # None = jak w aplikacji (rozmiar z treningu); np. 1280
# Najlepsze F1 detektora pojazdów -> track_activation_threshold i high_conf_det_threshold
BEST_F1_CONF = {
    "26x": 0.14,
    "26m": 0.12,
    "v10_vehicle": 0.16,
}
# Wartości zapasowe dla modelu spoza BEST_F1_CONF
TRACK_ACTIVATION_THRESHOLD = 0.7
HIGH_CONF_DET_THRESHOLD = 0.6

# --- detekcja miejsc parkingowych ---
PARK_DET_CONF = 0.4                 # jak park_conf w aplikacji
PARK_IMGSZ = None                   # None = jak w aplikacji

# --- ewaluacja ---
MATCH_IOU = 0.5                     # dopasowanie decyzji walidatora do auta z GT
BOUNDARY_TOL_S = 2.0                # pomijany czas wokół zmiany statusu w GT [s]
STITCH_GAP = 3                      # max. przerwa [klatki] przy sklejaniu rozciętych śladów GT
STITCH_IOU = 0.5                    # min. IoU końca i początku sklejanych kawałków

# Statusy: klucz wewnętrzny, etykieta na wykresach, aliasy etykiet GT, status walidatora
CLASSES = ("ok", "bad", "moving")
CLASS_LABEL = {"ok": "poprawne", "bad": "niepoprawne", "moving": "w ruchu"}
GT_ALIASES = {
    # "wiele miejsc" = poprawne: walidator uznaje auto na kilku miejscach za poprawnie zaparkowane
    "ok": {"poprawne", "poprawneparkowanie", "legal", "ok",
           "wielemiejsc", "zajmujewielemiejsc", "multi", "multispot"},
    "bad": {"niepoprawne", "niepoprawneparkowanie", "illegal", "bad"},
    "moving": {"wruchu", "ruch", "moving"},
}
VIOLATION = ("bad",)                # wariant binarny "wykroczenie"

# Kolumny / wiersze macierzy: [statusy...] + "brak oceny" + "niewykryte"; wiersze: [statusy...] + FP
K = len(CLASSES)
ND = K                              # kolumna: auto dopasowane, ale walidator nie wydał oceny
FN = K + 1                          # kolumna: auto z GT niewykryte
ND_COL = "brak oceny"
FN_COL = "niewykryte"
FP_ROW = "brak auta w GT"
COL_LABELS = [CLASS_LABEL[c] for c in CLASSES] + [ND_COL, FN_COL]
ROW_LABELS = [CLASS_LABEL[c] for c in CLASSES] + [FP_ROW]

APP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = APP_ROOT / "evaluation" / "results_parking"
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".ts"}


# --------------------------------------------------------------------------- #
# Moduły
# --------------------------------------------------------------------------- #
def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_eval_module(explicit):
    here = Path(__file__).resolve().parent
    for p in ([explicit] if explicit else [here / "eval_trackers.py", here / "eval_tracking.py"]):
        if p and p.is_file():
            mod = load_module(p, "eval_trk")
            need = ("_read_gt_from_zip", "prepare_model", "detect_sequence", "run_tracker", "split_by_frame",
                    "box_iou", "load_tracking_module", "setup_style", "write_csv")
            missing = [f for f in need if not hasattr(mod, f)]
            if missing:
                sys.exit(f"[BŁĄD] {p.name} nie ma {missing} – zaktualizuj go do najnowszej wersji.")
            print(f"[MODUŁ] ewaluacja trackerów: {p}")
            return mod
    sys.exit("[BŁĄD] Brak eval_trackers.py / eval_tracking.py obok tego skryptu (albo --eval-module).")


# Styl wykresów: brane z eval_trackers, a gdy go tam nie ma – wartości zapasowe
STYLE_DEFAULTS = {
    "CMAP": "Blues",
    "SERIES": ["#2a6fdb", "#e8833a", "#2ca58d", "#8e5cd9", "#d6a21e", "#4bb3d3", "#9c6b4e", "#d64550"],
    "MUTED": "#9a9a9a",
    "INK": "#1f1f1f",
    "INK2": "#4a4a4a",
}


def ensure_style(E):
    """Uzupełnia w module eval_trackers brakujące stałe stylu (CMAP, SERIES, MUTED, INK, INK2)."""
    missing = [k for k in STYLE_DEFAULTS if not hasattr(E, k)]
    for k in missing:
        setattr(E, k, STYLE_DEFAULTS[k])
    series = list(getattr(E, "SERIES"))
    if len(series) < 8:                                  # wykresy używają kolorów do indeksu 7
        series += [c for c in STYLE_DEFAULTS["SERIES"] if c not in series]
        E.SERIES = series[:max(8, len(series))]
    if missing:
        print(f"[STYL] brak w {E.__name__}: {missing} – użyto wartości zapasowych")


def load_validator_module(explicit):
    if explicit:
        cands = [explicit]
    else:
        cands = [p for p in sorted(APP_ROOT.rglob("parking_validator.py"))
                 if "evaluation" not in p.parts and "site-packages" not in p.parts
                 and "class ParkingValidator" in p.read_text(encoding="utf-8", errors="ignore")]
    if not cands:
        sys.exit(f"[BŁĄD] Nie znaleziono parking_validator.py w {APP_ROOT} (--validator-py).")
    print(f"[MODUŁ] walidator: {cands[0]}")
    return load_module(cands[0], "app_parking_validator")


# --------------------------------------------------------------------------- #
# Dane
# --------------------------------------------------------------------------- #
def _norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[\s\-_]+", "", s.strip().lower())


def gt_class_of(name):
    n = _norm(name)
    for k, aliases in GT_ALIASES.items():
        if n in aliases:
            return k
    return None


class VideoSeq:
    """Minimalny odpowiednik Sequence z eval_trackers (tylko klatki wideo)."""

    def __init__(self, seq_dir: Path, fps_override=None):
        import cv2
        self.dir, self.name = seq_dir, seq_dir.name
        vids = sorted(p for p in seq_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)
        if not vids:
            raise FileNotFoundError(f"{seq_dir}: brak pliku wideo")
        if len(vids) > 1:
            print(f"[DATA] {self.name}: kilka plików wideo, używam {vids[0].name}")
        self.video = vids[0]
        self.images = None
        cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            raise IOError(f"Nie można otworzyć {self.video}")
        vfps = cap.get(cv2.CAP_PROP_FPS)
        self.shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        n = 0
        while cap.grab():                     # liczenie klatek dekodowaniem – pewna numeracja
            n += 1
        cap.release()
        self.n_frames = n
        fps = fps_override
        ini = seq_dir / "seqinfo.ini"
        if fps is None and ini.exists():
            m = re.search(r"frameRate\s*=\s*([\d.]+)", ini.read_text(encoding="utf-8"), re.I)
            fps = float(m.group(1)) if m else None
        self.fps = fps or (float(vfps) if vfps and vfps > 0 else 30.0)

    def frames(self):
        import cv2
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


def find_sequences(root: Path):
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        zips = {z for g in PARK_GT_GLOBS for z in d.glob(g) if z.is_file()}
        if zips:
            out.append((d, max(zips, key=lambda z: (z.stat().st_mtime, z.name))))
    return out


def read_park_gt(E, zip_path: Path, n_frames: int, fps: float):
    """
    Zwraca dict tablic (wiersz = auto w klatce):
      frame, id (oryginalne), sid (po sklejeniu), xyxy, cls (klucz z CLASSES albo None = ignorowane),
      scored (bool: oceniane = znany status i poza tolerancją zmiany statusu)
    """
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        found = E._read_gt_from_zip(z, zip_path.name)
    if found is None:
        sys.exit(f"[BŁĄD] {zip_path}: brak gt.txt / annotations.xml")
    text, names, origin = found
    if not names:
        sys.exit(f"[BŁĄD] {zip_path}: brak nazw etykiet (labels.txt) – nie wiadomo, który status jest który.")
    rows = []
    for ln in text.splitlines():
        v = [x for x in re.split(r"[,\s]+", ln.strip()) if x]
        if len(v) < 6:
            continue
        v = [float(x) for x in v[:9]] + [np.nan] * (9 - min(len(v), 9))
        rows.append(v)
    a = np.array(rows, float).reshape(-1, 9)
    frame, tid = a[:, 0].astype(int), a[:, 1].astype(int)
    xyxy = np.c_[a[:, 2], a[:, 3], a[:, 2] + a[:, 4], a[:, 3] + a[:, 5]]
    flag = np.where(np.isnan(a[:, 6]), 1, a[:, 6])
    cidx = np.where(np.isnan(a[:, 7]), -1, a[:, 7]).astype(int)
    label_names = [names[c - 1] if 1 <= c <= len(names) else f"<{c}>" for c in cidx]
    cls = np.array([gt_class_of(nm) if f != 0 else None for nm, f in zip(label_names, flag)], dtype=object)

    keep = (frame >= 1) & (frame <= n_frames)
    frame, tid, xyxy, cls = frame[keep], tid[keep], xyxy[keep], cls[keep]
    label_names = [n for n, k in zip(label_names, keep) if k]

    sid = stitch_tracks(frame, tid, xyxy)
    scored = mark_scored(frame, sid, cls, round(BOUNDARY_TOL_S * fps))

    ignored = {}
    for nm, c in zip(label_names, cls):
        if c is None:
            ignored[nm] = ignored.get(nm, 0) + 1
    counts = {CLASS_LABEL[k]: int(sum(1 for c in cls if c == k)) for k in CLASSES}
    print(f"[GT] {origin}: {len(frame)} boxów, {len(np.unique(tid))} śladów -> {len(np.unique(sid))} po sklejeniu; "
          f"statusy {counts}" + (f"; ignorowane etykiety {ignored}" if ignored else ""))
    if not any(c is not None for c in cls):
        print(f"[GT] UWAGA {zip_path.name}: żadna etykieta z {names} nie jest statusem parkowania")
    return {"frame": frame, "id": tid, "sid": sid, "xyxy": xyxy, "cls": cls, "scored": scored,
            "origin": origin, "counts": counts, "ignored_labels": ignored}


def stitch_tracks(frame, tid, xyxy):
    """Skleja ślady rozcięte przy zmianie etykiety (koniec w t, początek w t+1..t+STITCH_GAP, to samo miejsce)."""
    ids = np.unique(tid)
    first, last = {}, {}
    for i in ids:
        m = np.flatnonzero(tid == i)
        o = m[np.argsort(frame[m])]
        first[i] = (frame[o[0]], xyxy[o[0]])
        last[i] = (frame[o[-1]], xyxy[o[-1]])
    root = {i: i for i in ids}

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    used_pred = set()
    for i in sorted(ids, key=lambda k: first[k][0]):
        f0, b0 = first[i]
        best, best_iou = None, STITCH_IOU
        for j in ids:
            if j == i or j in used_pred:
                continue
            fl, bl = last[j]
            if 1 <= f0 - fl <= STITCH_GAP:
                iou = float(_iou1(bl, b0))
                if iou >= best_iou:
                    best, best_iou = j, iou
        if best is not None:
            used_pred.add(best)
            root[find(i)] = find(best)
    return np.array([find(i) for i in tid])


def mark_scored(frame, sid, cls, tol):
    scored = np.array([c is not None for c in cls], dtype=bool)
    for s in np.unique(sid):
        m = np.flatnonzero(sid == s)
        o = m[np.argsort(frame[m])]
        c = [cls[k] for k in o]
        f = frame[o]
        changes = [f[k] for k in range(1, len(o)) if c[k] != c[k - 1]]
        for fc in changes:
            scored[o[np.abs(f - fc) <= tol]] = False
    return scored


def _iou1(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def find_zones_file(seq_dir: Path, spec):
    """spec None/'auto' -> *zones*.json w katalogu sekwencji (najnowszy), inaczej podany plik."""
    if spec in (None, "auto"):
        cands = [p for p in seq_dir.glob(ZONES_GLOB) if p.is_file()]
        if len(cands) > 1:
            print(f"[STREFY] {seq_dir.name}: kilka plików stref, używam najnowszego")
        return max(cands, key=lambda p: (p.stat().st_mtime, p.name)) if cands else None
    p = Path(spec)
    return p if p.is_file() else None


def check_zones_file(V, path: Path):
    """
    Sprawdza plik stref przed ewaluacją. Zwraca (stan, opis):
      "ok"      – plik poprawny, opis = liczba stref,
      "empty"   – plik pusty albo bez żadnej strefy (0 bajtów, {}, {"zones": []}, [] ...),
      "invalid" – plik uszkodzony (zły JSON, wielokąt < 3 punktów itp.), opis = komunikat błędu.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return "invalid", str(exc)
    if not text.strip():
        return "empty", "plik jest pusty"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return "invalid", f"błędny JSON: {exc}"
    if data in ({}, []) or (isinstance(data, dict) and not data.get("zones") and not data.get("shapes")):
        return "empty", "plik nie zawiera żadnej strefy"
    try:
        n = V(fps=30.0).load_zones(path)        # ta sama walidacja co w aplikacji
    except Exception as exc:                     # noqa: BLE001 – każdy błąd = plik nieużywalny
        return "invalid", str(exc)
    return ("ok", f"stref: {n}") if n else ("empty", "plik nie zawiera żadnej strefy")


# --------------------------------------------------------------------------- #
# Detekcja miejsc (cache)
# --------------------------------------------------------------------------- #
def detect_parking(model, seq, cache_path: Path, no_cache: bool):
    if cache_path.exists() and not no_cache:
        z = np.load(cache_path)
        if int(z["n_frames"]) == seq.n_frames:
            print(f"[MIEJSCA] {seq.name}: z cache ({cache_path.name})")
            return z["frame"], z["xyxy"]
    fr, bx = [], []
    kw = dict(conf=PARK_DET_CONF, verbose=False)
    if PARK_IMGSZ:
        kw["imgsz"] = PARK_IMGSZ
    t0 = time.perf_counter()
    for fno, img in seq.frames():
        r = model(img, **kw)[0]
        n = len(r.boxes)
        if n:
            fr.append(np.full(n, fno))
            bx.append(r.boxes.xyxy.cpu().numpy().astype(np.float32))
        if fno % 50 == 0:
            print(f"\r[MIEJSCA] {seq.name}: {fno}/{seq.n_frames}", end="", flush=True)
    print(f"\r[MIEJSCA] {seq.name}: gotowe ({time.perf_counter() - t0:.0f} s)        ")
    fr = np.concatenate(fr) if fr else np.zeros(0, int)
    bx = np.concatenate(bx) if bx else np.zeros((0, 4), np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, frame=fr, xyxy=bx, n_frames=seq.n_frames)
    return fr, bx


# --------------------------------------------------------------------------- #
# Walidator + liczenie macierzy
# --------------------------------------------------------------------------- #
STATUS_MAP = None    # status walidatora -> klucz z CLASSES albo None (brak oceny)
REASON_LABEL = None  # status walidatora bez oceny -> opis powodu


def build_status_maps(V):
    status_map = {V.STATUS_OK: "ok", V.STATUS_BAD: "bad", V.STATUS_MOVING: "moving"}
    reasons = {}
    if hasattr(V, "STATUS_NEW"):
        reasons[V.STATUS_NEW] = "nowe wykrycie (za krótka historia ruchu)"
    if hasattr(V, "STATUS_UNKNOWN"):
        reasons[V.STATUS_UNKNOWN] = "nieokreślone (brak ID ze śledzenia)"
    # ewentualne inne statusy bez oceny (np. "brak obszarów parkowania") – opis = sam status
    for attr in dir(V):
        if attr.startswith("STATUS_"):
            s = getattr(V, attr)
            if isinstance(s, str) and s not in status_map and s not in reasons:
                reasons[s] = s
    return status_map, reasons


def reason_of(status):
    return REASON_LABEL.get(status, f"inny status: {status}")


def new_matrix():
    return np.zeros((K + 1, K + 2), dtype=np.int64)   # wiersze +FP_ROW, kolumny +ND_COL +FN_COL


def run_validator(V, sv, seq_name, seq_n, fps, veh_by_frame, park_by_frame, gt_by_frame, M, extra,
                  nodec, veh_log, zones_file=None, frame_shape=None):
    """
    veh_by_frame[f]  = (ids, xyxy) pojazdów podawanych walidatorowi
    park_by_frame[f] = (xyxy,) miejsc (None, gdy obszary pochodzą ze stref z pliku)
    gt_by_frame[f]   = (xyxy, cls_idx (-1 = ignorowane), scored, sid)
    nodec[(wiersz, powód)] – liczba przypadków bez oceny (auto × klatka)
    veh_log[(sekwencja, sid)] – pierwsze dopasowanie i pierwsza ocena auta z GT
    """
    val = V(fps=fps)
    if zones_file is not None:
        val.load_zones(zones_file)
    empty = np.zeros((0, 4), np.float32)
    for f in range(1, seq_n + 1):
        ids, vb = veh_by_frame[f]
        pb = park_by_frame[f][0] if park_by_frame is not None else empty
        cars = sv.Detections(xyxy=np.asarray(vb, np.float32).reshape(-1, 4),
                             confidence=np.ones(len(ids), np.float32),
                             class_id=np.zeros(len(ids), int),
                             tracker_id=np.asarray(ids, int))
        spots = sv.Detections(xyxy=np.asarray(pb, np.float32).reshape(-1, 4),
                              confidence=np.ones(len(pb), np.float32),
                              class_id=np.zeros(len(pb), int))
        res = val.classify(cars, spots, True, frame_shape)
        status = [r.status for r in res]
        pred = [STATUS_MAP.get(s) for s in status]               # None = brak oceny
        g_box, g_cls, g_sc, g_sid = gt_by_frame[f]

        iou = _box_iou(vb, g_box)
        pairs = []
        if iou.size:
            r, c = linear_sum_assignment(-iou)
            pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= MATCH_IOU]
        mp = {i for i, _ in pairs}
        mg = {j for _, j in pairs}
        for i, j in pairs:
            if g_cls[j] >= 0:                                     # auto z nadanym statusem w GT
                key = (seq_name, int(g_sid[j]))
                log = veh_log.get(key)
                if log is None:
                    log = veh_log[key] = {"seq": seq_name, "sid": int(g_sid[j]), "fps": fps,
                                          "gt_status": CLASS_LABEL[CLASSES[g_cls[j]]],
                                          "first_seen": f, "first_decided": None,
                                          "n_matched": 0, "n_no_decision": 0}
                log["n_matched"] += 1
                if pred[i] is None:
                    log["n_no_decision"] += 1
                elif log["first_decided"] is None:
                    log["first_decided"] = f
            if not g_sc[j]:
                extra["skipped_gt_ignored_or_boundary"] += 1
                continue
            if pred[i] is None:
                M[g_cls[j], ND] += 1
                nodec[(CLASS_LABEL[CLASSES[g_cls[j]]], reason_of(status[i]))] += 1
                continue
            M[g_cls[j], CLASSES.index(pred[i])] += 1
        for j in range(len(g_box)):
            if j not in mg and g_sc[j]:
                M[g_cls[j], FN] += 1                              # niewykryte
        for i in range(len(vb)):
            if i in mp:
                continue
            if pred[i] is None:
                M[K, ND] += 1                                     # auto spoza GT, bez oceny
                nodec[(FP_ROW, reason_of(status[i]))] += 1
            else:
                M[K, CLASSES.index(pred[i])] += 1                 # auto spoza GT z oceną


def _box_iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    ar = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)
    return inter / np.maximum(ar(a)[:, None] + ar(b)[None, :] - inter, 1e-9)


def metrics_from_matrix(M):
    out = {}
    f1s, recs = [], []
    for k, c in enumerate(CLASSES):
        tp = M[k, k]
        fp = M[:, k].sum() - tp
        fn = M[k, :].sum() - tp                  # w tym "brak oceny" i "niewykryte"
        support = int(M[k, :].sum())
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * p * r / (p + r) if (np.isfinite(p) and np.isfinite(r) and p + r > 0) else (0.0 if support or tp + fp else np.nan)
        lab = CLASS_LABEL[c]
        out[f"P_{lab}"], out[f"R_{lab}"], out[f"F1_{lab}"], out[f"n_{lab}"] = p, r, f1, support
        out[f"no_decision_{lab}"] = float(M[k, ND] / support) if support else np.nan
        if support or (tp + fp):
            f1s.append(f1 if np.isfinite(f1) else 0.0)
        if support:
            recs.append(r)
    out["macro_F1"] = float(np.mean(f1s)) if f1s else np.nan
    out["balanced_acc"] = float(np.mean(recs)) if recs else np.nan
    dec = M[:K, :K].sum()
    out["acc_decided"] = float(np.trace(M[:K, :K]) / dec) if dec else np.nan
    gt_total = M[:K, :].sum()
    n_nd, n_miss = int(M[:K, ND].sum()), int(M[:K, FN].sum())
    out["decision_coverage"] = float(dec / gt_total) if gt_total else np.nan
    out["no_decision_rate"] = float(n_nd / gt_total) if gt_total else np.nan
    detected = gt_total - n_miss
    out["no_decision_rate_detected"] = float(n_nd / detected) if detected else np.nan
    out["n_gt"], out["n_no_decision"], out["n_missed"] = int(gt_total), n_nd, n_miss
    out["n_false_cars"] = int(M[K, :ND + 1].sum())
    vi = [CLASSES.index(c) for c in VIOLATION]
    nv = [k for k in range(K + 1) if k not in vi]                 # wiersze: nie-wykroczenie + FP_ROW
    tp = M[np.ix_(vi, vi)].sum()
    fp = M[np.ix_(nv, vi)].sum()
    fn = M[np.ix_(vi, [k for k in range(K + 2) if k not in vi])].sum()
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    out["P_wykroczenie"], out["R_wykroczenie"] = p, r
    has_v = (tp + fn) > 0 or (tp + fp) > 0
    out["F1_wykroczenie"] = (2 * p * r / (p + r) if np.isfinite(p) and np.isfinite(r) and p + r > 0
                             else (0.0 if has_v else np.nan))
    dec_v = M[np.ix_(vi, range(K))].sum()                         # recall tylko wśród ocenionych
    out["R_wykroczenie_ocenione"] = float(tp / dec_v) if dec_v else np.nan
    return out


def first_decision_stats(logs):
    """Czas od pierwszego dopasowania auta z GT do pierwszej oceny walidatora [s]."""
    delays = np.array([(g["first_decided"] - g["first_seen"]) / g["fps"]
                       for g in logs if g["first_decided"] is not None], float)
    never = [g for g in logs if g["first_decided"] is None]
    q = lambda fn: float(fn(delays)) if delays.size else np.nan
    return {"n_vehicles": len(logs), "n_never_decided": len(never),
            "never_decided_rate": len(never) / len(logs) if logs else np.nan,
            "never_decided_max_seen_s": float(max(g["n_matched"] / g["fps"] for g in never)) if never else np.nan,
            "delay_s_median": q(np.median), "delay_s_mean": q(np.mean),
            "delay_s_p90": q(lambda x: np.percentile(x, 90)), "delay_s_max": q(np.max)}


# --------------------------------------------------------------------------- #
# Wykresy
# --------------------------------------------------------------------------- #
def _fmt(v, nd=3):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def plot_confusion(E, M, title, path):
    rs = M.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        Mn = np.where(rs > 0, M / rs, 0.0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, data, sub, fmt in ((axes[0], M, "liczności (auto × klatka)", lambda v: f"{int(v)}"),
                               (axes[1], Mn, "udział w wierszu (status w GT)", lambda v: f"{v:.0%}")):
        vmax = data[:K, :].max() if data[:K, :].max() > 0 else 1
        ax.imshow(np.minimum(data, vmax), cmap=E.CMAP, vmin=0, vmax=vmax)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(range(len(COL_LABELS)), COL_LABELS, rotation=20, ha="right")
        ax.set_yticks(range(len(ROW_LABELS)), ROW_LABELS)
        ax.tick_params(length=0)
        ax.set_xlabel("decyzja walidatora")
        ax.set_ylabel("status w GT")
        ax.set_title(sub, fontsize=10, color=E.INK2)
        ax.axhline(K - 0.5, color="white", lw=3)
        ax.axvline(K - 0.5, color="white", lw=3)
        for i in range(len(ROW_LABELS)):
            for j in range(len(COL_LABELS)):
                if i == K and j == FN:
                    ax.text(j, i, "–", ha="center", va="center", color=E.MUTED)
                    continue
                v = data[i, j]
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=10,
                        color="white" if min(v, vmax) > 0.55 * vmax else E.INK,
                        fontweight="bold" if i == j and i < K else "normal")
    fig.suptitle(title, x=0.01, ha="left", color=E.INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mistakes_list(M):
    """Lista (opis, liczba, udział w wierszu GT, rodzaj) dla wszystkich komórek poza przekątną."""
    rows = M.sum(axis=1)
    out = []
    for i in range(K + 1):
        for j in range(K + 2):
            if i == j or (i == K and j == FN) or M[i, j] == 0:
                continue
            if j == ND:
                kind = "brak oceny (fałszywe auto)" if i == K else "brak oceny"
            elif i == K:
                kind = "fałszywe auto (detekcja)"
            elif j == FN:
                kind = "niewykryte auto (detekcja)"
            elif CLASSES[j] in VIOLATION and CLASSES[i] not in VIOLATION:
                kind = "fałszywe wykroczenie"
            elif CLASSES[i] in VIOLATION and CLASSES[j] not in VIOLATION:
                kind = "przeoczone wykroczenie"
            else:
                kind = "inna pomyłka statusu"
            out.append((f"{ROW_LABELS[i]} → {COL_LABELS[j]}", int(M[i, j]),
                        float(M[i, j] / rows[i]) if rows[i] else np.nan, kind))
    return sorted(out, key=lambda t: -t[1])


def _barh(E, items, colors, title, path, xlabel="liczba (auto × klatka)", empty="brak"):
    fig, ax = plt.subplots(figsize=(10, 0.9 + 0.42 * max(len(items), 1)))
    if not items:
        ax.text(0.5, 0.5, empty, ha="center", va="center", transform=ax.transAxes, color=E.MUTED)
        ax.axis("off")
    else:
        y = np.arange(len(items))
        ax.barh(y, [t[1] for t in items], color=[colors[t[3]] for t in items])
        for yi, t in zip(y, items):
            share = "" if not np.isfinite(t[2]) else f"  ({t[2]:.1%} wiersza GT)"
            ax.text(t[1], yi, f" {t[1]}{share}", va="center", fontsize=8.5, color=E.INK2)
        ax.set_yticks(y, [t[0] for t in items])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(t[1] for t in items) * 1.4)
        used = []
        for t in items:
            if t[3] not in used:
                used.append(t[3])
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in used]
        ax.legend(handles, used, loc="lower right", fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_mistakes(E, M, title, path, top=18):
    colors = {"fałszywe wykroczenie": E.SERIES[7], "przeoczone wykroczenie": E.SERIES[1],
              "inna pomyłka statusu": E.SERIES[0], "brak oceny": E.SERIES[3],
              "brak oceny (fałszywe auto)": E.SERIES[4],
              "niewykryte auto (detekcja)": E.MUTED, "fałszywe auto (detekcja)": "#c3c2b7"}
    _barh(E, mistakes_list(M)[:top], colors, title, path, empty="brak przekłamań")


def nodec_list(nodec, M):
    """Lista (opis, liczba, udział w wierszu GT, powód) – kiedy walidator nie wydał oceny."""
    rows = dict(zip(ROW_LABELS, M.sum(axis=1)))
    out = [(f"{row}: {reason}", int(n), float(n / rows[row]) if rows.get(row) else np.nan, reason)
           for (row, reason), n in nodec.items() if n]
    return sorted(out, key=lambda t: -t[1])


def plot_no_decision(E, nodec, M, fd, title, path):
    items = nodec_list(nodec, M)
    reasons = sorted({t[3] for t in items})
    colors = {r: E.SERIES[k % len(E.SERIES)] for k, r in enumerate(reasons)}
    sub = (f"\nauta z GT: {fd['n_vehicles']}, bez żadnej oceny: {fd['n_never_decided']}; "
           f"czas do 1. oceny: mediana {_fmt(fd['delay_s_median'], 1)} s, p90 {_fmt(fd['delay_s_p90'], 1)} s")
    _barh(E, items, colors, title + sub, path, empty="walidator ocenił wszystkie dopasowane auta")


def plot_class_metrics(E, m, title, path):
    labs = [CLASS_LABEL[c] for c in CLASSES] + ["wykroczenie\n(binarnie, z FP/FN)"]
    keys = [CLASS_LABEL[c] for c in CLASSES] + ["wykroczenie"]
    x = np.arange(len(labs))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for k, (name, col) in enumerate((("P", E.SERIES[0]), ("R", E.SERIES[1]), ("F1", E.SERIES[2]))):
        vals = [m.get(f"{name}_{key}", np.nan) for key in keys]
        bars = ax.bar(x + (k - 1) * w, np.nan_to_num(vals), w * 0.95, color=col,
                      label={"P": "precision", "R": "recall", "F1": "F1"}[name])
        for b, v in zip(bars, vals):
            ax.annotate(_fmt(v, 2), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7.5, color=E.INK2)
    ax.set_xticks(x, labs)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=3)
    ax.set_title(title + f" – macro-F1 = {_fmt(m['macro_F1'])}, brak oceny {_fmt(m['no_decision_rate'] * 100, 1)}%")
    fig.savefig(path)
    plt.close(fig)


def plot_compare(E, results, key, title, path):
    vrows = sorted({r["vehicles"] for r in results}, key=lambda v: (v != "GT", v))
    pcols = sorted({r["spots"] for r in results}, key=lambda a: (a == ZONES_TAG, a))
    M = np.full((len(vrows), len(pcols)), np.nan)
    for r in results:
        M[vrows.index(r["vehicles"]), pcols.index(r["spots"])] = r["metrics"][key]
    fig, ax = plt.subplots(figsize=(2.8 + 2.4 * len(pcols), 1.3 + 0.6 * len(vrows)))
    ax.imshow(np.nan_to_num(M), cmap=E.CMAP, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(range(len(pcols)), pcols, rotation=15, ha="right")
    ax.set_yticks(range(len(vrows)), ["ślady GT" if v == "GT" else v for v in vrows])
    ax.tick_params(length=0)
    ax.set_xlabel("obszary parkowania")
    ax.set_ylabel("pojazdy")
    for i in range(len(vrows)):
        for j in range(len(pcols)):
            ax.text(j, i, _fmt(M[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if np.isfinite(M[i, j]) and M[i, j] > 0.55 else E.INK)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def best_f1_for(stem, from_json=None, E=None):
    """Próg najlepszego F1 detektora: jak w eval_tracking (best_f1_conf.json), potem BEST_F1_CONF tutaj."""
    if E is not None and hasattr(E, "best_f1_for"):
        try:
            key, val = E.best_f1_for(stem, from_json or {})
            if val is not None:
                return key, float(val)
        except TypeError:                            # starsza wersja eval_tracking (inny podpis)
            pass
    s = _norm(stem)
    for key, val in BEST_F1_CONF.items():
        if _norm(key) in s:
            return key, float(val)
    return None, None


def parse_args():
    ap = argparse.ArgumentParser(description="Ewaluacja walidatora parkowania (macierz pomyłek, brak oceny).")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--car-models", nargs="+", default=None,
                    help="nazwy / ścieżki modeli pojazdów (domyślnie wszystkie z car_det_models)")
    ap.add_argument("--park-models", nargs="+", default=None,
                    help="nazwy / ścieżki modeli miejsc (domyślnie wszystkie z park_det_models)")
    ap.add_argument("--zones", default="auto",
                    help=f"pliki stref dla przebiegu na strefach: 'auto' ({ZONES_GLOB} w katalogu każdej "
                         "sekwencji, domyślnie) albo ścieżka do jednego pliku dla wszystkich sekwencji")
    ap.add_argument("--empty-zones", choices=("skip", "no-parking"), default="skip",
                    help="pusty plik stref: 'skip' – pomiń sekwencję w przebiegu na strefach (domyślnie), "
                         "'no-parking' – licz jako nagranie bez miejsc, na którym wolno parkować "
                         "(każde stojące auto = niepoprawne parkowanie)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-zones", action="store_true", help="bez przebiegu na strefach z pliku")
    g.add_argument("--zones-only", action="store_true", help="tylko strefy z pliku, bez modeli miejsc")
    ap.add_argument("--car-models-dir", type=Path, default=CAR_MODELS_DIR)
    ap.add_argument("--park-models-dir", type=Path, default=PARK_MODELS_DIR)
    ap.add_argument("--no-gt-vehicles", action="store_true", help="pomiń wariant z pojazdami z GT")
    ap.add_argument("--no-det-vehicles", action="store_true", help="pomiń wariant z detektorem pojazdów")
    ap.add_argument("--imgsz", type=int, default=VEHICLE_IMGSZ, help="rozmiar wejścia detektora pojazdów")
    ap.add_argument("--vehicle-mode", choices=VEHICLE_MODES, default="app",
                    help="progi detektora pojazdów i ByteTracka: app = ustawienia aplikacji (0,25 + progi "
                         "z tracking.py, domyślnie), f1 = detekcje od 0,01 i progi trackera z najlepszego F1")
    ap.add_argument("--app-det-conf", type=float, default=APP_DET_CONF,
                    help=f"próg detektora pojazdów w trybie app (domyślnie {APP_DET_CONF})")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--eval-module", type=Path, default=None)
    ap.add_argument("--validator-py", type=Path, default=None)
    ap.add_argument("--tracking-py", type=Path, default=None)
    return ap.parse_args()


def models_dir(path: Path, rel: str) -> Path:
    """Podany katalog albo – gdy nie istnieje – ten sam układ względem main_app."""
    if path.is_dir():
        return path
    alt = APP_ROOT / rel
    return alt if alt.is_dir() else path


def resolve_models(spec, folder: Path, what, required=True):
    if spec:
        out = []
        for s in spec:
            p = Path(s)
            p = p if p.is_file() else folder / s
            if not p.is_file():
                sys.exit(f"[BŁĄD] Brak modelu {what}: {s}")
            out.append(p)
        return out
    out = sorted(folder.glob("*.pt")) if folder.is_dir() else []
    if not out:
        if required:
            sys.exit(f"[BŁĄD] Brak modeli {what} w {folder}")
        print(f"[UWAGA] Brak modeli {what} w {folder}")
    return out


def main():
    global STATUS_MAP, REASON_LABEL
    args = parse_args()
    E = load_eval_module(args.eval_module)
    ensure_style(E)
    import supervision as sv
    from ultralytics import YOLO
    V = load_validator_module(args.validator_py).ParkingValidator
    STATUS_MAP, REASON_LABEL = build_status_maps(V)

    seqs_found = find_sequences(args.data)
    if not seqs_found:
        sys.exit(f"[BŁĄD] Brak katalogów z {' / '.join(PARK_GT_GLOBS)} w {args.data}")
    print(f"[DATA] {len(seqs_found)} sekwencji z GT parkowania: {[d.name for d, _ in seqs_found]}")

    # --- obszary parkowania: modele miejsc + przebieg na strefach z plików ---
    zones_by_seq = {}                    # sekwencja -> plik stref (None = pusty plik, tryb no-parking)
    zones_skipped = {}                   # sekwencja -> powód pominięcia w przebiegu na strefach
    if not args.no_zones:
        if not hasattr(V, "load_zones"):
            sys.exit("[BŁĄD] Ten parking_validator.py nie obsługuje stref z pliku (brak load_zones).")
        for d, _ in seqs_found:
            zf = find_zones_file(d, args.zones)
            if zf is None:
                print(f"[STREFY] {d.name}: brak pliku stref – sekwencja pominięta w przebiegu na strefach")
                zones_skipped[d.name] = "brak pliku stref"
                continue
            state, info = check_zones_file(V, zf)
            if state == "ok":
                zones_by_seq[d.name] = zf
                print(f"[STREFY] {d.name}: {zf.name} ({info})")
            elif state == "empty" and args.empty_zones == "no-parking":
                zones_by_seq[d.name] = None                # brak obszarów: każde stojące auto = niepoprawne
                print(f"[STREFY] {d.name}: {zf.name} jest pusty ({info}) – liczę jako nagranie bez miejsc "
                      f"parkingowych (--empty-zones no-parking)")
            else:
                why = f"pusty plik stref ({info})" if state == "empty" else f"uszkodzony plik stref: {info}"
                zones_skipped[d.name] = f"{zf.name}: {why}"
                print(f"[STREFY] UWAGA {d.name}: {zf.name} – {why} – sekwencja pominięta w przebiegu na strefach"
                      + (" (użyj --empty-zones no-parking, jeśli na nagraniu nie ma miejsc parkingowych)"
                         if state == "empty" else ""))
        if args.zones_only and not zones_by_seq:
            sys.exit("[BŁĄD] --zones-only, ale żadna sekwencja nie ma poprawnego pliku stref.")
    park_models = []
    if not args.zones_only:
        park_dir = models_dir(args.park_models_dir, "models/yolo_models/park_det_models")
        park_models = resolve_models(args.park_models, park_dir, "miejsc", required=not zones_by_seq)
    area_sources = [("model", pm.stem) for pm in park_models] + ([("zones", ZONES_TAG)] if zones_by_seq else [])
    if not area_sources:
        sys.exit("[BŁĄD] Brak źródła obszarów parkowania (modele miejsc ani strefy z plików).")

    car_dir = models_dir(args.car_models_dir, "models/yolo_models/car_det_models")
    car_models = [] if args.no_det_vehicles else resolve_models(args.car_models, car_dir, "pojazdów")
    vehicle_sources = ([] if args.no_gt_vehicles else ["GT"]) + car_models
    print(f"[MODELE] pojazdy: {['GT' if v == 'GT' else v.name for v in vehicle_sources]}; "
          f"obszary parkowania: {[a for _, a in area_sources]}"
          + (f" (strefy: {len(zones_by_seq)}/{len(seqs_found)} sekw.)" if zones_by_seq else ""))
    cache_dir = args.out / "_det_cache"

    # --- sekwencje i GT (raz) ---
    seqs = []
    for d, zp in seqs_found:
        vs = VideoSeq(d, args.fps)
        gt = read_park_gt(E, zp, vs.n_frames, vs.fps)
        cls_idx = np.array([CLASSES.index(c) if c is not None else -1 for c in gt["cls"]], int)
        gt_by_frame = E.split_by_frame(gt["frame"], gt["xyxy"], cls_idx, gt["scored"], gt["sid"],
                                       n_frames=vs.n_frames)
        gt_veh = E.split_by_frame(gt["frame"], gt["sid"], gt["xyxy"], n_frames=vs.n_frames)
        seqs.append(dict(seq=vs, gt=gt, gt_by_frame=gt_by_frame, gt_veh=gt_veh, zip=zp))
        print(f"[SEKWENCJA] {vs.name}: {vs.n_frames} klatek, {vs.fps:g} fps, {vs.shape[1]}x{vs.shape[0]}")

    # --- miejsca: detekcja raz na model i sekwencję ---
    park_by = {}
    for pm in park_models:
        model = YOLO(str(pm))
        for s in seqs:
            cname = (f"{s['seq'].name}__park_{pm.stem}_conf{PARK_DET_CONF:g}"
                     + (f"_img{PARK_IMGSZ}" if PARK_IMGSZ else "") + ".npz")
            fr, bx = detect_parking(model, s["seq"], cache_dir / cname, args.no_cache)
            park_by[(pm.stem, s["seq"].name)] = E.split_by_frame(fr, bx, n_frames=s["seq"].n_frames)
        del model

    # --- pojazdy: GT albo detektor + ByteTrack ---
    tracking_mod = E.load_tracking_module(args.tracking_py) if car_models else None
    from_json = {}
    if car_models and hasattr(E, "load_best_f1_json") and hasattr(E, "BEST_F1_JSON"):
        from_json = E.load_best_f1_json(E.BEST_F1_JSON)   # te same progi co ewaluacja śledzenia
    results = []
    for vsrc in vehicle_sources:
        vname = "GT" if vsrc == "GT" else f"{vsrc.stem}_{VEHICLE_MODE_DIR[args.vehicle_mode]}"
        veh_by = {}
        thr_info = None
        if vsrc == "GT":
            for s in seqs:
                veh_by[s["seq"].name] = s["gt_veh"]
        else:
            # cache_conf: próg, z jakim eval_tracking liczy detekcje do cache (ten sam plik cache)
            margs = SimpleNamespace(det_conf=VEHICLE_DET_CONF, cache_conf=VEHICLE_DET_CONF, imgsz=args.imgsz,
                                    device=args.device, no_cache=args.no_cache, pedestrians=False)
            model, class_names, trk_groups, classes, det_tag = E.prepare_model(margs, vsrc, ["vehicle"])
            tracking = tracking_mod.Tracking_algorithms()
            if args.vehicle_mode == "f1":
                key, f1 = best_f1_for(vsrc.stem, from_json, E)
                act, high = (f1, f1) if f1 is not None else (TRACK_ACTIVATION_THRESHOLD, HIGH_CONF_DET_THRESHOLD)
                det_conf = VEHICLE_DET_CONF
                if not tracking.update_config(TRACKER, {"track_activation_threshold": act,
                                                        "high_conf_det_threshold": high}):
                    sys.exit(f"[BŁĄD] {TRACKER} odrzucił progi")
                src = (f"best F1 '{key}' = {f1:g}" if f1 is not None else "brak progu F1 – wartości zapasowe")
            else:                                          # ustawienia aplikacji: progi z tracking.py
                key, det_conf = None, args.app_det_conf
                cfg = tracking.get_config(tracking.trackers(TRACKER))
                act, high = cfg.get("track_activation_threshold"), cfg.get("high_conf_det_threshold")
                src = "ustawienia aplikacji (progi trackera z tracking.py)"
            thr_info = {"mode": args.vehicle_mode, "best_f1_key": key, "vehicle_det_conf": det_conf,
                        "track_activation_threshold": act, "high_conf_det_threshold": high}
            print(f"[PROGI] {vsrc.name}: {src} -> detekcje od {det_conf:g}, "
                  f"track_activation_threshold = {act}, high_conf_det_threshold = {high}")
            for s in seqs:
                sq = s["seq"]
                det = E.detect_sequence(model, sq, classes, margs, cache_dir / f"{sq.name}__veh_{det_tag}.npz")
                if len(det[0]) and det[0].max() > sq.n_frames:
                    print(f"[DETEKCJA] {sq.name}: cache nie pasuje do wideo – liczę od nowa")
                    margs.no_cache = True
                    det = E.detect_sequence(model, sq, classes, margs, cache_dir / f"{sq.name}__veh_{det_tag}.npz")
                    margs.no_cache = args.no_cache
                keep = det[2] >= det_conf - 1e-9                  # odcięcie progiem detektora trybu
                det = tuple(a[keep] for a in det)
                dbf = E.split_by_frame(det[0], det[1], det[2], det[3], n_frames=sq.n_frames)
                trk = E.run_tracker(tracking, TRACKER, sq, dbf, class_names, sq.fps, sv)
                vm = np.array([trk_groups.get(int(c)) == "vehicle" for c in trk["cls"]], dtype=bool)
                veh_by[sq.name] = E.split_by_frame(trk["frame"][vm], trk["id"][vm], trk["xyxy"][vm],
                                                   n_frames=sq.n_frames)
                print(f"[TRACKING] {sq.name} / {vname}: {len(np.unique(trk['id'][vm]))} śladów")
            del model

        for kind, area in area_sources:
            name = f"{vname}__{area}"
            used = seqs if kind == "model" else [s for s in seqs if s["seq"].name in zones_by_seq]
            M_all = new_matrix()
            per_seq = {}
            extra = defaultdict(int)
            nodec = defaultdict(int)
            veh_log = {}
            t0 = time.perf_counter()
            for s in used:
                sq = s["seq"]
                M = new_matrix()
                if kind == "zones":
                    run_validator(V, sv, sq.name, sq.n_frames, sq.fps, veh_by[sq.name], None, s["gt_by_frame"],
                                  M, extra, nodec, veh_log, zones_file=zones_by_seq[sq.name], frame_shape=sq.shape)
                else:
                    run_validator(V, sv, sq.name, sq.n_frames, sq.fps, veh_by[sq.name], park_by[(area, sq.name)],
                                  s["gt_by_frame"], M, extra, nodec, veh_log, frame_shape=sq.shape)
                per_seq[sq.name] = M
                M_all += M
            logs = list(veh_log.values())
            res = dict(name=name, vehicles=vname, spots=area, kind=kind, M=M_all, per_seq=per_seq,
                       metrics=metrics_from_matrix(M_all), extra=dict(extra), nodec=dict(nodec),
                       veh_log=logs, first_decision=first_decision_stats(logs),
                       first_decision_per_seq={sq: first_decision_stats([g for g in logs if g["seq"] == sq])
                                               for sq in per_seq},
                       thresholds=thr_info, seq_names=[s["seq"].name for s in used],
                       zones={s["seq"].name: (str(zones_by_seq[s["seq"].name]) if zones_by_seq[s["seq"].name]
                                              else "pusty plik stref – brak obszarów parkowania")
                              for s in used} if kind == "zones" else None,
                       zones_skipped=dict(zones_skipped) if kind == "zones" else None)
            results.append(res)
            m, fd = res["metrics"], res["first_decision"]
            print(f"[WALIDATOR] {name} ({len(used)} sekw.): macro-F1 {_fmt(m['macro_F1'])}, "
                  f"F1 niepoprawne {_fmt(m['F1_niepoprawne'])}, F1 wykroczenie {_fmt(m['F1_wykroczenie'])}, "
                  f"pokrycie {_fmt(m['decision_coverage'])}, brak oceny {_fmt(m['no_decision_rate'])} "
                  f"(auta bez żadnej oceny {fd['n_never_decided']}/{fd['n_vehicles']}, "
                  f"mediana do 1. oceny {_fmt(fd['delay_s_median'], 1)} s) ({time.perf_counter() - t0:.0f} s)")
            for t in nodec_list(nodec, M_all):
                print(f"             brak oceny – {t[0]}: {t[1]}"
                      + (f" ({t[2]:.1%} wiersza)" if np.isfinite(t[2]) else ""))
            save_result(E, res, args.out)

    if len(results) > 1:
        save_comparison(E, results, args.out)
    print(f"\n[WYNIKI] zapisano w {args.out}")


def save_result(E, res, out_root):
    E.setup_style()
    out = out_root / res["name"]
    out.mkdir(parents=True, exist_ok=True)
    M = res["M"]
    veh = "ślady GT" if res["vehicles"] == "GT" else f"{res['vehicles']} + ByteTrack"
    area = "strefy z pliku (zone_editor)" if res["kind"] == "zones" else f"miejsca: {res['spots']}"
    sub = f"pojazdy: {veh}, {area}, {len(res['seq_names'])} sekw."
    plot_confusion(E, M, f"Macierz pomyłek walidatora parkowania – {sub}", out / "confusion_matrix.png")
    plot_mistakes(E, M, f"Przekłamania walidatora (GT → decyzja) – {sub}", out / "mistakes.png")
    plot_no_decision(E, res["nodec"], M, res["first_decision"],
                     f"Kiedy walidator nie wydał oceny (status w GT: powód) – {sub}", out / "no_decision.png")
    plot_class_metrics(E, res["metrics"], "Precision / recall / F1 statusów", out / "class_metrics.png")

    with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["GT \\ walidator"] + COL_LABELS)
        for lab, r in zip(ROW_LABELS, M):
            w.writerow([lab] + r.tolist())
    with open(out / "mistakes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["przeklamanie", "liczba", "udzial_w_wierszu_GT", "rodzaj"])
        for t in mistakes_list(M):
            w.writerow([t[0], t[1], f"{t[2]:.4f}" if np.isfinite(t[2]) else "", t[3]])
    with open(out / "no_decision.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["status_GT", "powod", "liczba", "udzial_w_wierszu_GT"])
        for (row, reason), n in sorted(res["nodec"].items(), key=lambda kv: -kv[1]):
            tot = M[ROW_LABELS.index(row)].sum()
            w.writerow([row, reason, n, f"{n / tot:.4f}" if tot else ""])
    with open(out / "first_decision.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["sekwencja", "id_GT", "status_GT_na_poczatku", "pierwsze_dopasowanie_klatka",
                    "pierwsza_ocena_klatka", "czas_do_oceny_s", "klatki_dopasowane", "klatki_bez_oceny"])
        for g in sorted(res["veh_log"], key=lambda g: (g["seq"], g["first_seen"])):
            fdk = g["first_decided"]
            w.writerow([g["seq"], g["sid"], g["gt_status"], g["first_seen"], "" if fdk is None else fdk,
                        "" if fdk is None else f"{(fdk - g['first_seen']) / g['fps']:.2f}",
                        g["n_matched"], g["n_no_decision"]])

    rows = [{"sequence": "COMBINED", **res["metrics"], **res["first_decision"]}]
    for sname, Ms in res["per_seq"].items():
        rows.append({"sequence": sname, **metrics_from_matrix(Ms), **res["first_decision_per_seq"][sname]})
    E.write_csv(rows, out / "metrics.csv")

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "vehicles": res["vehicles"],
            "areas": "zones" if res["kind"] == "zones" else "model",
            "spots_model": None if res["kind"] == "zones" else res["spots"],
            "zones_files": res.get("zones"),
            "zones_skipped_sequences": res.get("zones_skipped"),
            "tracker": None if res["vehicles"] == "GT" else TRACKER,
            "tracker_thresholds": res["thresholds"],
            "vehicle_det_conf": None if res["vehicles"] == "GT" else (res["thresholds"] or {}).get("vehicle_det_conf"),
            "park_det_conf": None if res["kind"] == "zones" else PARK_DET_CONF,
            "match_iou": MATCH_IOU, "boundary_tol_s": BOUNDARY_TOL_S, "stitch_gap": STITCH_GAP,
            "classes": [CLASS_LABEL[c] for c in CLASSES],
            "gt_label_wiele_miejsc": "liczona jako poprawne",
            "no_decision_reasons": REASON_LABEL,
            "sequences": res["seq_names"],
            "confusion_matrix": {"rows_gt": ROW_LABELS, "cols_validator": COL_LABELS, "values": M.tolist()},
            "no_decision": [{"row": r, "reason": p, "count": n} for (r, p), n in res["nodec"].items()],
            "first_decision": res["first_decision"],
            "skipped": res["extra"], "metrics": rows,
        }, f, ensure_ascii=False, indent=2, default=float)


def save_comparison(E, results, out_root):
    E.setup_style()
    out = out_root / "_porownanie"
    out.mkdir(parents=True, exist_ok=True)
    rows = [{"vehicles": r["vehicles"], "spots": r["spots"], "n_seq": len(r["seq_names"]),
             **(r["thresholds"] or {}), **r["metrics"],
             **{f"fd_{k}": v for k, v in r["first_decision"].items()}} for r in results]
    E.write_csv(rows, out / "compare.csv")
    n_seq = sorted({len(r["seq_names"]) for r in results})
    seq_txt = f"{n_seq[0]} sekw." if len(n_seq) == 1 else "sekw.: modele " + \
        f"{max(len(r['seq_names']) for r in results if r['kind'] == 'model') if any(r['kind'] == 'model' for r in results) else 0}, " \
        f"strefy {max(len(r['seq_names']) for r in results if r['kind'] == 'zones') if any(r['kind'] == 'zones' for r in results) else 0}"
    for key, lab in (("macro_F1", "macro-F1"), ("F1_niepoprawne", "F1 – niepoprawne"),
                     ("P_niepoprawne", "precision – niepoprawne"), ("R_niepoprawne", "recall – niepoprawne"),
                     ("F1_wykroczenie", "F1 – wykroczenie (binarnie, z FP/FN detekcji)"),
                     ("decision_coverage", "pokrycie decyzjami (auta z GT z decyzją)"),
                     ("no_decision_rate", "brak oceny (auta z GT dopasowane, bez decyzji)")):
        plot_compare(E, results, key, f"{lab}: pojazdy × obszary parkowania, {seq_txt}", out / f"{key}.png")
    print("\n[PORÓWNANIE]")
    print(f"{'pojazdy':<28} {'obszary':<32} {'sekw':>4} {'macroF1':>7} {'F1 niep.':>8} {'P niep.':>7} "
          f"{'R niep.':>7} {'F1 wykr.':>8} {'brak oc.':>8}")
    for r in sorted(results, key=lambda r: -np.nan_to_num(r["metrics"]["macro_F1"])):
        m = r["metrics"]
        print(f"{r['vehicles'][:28]:<28} {r['spots'][:32]:<32} {len(r['seq_names']):>4} {_fmt(m['macro_F1']):>7} "
              f"{_fmt(m['F1_niepoprawne']):>8} {_fmt(m['P_niepoprawne']):>7} {_fmt(m['R_niepoprawne']):>7} "
              f"{_fmt(m['F1_wykroczenie']):>8} {_fmt(m['no_decision_rate']):>8}")


if __name__ == "__main__":
    main()