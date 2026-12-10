# main_app/evaluation/eval_bench_fps.py
"""
Pomiar szybkości działania systemu (czas przetwarzania klatki po modułach i liczba klatek na sekundę).

Potok jest taki jak w aplikacji i korzysta wyłącznie z jej modułów:
    detekcja pojazdów (YOLO, imgsz = 640 / 1280)
 -> śledzenie            (tracking.py: Tracking_algorithms, ustawienia aplikacji)
 -> obszary parkowania   (strefy z pliku zone_editor ALBO model detekcji miejsc co N klatek)
 -> walidacja parkowania (parking_validator.py: ParkingValidator.classify)
 -> predykcja ruchu      (predictions.py: Predictions, osobno każda metoda z Predictions.predictors)
 -> rysowanie wyników    (ramki, statusy, strefy/miejsca, przewidziane trajektorie)

Klatki mają rozdzielczość natywną nagrania (jak w aplikacji). Rozdzielczość 640 / 1280 to rozmiar wejścia
modeli YOLO (imgsz) – czas detekcji obejmuje więc skalowanie klatki w ultralytics, NMS i przesłanie wyników.
Dekodowanie wideo i wyświetlanie (GUI) nie wchodzą do czasu potoku; dekodowanie jest podane osobno.

Jak liczone są czasy: detekcje pojazdów i miejsc nie zależą od trackera, więc dla każdej klatki,
rozdzielczości i modelu są liczone RAZ (z synchronizacją GPU) i odtwarzane w przebiegach trackerów.
Tracker, walidator, predyktory i rysowanie są mierzone w każdym przebiegu. Etapy działają po kolei
w jednym wątku, więc czas klatki = suma czasów etapów, a liczba klatek na sekundę = 1000 / średni czas
klatki [ms]. Pierwsze --warmup klatek każdego nagrania nie wchodzi do statystyk.

Brak modułu aplikacji albo niezgodne API kończy skrypt błędem – żaden etap nie jest po cichu pomijany.

Dane: katalog z sekwencjami (domyślnie S1–S5 z oceny śledzenia); w katalogu sekwencji wideo i plik
*zones*.json z zone_editor.py. Pusty plik stref = nagranie bez miejsc parkingowych (walidator bez stref).
Katalogi zaczynające się od "_" lub "." (np. _preview, _resampled) są pomijane.

Wyniki (--out, domyślnie evaluation/results_fps):
    sprzet.txt                  sprzęt i wersje bibliotek
    sekwencje.csv               nagrania: rozdzielczość, fps, klatki, dekodowanie, średnia liczba pojazdów
    detektory.csv               czas modeli YOLO (pojazdy i miejsca) dla każdej rozdzielczości
    potok.csv                   wszystkie kombinacje: czasy etapów, czas klatki (średnia, mediana, p95), kl./s
    potok_sekwencje.csv         to samo osobno dla każdej sekwencji
    summary.json                ustawienia i wyniki konfiguracji aplikacji
    tabela_moduly.tex           czasy modułów w konfiguracji aplikacji (+ udział, kl./s)
    tabela_detektory.tex        czas i kl./s modeli YOLO
    tabela_trackery.tex         czas trackerów
    tabela_predykcja.tex        czas metod predykcji (na klatkę i na śledzony pojazd)
    tabela_potok.tex            kl./s całego potoku: model × rozdzielczość × źródło obszarów
    wykresy/czas_etapow.(pdf|png)   skumulowany czas etapów dla konfiguracji aplikacji

Użycie:
    python evaluation/eval_bench_fps.py
    python evaluation/eval_bench_fps.py --car-models yolo26x.pt --resolutions 640
    python evaluation/eval_bench_fps.py --max-frames 0            # całe nagrania
    python evaluation/eval_bench_fps.py --app-res 640 --app-model yolo26x --app-tracker ByteTrackTracker
"""
import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------- #
# Konfiguracja
# --------------------------------------------------------------------------- #
APP_ROOT = Path(__file__).resolve().parents[1]                          # main_app
DATA_DIR = Path(r"D:\studia_main\7_inzynierka\GT_for_tracking\video_for_GT_10fps")
CAR_MODELS_DIR = APP_ROOT / "models" / "yolo_models" / "car_det_models"
PARK_MODELS_DIR = APP_ROOT / "models" / "yolo_models" / "park_det_models"
DEFAULT_CAR_MODELS = ["yolo26x.pt", "yolo26m.pt", "yolov10_vehicle_detection.pt"]
DEFAULT_PARK_MODELS = ["YOLO_DET_26_m_mixed_dataset.pt"]
DEFAULT_OUT = APP_ROOT / "evaluation" / "results_fps"

RESOLUTIONS = [640, 1280]        # imgsz modeli YOLO
VEH_CONF = 0.25                  # próg detektora pojazdów (ustawienia aplikacji)
PARK_CONF = 0.4                  # próg modelu miejsc (ustawienia aplikacji)
PARK_EVERY = [1, 10]             # model miejsc uruchamiany co N klatek
MAX_FRAMES = 300                 # klatek na nagranie (0 = całe)
WARMUP = 10                      # klatek rozgrzewki na nagranie, poza statystykami
RAM_LIMIT_MB = 2048              # klatki trzymane w pamięci, jeśli się mieszczą (inaczej ponowne dekodowanie)
ZONES_GLOB = "*zones*.json"
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".m4v", ".webm", ".ts"}

# konfiguracja aplikacji (tabela modułów i wykres)
APP_RES, APP_MODEL, APP_TRACKER, APP_AREAS = 640, "yolo26x", "ByteTrackTracker", "strefy"

STAGES = ["det_pojazdow", "sledzenie", "det_miejsc", "walidacja", "predykcja", "rysowanie"]
STAGE_LABEL = {"det_pojazdow": "Detekcja pojazdów", "sledzenie": "Śledzenie",
               "det_miejsc": "Detekcja miejsc", "walidacja": "Walidacja parkowania",
               "predykcja": "Predykcja ruchu", "rysowanie": "Rysowanie wyników"}
STAGE_COLOR = {"det_pojazdow": "#1f4e9c", "sledzenie": "#d68910", "det_miejsc": "#6a4c93",
               "walidacja": "#2e8b57", "predykcja": "#c0392b", "rysowanie": "#7f8c8d"}
METHOD_LABEL_BY_ATTR = {"KALMAN_CV": "Kalman CV", "UKF_CTRV": "UKF CTRV", "CONST_VEL": "Stała prędkość"}
NO_CMC = "BoTSORTTracker_bez_cmc"

pc = time.perf_counter
try:
    import torch
except ImportError:
    torch = None


def sync():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# Moduły aplikacji
# --------------------------------------------------------------------------- #
def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_app_file(fname, cls, explicit):
    if explicit:
        cands = [Path(explicit)]
    else:
        cands = [p for p in sorted(APP_ROOT.rglob(fname))
                 if "evaluation" not in p.parts and "site-packages" not in p.parts
                 and f"class {cls}" in p.read_text(encoding="utf-8", errors="ignore")]
    if not cands or not cands[0].is_file():
        sys.exit(f"[BŁĄD] Nie znaleziono {fname} z klasą {cls} w {APP_ROOT}.")
    print(f"[MODUŁ] {fname}: {cands[0]}")
    return cands[0]


def load_app_modules(args):
    here = Path(__file__).resolve().parent
    ep = Path(args.eval_module) if args.eval_module else here / "eval_tracking.py"
    if not ep.is_file():
        sys.exit(f"[BŁĄD] Brak {ep} (--eval-module) – potrzebny do wczytania tracking.py i etykiet.")
    E = load_module(ep, "eval_tracking_mod")
    tracking = E.load_tracking_module(Path(args.tracking_py) if args.tracking_py else None)
    V = load_module(find_app_file("parking_validator.py", "ParkingValidator", args.validator_py),
                    "app_parking_validator").ParkingValidator
    P = load_module(find_app_file("predictions.py", "Predictions", args.predictions_py),
                    "app_predictions").Predictions

    # kontrola API – błąd zamiast cichego pominięcia etapu
    if not hasattr(V, "classify"):
        sys.exit("[BŁĄD] ParkingValidator nie ma metody classify(cars, spots, tracking, frame_shape).")
    try:
        probe = P(fps=10.0)
    except TypeError as exc:
        sys.exit(f"[BŁĄD] Predictions(fps=...) nie działa ({exc}) – zaktualizuj predictions.py.")
    if not hasattr(probe, "predictors") or not hasattr(probe, "trajectories"):
        sys.exit("[BŁĄD] Predictions nie ma atrybutów predictors / trajectories – zaktualizuj predictions.py.")
    if not hasattr(tracking, "Tracking_algorithms"):
        sys.exit("[BŁĄD] tracking.py nie ma klasy Tracking_algorithms.")
    return E, tracking, V, P


def predictor_info(P):
    probe = P(fps=10.0)
    methods = list(probe.predictors)
    label = {}
    for attr, lab in METHOD_LABEL_BY_ATTR.items():
        if hasattr(P, attr):
            label[getattr(P, attr)] = lab
    label = {m: label.get(m, str(m)) for m in methods}
    default = getattr(probe, "default_predictor", None) or getattr(probe, "predictor", None)
    if default not in methods:
        default = methods[0]
    horizon_s = float(getattr(probe, "horizon_s", 3.0))
    return methods, label, default, horizon_s


# --------------------------------------------------------------------------- #
# Sprzęt
# --------------------------------------------------------------------------- #
def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=15).stdout.strip()
            if out:
                return out.splitlines()[0].strip()
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "nieznany"


def ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 30
    except ImportError:
        return float("nan")


def hardware_info():
    info = {"system": platform.platform(), "python": platform.python_version(), "procesor": cpu_name(),
            "ram_gb": round(ram_gb(), 1), "opencv": cv2.__version__}
    if torch is not None:
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_pamiec_gb"] = round(p.total_memory / 2 ** 30, 1)
            info["cuda_wersja"] = torch.version.cuda
    for lib in ("ultralytics", "supervision", "trackers"):
        try:
            info[lib] = __import__(lib).__version__
        except Exception:
            pass
    return info


# --------------------------------------------------------------------------- #
# Dane
# --------------------------------------------------------------------------- #
def find_videos(root: Path):
    """[(nazwa, wideo, plik stref albo None)] – katalogi sekwencji albo pliki wideo w katalogu."""
    out = []
    if not root.is_dir():
        sys.exit(f"[BŁĄD] Brak katalogu danych {root} (--data).")
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        vids = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)
        if vids:
            zones = sorted(d.glob(ZONES_GLOB), key=lambda p: p.stat().st_mtime)
            out.append((d.name, vids[0], zones[-1] if zones else None))
    for v in sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT):
        zones = sorted(root.glob(v.stem + ZONES_GLOB), key=lambda p: p.stat().st_mtime)
        out.append((v.stem, v, zones[-1] if zones else None))
    if not out:
        sys.exit(f"[BŁĄD] Brak nagrań w {root}.")
    return out


def probe_video(path, max_frames):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"[BŁĄD] Nie można otworzyć {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n, t = 0, 0.0
    while max_frames <= 0 or n < max_frames:
        t0 = pc()
        ok = cap.grab() and cap.retrieve()[0]
        t += pc() - t0
        if not ok:
            break
        n += 1
    cap.release()
    if fps <= 0:
        print(f"[!] {path.name}: brak fps w pliku – przyjęto 10 kl./s")
        fps = 10.0
    return fps, (h, w), n, (1000.0 * t / n if n else float("nan"))


class Frames:
    """Klatki nagrania: z pamięci (gdy się mieszczą) albo dekodowane ponownie przy każdym przebiegu."""

    def __init__(self, path, n, shape, ram_limit_mb):
        self.path, self.n = path, n
        self.cache = None
        if n * shape[0] * shape[1] * 3 / 2 ** 20 <= ram_limit_mb:
            self.cache = list(self._decode())

    def _decode(self):
        cap = cv2.VideoCapture(str(self.path))
        for _ in range(self.n):
            ok, f = cap.read()
            if not ok:
                break
            yield f
        cap.release()

    def __iter__(self):
        return iter(self.cache) if self.cache is not None else self._decode()


def zones_state(V, path):
    """(liczba stref, wielokąty do rysowania); 0 = brak pliku albo pusty plik."""
    if path is None:
        return 0, []
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return 0, []                                    # pusty plik = brak miejsc parkingowych
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        sys.exit(f"[BŁĄD] Plik stref {path}: błędny JSON ({exc})")
    if data in ({}, []) or (isinstance(data, dict) and not data.get("zones") and not data.get("shapes")):
        return 0, []                                    # plik bez stref = brak miejsc parkingowych
    try:
        n = V(fps=10.0).load_zones(path)                # ta sama walidacja co w aplikacji
    except Exception as exc:
        print(f"[!] {path.name}: walidator nie wczytał stref ({exc}) – nagranie liczone bez stref")
        return 0, []
    return int(n or 0), polygons_from_json(data)


def polygons_from_json(data):
    """Wielokąty z pliku stref (dowolne zagnieżdżenie list punktów [x, y] albo {x, y})."""
    polys = []

    def as_pt(p):
        if isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p):
            return p
        if isinstance(p, dict) and "x" in p and "y" in p:
            return [p["x"], p["y"]]
        return None

    def walk(o):
        if isinstance(o, list):
            pts = [as_pt(p) for p in o]
            if len(o) >= 3 and all(p is not None for p in pts):
                polys.append(np.asarray(pts, np.float32).astype(np.int32).reshape(-1, 1, 2))
                return
            for x in o:
                walk(x)
        elif isinstance(o, dict):
            for x in o.values():
                walk(x)

    walk(data)
    return polys


# --------------------------------------------------------------------------- #
# Rysowanie (odpowiednik nakładki aplikacji)
# --------------------------------------------------------------------------- #
def annotate(frame, tracks, statuses, zones_poly, spots_xyxy, trajectories):
    img = frame.copy()
    if zones_poly:
        cv2.polylines(img, zones_poly, True, (0, 200, 0), 2, cv2.LINE_AA)
    for b in spots_xyxy:
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 1)
    if tracks is not None and len(tracks):
        for k, (b, tid) in enumerate(zip(tracks.xyxy, tracks.tracker_id)):
            p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
            cv2.rectangle(img, p1, p2, (255, 128, 0), 2)
            txt = f"{int(tid)} {statuses[k] if k < len(statuses) else ''}"
            cv2.putText(img, txt, (p1[0], max(p1[1] - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
    for pts in (trajectories or {}).values():
        if pts is not None and len(pts) >= 2:
            cv2.polylines(img, [np.asarray(pts, np.float32).astype(np.int32).reshape(-1, 1, 2)],
                          False, (0, 0, 255), 2, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- #
# Pomiary
# --------------------------------------------------------------------------- #
def vehicle_classes(E, model):
    names = {int(k): str(v) for k, v in model.names.items()}
    groups = E.model_class_groups(names)
    classes = sorted(i for i, g in groups.items() if g == "vehicle")
    if not classes:
        sys.exit(f"[BŁĄD] Model {model.ckpt_path} nie ma klas pojazdów.")
    return names, classes


def free_gpu():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def timed_pass(frames, model, res, args, **kw):
    """[(wynik ultralytics, ms)] dla każdej klatki; 3 przebiegi rozgrzewki na pierwszej klatce."""
    out, first = [], True
    for f in frames:
        if first:
            for _ in range(3):
                model.predict(f, imgsz=res, device=args.device, verbose=False)
            first = False
        sync()
        t0 = pc()
        r = model.predict(f, imgsz=res, device=args.device, verbose=False, **kw)[0]
        sync()
        out.append((r, (pc() - t0) * 1000))
    return out


def detection_pass(frames, res, cars, parks, args, sv, YOLO):
    """
    Detekcje i czasy modeli YOLO dla każdej klatki: {model: [(det, ms)]}, {model miejsc: [(xyxy, ms)]}.
    Detektory pojazdów są ładowane na GPU POJEDYNCZO (jak w aplikacji: jeden detektor pojazdów i model
    miejsc). Wszystkie modele naraz nie mieszczą się w pamięci kart 4 GB, co zawyża czasy przy 1280 px.
    """
    veh, park = {}, {}
    for m, c in cars.items():
        model = YOLO(str(c["path"]))
        res_list = timed_pass(frames, model, res, args, conf=VEH_CONF, classes=c["classes"])
        veh[m] = [(sv.Detections.from_ultralytics(r), ms) for r, ms in res_list]
        del model, res_list
        free_gpu()
    for m, pm in parks.items():
        res_list = timed_pass(frames, pm, res, args, conf=PARK_CONF)
        park[m] = [((r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4)))
                    .astype(np.float32).reshape(-1, 4), ms) for r, ms in res_list]
    return veh, park


def make_tracking(tracking_mod, tname, fps):
    tr = tracking_mod.Tracking_algorithms()
    tr.set_frame_rate(fps)
    alg = "BoTSORTTracker" if tname == NO_CMC else tname
    if tname == NO_CMC and not tr.update_config("BoTSORTTracker", {"enable_cmc": False}):
        sys.exit("[BŁĄD] tracking.py odrzucił enable_cmc = False dla BoTSORTTracker.")
    tr.set_track_alg(alg)
    return tr


def run_pipeline(seq, frames, fps, shape, res, mname, car, veh, park, tname, areas, zones_file,
                 zones_poly, E, tracking_mod, V, P, methods, default_m, H, sv, acc, acc_seq, counts, warmup):
    """Jeden przebieg: tracker × wszystkie źródła obszarów × wszystkie metody predykcji (te same ślady)."""
    trk = make_tracking(tracking_mod, tname, fps)
    vals = {}
    for a in areas:
        v = V(fps=fps)
        if a == "strefy" and zones_file is not None and zones_poly is not None and zones_poly[0] > 0:
            v.load_zones(zones_file)
        vals[a] = v
    preds = {m: P(fps=fps, predictor=m, default_predictor=m) for m in methods}
    empty = np.zeros((0, 4), np.float32)
    cur_spots = {a: empty for a in areas}
    names = car["names"]

    for i, frame in enumerate(frames):
        det, t_det = veh[i]
        t0 = pc()
        tracked, _ = trk.track_cars(det, names, frame)
        t_trk = (pc() - t0) * 1000
        if tracked is None:
            tracked = sv.Detections.empty()

        t_park, t_val, statuses = {}, {}, {}
        for a in areas:
            if a == "strefy":
                t_park[a] = 0.0
            else:
                pm, every = a.split("|")
                if i % int(every) == 0:
                    cur_spots[a], t_park[a] = park[pm][i]
                else:
                    t_park[a] = 0.0
            spots = sv.Detections(xyxy=cur_spots[a], confidence=np.ones(len(cur_spots[a]), np.float32),
                                  class_id=np.zeros(len(cur_spots[a]), int))
            t0 = pc()
            res_v = vals[a].classify(tracked, spots, True, shape)
            t_val[a] = (pc() - t0) * 1000
            statuses[a] = [getattr(r, "status", "") for r in res_v]

        t_pred = {}
        for m in methods:
            t0 = pc()
            preds[m].predict(tracked, names, frames_ahead=H)
            t_pred[m] = (pc() - t0) * 1000

        t_draw = {}
        traj = preds[default_m].trajectories
        for kind in {("strefy" if a == "strefy" else "model") for a in areas}:
            a0 = "strefy" if kind == "strefy" else next(a for a in areas if a != "strefy")
            t0 = pc()
            annotate(frame, tracked, statuses[a0], zones_poly[1] if kind == "strefy" else None,
                     cur_spots[a0] if kind == "model" else [], traj)
            t_draw[kind] = (pc() - t0) * 1000

        if i < warmup:
            continue
        counts[(res, mname, tname)]["tracks"].append(len(tracked))
        counts[(res, mname, tname)]["dets"].append(len(det))
        for a in areas:
            kind = "strefy" if a == "strefy" else "model"
            for m in methods:
                st = {"det_pojazdow": t_det, "sledzenie": t_trk, "det_miejsc": t_park[a],
                      "walidacja": t_val[a], "predykcja": t_pred[m], "rysowanie": t_draw[kind]}
                key = (res, mname, tname, a, m)
                d = acc[key]
                for k, v in st.items():
                    d[k].append(v)
                tot = sum(st.values())
                d["razem"].append(tot)
                acc_seq[(seq,) + key].append(tot)
                if len(tracked):
                    d["pred_na_slad"].append(t_pred[m] / len(tracked))
    if hasattr(trk, "reset_track_alg"):
        trk.reset_track_alg()


# --------------------------------------------------------------------------- #
# Wyniki
# --------------------------------------------------------------------------- #
def stats(a):
    a = np.asarray(a, float)
    if not a.size:
        return float("nan"), float("nan"), float("nan")
    return float(a.mean()), float(np.median(a)), float(np.percentile(a, 95))


def fps_of(ms):
    return 1000.0 / ms if ms and np.isfinite(ms) and ms > 0 else float("nan")


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(";".join(header) + "\n")
        for r in rows:
            f.write(";".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print(f"  zapisano {path}")


def area_label(a, park_names):
    if a == "strefy":
        return "strefy z pliku"
    pm, every = a.split("|")
    who = "model miejsc" if len(park_names) == 1 else f"model {pm}"
    return f"{who}, każda klatka" if every == "1" else f"{who}, co {every} klatek"


def fps_tex(E, v):
    return "$>$1000" if np.isfinite(v) and v >= 1000 else E.pl(v, 1)


def table(path, caption, label, colspec, header, rows, mid_rows=()):
    lines = ["\\begin{table}[H]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\small", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
    lines += [r + " \\\\" for r in rows]
    if mid_rows:
        lines.append("\\midrule")
        lines += [r + " \\\\" for r in mid_rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  zapisano {path}")


def plot_stages(E, acc, keys, labels, frame_ms, path_stem, args):
    E.setup_style(args.font)
    w = args.width_cm / 2.54
    fig, ax = plt.subplots(figsize=(w, w * (0.12 + 0.075 * len(keys))))
    y = np.arange(len(keys))[::-1]
    left = np.zeros(len(keys))
    for s in STAGES:
        vals = np.array([float(np.mean(acc[k][s])) for k in keys])
        if not vals.any():
            continue
        ax.barh(y, vals, left=left, color=STAGE_COLOR[s], height=0.6, label=STAGE_LABEL[s],
                edgecolor="white", linewidth=0.5)
        left += vals
    for yi, tot in zip(y, left):
        ax.text(tot + left.max() * 0.01, yi, f"{E.pl(tot, 1)} ms ({E.pl(1000 / tot, 1)} kl./s)",
                va="center", fontsize=8)
    if frame_ms:
        ax.axvline(frame_ms, color="0.3", ls="--", lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("czas przetwarzania klatki [ms]")
    ax.set_xlim(0, left.max() * 1.32)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28 if len(keys) <= 4 else -0.18), ncol=3,
              fontsize=8, frameon=False)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in args.formats:
        fig.savefig(path_stem.with_suffix("." + ext), dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  zapisano {path_stem}.({'|'.join(args.formats)})")


def report(E, args, hw, seq_rows, det_times, acc, acc_seq, counts, car_stems, park_stems, trackers,
           areas, methods, mlabel_pred, default_m, out, fps_set):
    tl = lambda t: "BoT-SORT bez CMC" if t == NO_CMC else E.TRACKER_LABEL.get(t, t)
    ml = lambda s: E.mlabel(s) if hasattr(E, "mlabel") else s

    # --- CSV
    rows = []
    for (res, kind, m), v in sorted(det_times.items()):
        mean, med, p95 = stats(v)
        rows.append([res, kind, m, mean, med, p95, fps_of(mean), len(v)])
    write_csv(out / "detektory.csv", ["imgsz", "rodzaj", "model", "ms_srednia", "ms_mediana", "ms_p95",
                                      "kl_na_s", "klatek"], rows)
    rows = []
    for key, d in sorted(acc.items()):
        res, m, t, a, p = key
        mean, med, p95 = stats(d["razem"])
        c = counts[(res, m, t)]
        rows.append([res, m, t, a, mlabel_pred[p]] + [float(np.mean(d[s])) for s in STAGES]
                    + [mean, med, p95, fps_of(mean), float(np.mean(d["pred_na_slad"])) if d["pred_na_slad"]
                       else float("nan"), float(np.mean(c["dets"])), float(np.mean(c["tracks"])), len(d["razem"])])
    write_csv(out / "potok.csv", ["imgsz", "model_pojazdow", "tracker", "obszary", "predykcja"]
              + [f"ms_{s}" for s in STAGES] + ["ms_razem", "ms_mediana", "ms_p95", "kl_na_s",
                                               "ms_predykcja_na_slad", "sr_detekcji", "sr_sladow", "klatek"], rows)
    rows = []
    for (seq, res, m, t, a, p), v in sorted(acc_seq.items()):
        mean, med, p95 = stats(v)
        rows.append([seq, res, m, t, a, mlabel_pred[p], mean, med, p95, fps_of(mean), len(v)])
    write_csv(out / "potok_sekwencje.csv", ["sekwencja", "imgsz", "model_pojazdow", "tracker", "obszary",
                                            "predykcja", "ms_razem", "ms_mediana", "ms_p95", "kl_na_s",
                                            "klatek"], rows)

    # --- konfiguracja aplikacji
    app_model = next((s for s in car_stems if s == args.app_model or s.startswith(args.app_model)), car_stems[0])
    app_res = args.app_res if args.app_res in args.resolutions else args.resolutions[0]
    app_trk = args.app_tracker if args.app_tracker in trackers else trackers[0]
    app_area = args.app_areas if args.app_areas in areas else areas[0]
    app_pred = default_m
    if args.app_predictor:
        app_pred = next((m for m in methods if args.app_predictor.lower() in (str(m).lower(),
                                                                           mlabel_pred[m].lower())), default_m)
    key = (app_res, app_model, app_trk, app_area, app_pred)
    if key not in acc:
        print(f"[!] Brak wyników konfiguracji aplikacji {key} – tabele pominięte.")
        return
    d = acc[key]
    tot, med, p95 = stats(d["razem"])
    seqs_txt = E.plural(len(seq_rows), "nagranie", "nagrania", "nagrań") if hasattr(E, "plural") else ""
    cfg_txt = (f"{ml(app_model)}, {app_res}~px, {tl(app_trk)}, {area_label(app_area, park_stems)}, "
               f"{mlabel_pred[app_pred]}")

    # tabela modułów
    rows = []
    for s in STAGES:
        v = float(np.mean(d[s]))
        if s == "det_miejsc" and app_area == "strefy":
            continue
        rows.append(f"{STAGE_LABEL[s]} & {E.pl(v, 2)} & {E.pl(100 * v / tot, 1)} & {fps_tex(E, fps_of(v))}")
    mid = [f"Cały potok -- średnio & {E.pl(tot, 1)} & 100,0 & {fps_tex(E, fps_of(tot))}",
           f"Cały potok -- 95.~percentyl & {E.pl(p95, 1)} & -- & --"]
    table(out / "tabela_moduly.tex",
          f"Średni czas przetwarzania jednej klatki przez moduły systemu ({cfg_txt})",
          "tab:szybkosc_moduly", "lrrr",
          "\\textbf{Moduł} & \\textbf{Czas [ms]} & \\textbf{Udział [\\%]} & \\textbf{Przepustowość [kl./s]}",
          rows, mid)

    # tabela detektorów
    head = "\\textbf{Model}" + "".join(f" & \\textbf{{{r}~px [ms]}} & \\textbf{{{r}~px [kl./s]}}"
                                       for r in args.resolutions)
    rows = []
    for kind, stems in (("pojazdy", car_stems), ("miejsca", park_stems)):
        for s in stems:
            cells = []
            for r in args.resolutions:
                v = det_times.get((r, kind, s))
                mean = stats(v)[0] if v else float("nan")
                cells += [E.pl(mean, 1), E.pl(fps_of(mean), 1)]
            name = ml(s) if kind == "pojazdy" else ("Model miejsc" if len(stems) == 1 else f"Model miejsc {s}")
            rows.append(E.tex(name.replace("_", "\\_")) + " & " + " & ".join(cells))
    table(out / "tabela_detektory.tex",
          "Średni czas detekcji na klatkę i~liczba klatek na sekundę modeli YOLO dla rozmiarów wejścia "
          f"640 i~1280~px ({seqs_txt})", "tab:szybkosc_detektory", "l" + "rr" * len(args.resolutions),
          head, rows)

    # tabela trackerów
    head = "\\textbf{Tracker}" + "".join(f" & \\textbf{{{r}~px [ms]}}" for r in args.resolutions) \
           + " & \\textbf{Śr. liczba śladów}"
    rows = []
    for t in trackers:
        cells = []
        for r in args.resolutions:
            k = (r, app_model, t, app_area, app_pred)
            cells.append(E.pl(float(np.mean(acc[k]["sledzenie"])), 2) if k in acc else "--")
        c = counts.get((app_res, app_model, t))
        cells.append(E.pl(float(np.mean(c["tracks"])), 1) if c and c["tracks"] else "--")
        rows.append(tl(t) + " & " + " & ".join(cells))
    table(out / "tabela_trackery.tex",
          f"Średni czas śledzenia na klatkę dla detekcji z~modelu {ml(app_model)}",
          "tab:szybkosc_trackery", "l" + "r" * (len(args.resolutions) + 1), head, rows)

    # tabela predykcji
    rows = []
    for m in methods:
        k = (app_res, app_model, app_trk, app_area, m)
        if k not in acc:
            continue
        a = acc[k]
        rows.append(f"{mlabel_pred[m]} & {E.pl(float(np.mean(a['predykcja'])), 2)} & "
                    f"{E.pl(float(np.mean(a['pred_na_slad'])) if a['pred_na_slad'] else float('nan'), 3)} & "
                    f"{fps_tex(E, fps_of(stats(a['razem'])[0]))}")
    c = counts[(app_res, app_model, app_trk)]
    table(out / "tabela_predykcja.tex",
          "Średni czas predykcji ruchu na klatkę i~na śledzony pojazd oraz liczba klatek na sekundę całego "
          f"potoku dla poszczególnych metod ({ml(app_model)}, {app_res}~px, {tl(app_trk)}; średnio "
          f"{E.pl(float(np.mean(c['tracks'])), 1)} śledzonych pojazdów na klatkę)",
          "tab:szybkosc_predykcja", "lrrr",
          "\\textbf{Metoda} & \\textbf{Na klatkę [ms]} & \\textbf{Na pojazd [ms]} & \\textbf{Potok [kl./s]}",
          rows)

    # tabela potoku
    head = "\\textbf{Model pojazdów} & \\textbf{Wejście}" + "".join(
        f" & \\textbf{{{area_label(a, park_stems)}}}" for a in areas)
    rows = []
    for s in car_stems:
        for r in args.resolutions:
            cells = []
            for a in areas:
                k = (r, s, app_trk, a, app_pred)
                cells.append(E.pl(fps_of(stats(acc[k]["razem"])[0]), 1) if k in acc else "--")
            rows.append(f"{ml(s)} & {r}~px & " + " & ".join(cells))
    table(out / "tabela_potok.tex",
          f"Liczba klatek na sekundę całego potoku [kl./s] dla źródeł obszarów parkowania "
          f"({tl(app_trk)}, {mlabel_pred[app_pred]})",
          "tab:szybkosc_potok", "ll" + "r" * len(areas), head, rows)

    # wykres
    keys, labels = [], []
    for r in args.resolutions:
        for a in areas:
            k = (r, app_model, app_trk, a, app_pred)
            if k in acc:
                keys.append(k)
                labels.append(f"{r} px, {area_label(a, park_stems)}")
    frame_ms = 1000.0 / list(fps_set)[0] if len(fps_set) == 1 else None
    if keys:
        plot_stages(E, acc, keys, labels, frame_ms, out / "wykresy" / "czas_etapow", args)

    summary = {"data": time.strftime("%Y-%m-%d %H:%M:%S"), "sprzet": hw,
               "ustawienia": {"rozdzielczosci_imgsz": args.resolutions, "veh_conf": VEH_CONF,
                              "park_conf": PARK_CONF, "park_every": args.park_every,
                              "max_frames": args.max_frames, "warmup": args.warmup,
                              "trackery": trackers, "predyktory": [mlabel_pred[m] for m in methods],
                              "predyktor_domyslny": mlabel_pred[default_m]},
               "sekwencje": seq_rows,
               "konfiguracja_aplikacji": {"imgsz": app_res, "model": app_model, "tracker": app_trk,
                                          "obszary": app_area, "predykcja": mlabel_pred[app_pred],
                                          "ms_srednia": tot, "ms_mediana": med, "ms_p95": p95,
                                          "kl_na_s": fps_of(tot),
                                          "ms_etapy": {s: float(np.mean(d[s])) for s in STAGES}}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78 + f"\nKonfiguracja aplikacji: {cfg_txt.replace('~', ' ')}\n" + "=" * 78)
    for s in STAGES:
        print(f"  {STAGE_LABEL[s]:<22}{float(np.mean(d[s])):>9.2f} ms")
    print(f"  {'Cały potok':<22}{tot:>9.2f} ms  (mediana {med:.1f}, p95 {p95:.1f})  ->  {fps_of(tot):.1f} kl./s")


# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="katalog z sekwencjami / nagraniami")
    ap.add_argument("--car-models", nargs="+", default=None, help="wagi detektorów pojazdów (nazwy lub ścieżki)")
    ap.add_argument("--park-models", nargs="+", default=None, help="wagi modeli miejsc (nazwy lub ścieżki)")
    ap.add_argument("--no-park-model", action="store_true", help="tylko strefy z pliku")
    ap.add_argument("--resolutions", nargs="+", type=int, default=RESOLUTIONS, help="imgsz modeli YOLO")
    ap.add_argument("--trackers", nargs="+", default=None, help="nazwy z tracking.py (domyślnie wszystkie)")
    ap.add_argument("--no-cmc-variant", action="store_true", help="bez dodatkowego BoT-SORT bez CMC")
    ap.add_argument("--park-every", nargs="+", type=int, default=PARK_EVERY)
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES, help="klatek na nagranie (0 = całe)")
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--ram-limit-mb", type=float, default=RAM_LIMIT_MB)
    ap.add_argument("--device", default=None)
    ap.add_argument("--app-res", type=int, default=APP_RES)
    ap.add_argument("--app-model", default=APP_MODEL)
    ap.add_argument("--app-tracker", default=APP_TRACKER)
    ap.add_argument("--app-areas", default=APP_AREAS, help="strefy albo <model miejsc>|<N>")
    ap.add_argument("--app-predictor", default=None, help="domyślnie metoda domyślna z Predictions")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--width-cm", type=float, default=16.0)
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    ap.add_argument("--font", default="Times New Roman")
    ap.add_argument("--eval-module", default=None)
    ap.add_argument("--tracking-py", default=None)
    ap.add_argument("--validator-py", default=None)
    ap.add_argument("--predictions-py", default=None)
    return ap.parse_args()


def resolve_weights(specs, default_names, folder):
    names = specs or [n for n in default_names if (folder / n).exists()]
    out = []
    for n in names:
        p = Path(n)
        p = p if p.is_file() else folder / p.name
        if not p.is_file():
            sys.exit(f"[BŁĄD] Brak wag {n} (szukano też w {folder}).")
        out.append(p)
    return out


def main():
    args = parse_args()
    import supervision as sv
    from ultralytics import YOLO

    E, tracking_mod, V, P = load_app_modules(args)
    methods, mlabel_pred, default_m, horizon_s = predictor_info(P)
    trackers = args.trackers or list(E.TRACKER_ORDER)
    probe_cfg = tracking_mod.Tracking_algorithms()
    if "BoTSORTTracker" in trackers and not args.no_cmc_variant:
        cfg = probe_cfg.get_config(probe_cfg.trackers("BoTSORTTracker"))
        if cfg.get("enable_cmc", False):
            trackers.append(NO_CMC)

    car_paths = resolve_weights(args.car_models, DEFAULT_CAR_MODELS, CAR_MODELS_DIR)
    park_paths = [] if args.no_park_model else resolve_weights(args.park_models, DEFAULT_PARK_MODELS,
                                                               PARK_MODELS_DIR)
    if not car_paths:
        sys.exit("[BŁĄD] Brak detektorów pojazdów (--car-models).")
    cars = {}
    for p in car_paths:                                 # tylko nazwy klas; model ładowany w detection_pass
        m = YOLO(str(p))
        names, classes = vehicle_classes(E, m)
        cars[p.stem] = {"path": p, "names": names, "classes": classes}
        del m
    parks = {p.stem: YOLO(str(p)) for p in park_paths}
    areas = ["strefy"] + [f"{pm}|{n}" for pm in parks for n in args.park_every]

    hw = hardware_info()
    args.out.mkdir(parents=True, exist_ok=True)
    hw_txt = "\n".join(f"{k}: {v}" for k, v in hw.items()) + "\n" + "\n".join([
        f"imgsz: {args.resolutions}", f"detektory pojazdów: {list(cars)}", f"modele miejsc: {list(parks)}",
        f"trackery: {trackers}", f"predykcja: {[mlabel_pred[m] for m in methods]} "
                                 f"(domyślna: {mlabel_pred[default_m]}, horyzont {horizon_s:g} s)",
        f"model miejsc co N klatek: {args.park_every}", f"próg pojazdów: {VEH_CONF}, próg miejsc: {PARK_CONF}",
        f"klatek na nagranie: {args.max_frames or 'wszystkie'}, rozgrzewka: {args.warmup}"])
    (args.out / "sprzet.txt").write_text(hw_txt, encoding="utf-8")
    print(hw_txt + "\n")

    acc = defaultdict(lambda: defaultdict(list))
    acc_seq = defaultdict(list)
    counts = defaultdict(lambda: {"tracks": [], "dets": []})
    det_times = defaultdict(list)
    seq_rows, fps_set = [], set()

    for idx, (seq, video, zfile) in enumerate(find_videos(args.data), 1):
        fps, shape, n, dec_ms = probe_video(video, args.max_frames)
        if n <= args.warmup + 5:
            print(f"[!] {seq}: za mało klatek ({n}) – pominięto")
            continue
        fps_set.add(round(fps, 3))
        zones = zones_state(V, zfile)
        H = max(1, int(round(horizon_s * fps)))
        frames = Frames(video, n, shape, args.ram_limit_mb)
        print(f"\n[S{idx}] {seq}: {shape[1]}x{shape[0]}, {fps:.2f} kl./s, {n} klatek, dekodowanie "
              f"{dec_ms:.1f} ms/klatkę, stref: {zones[0]}, klatki w pamięci: {frames.cache is not None}")
        row = {"sekwencja": seq, "oznaczenie": f"S{idx}", "rozdzielczosc": f"{shape[1]}x{shape[0]}",
               "fps": fps, "klatek": n, "ms_dekodowania": dec_ms, "strefy": zones[0]}

        for res in args.resolutions:
            try:
                veh, park = detection_pass(frames, res, cars, parks, args, sv, YOLO)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                print(f"  [!] {res} px: brak pamięci GPU – pominięto tę rozdzielczość")
                if torch is not None:
                    torch.cuda.empty_cache()
                continue
            for m, v in veh.items():
                det_times[(res, "pojazdy", m)] += [ms for _, ms in v[args.warmup:]]
                row[f"sr_detekcji_{m}_{res}"] = float(np.mean([len(d) for d, _ in v]))
            for m, v in park.items():
                det_times[(res, "miejsca", m)] += [ms for _, ms in v[args.warmup:]]
            for mname, car in cars.items():
                for tname in trackers:
                    t0 = pc()
                    run_pipeline(seq, frames, fps, shape, res, mname, car, veh[mname], park, tname, areas,
                                 zfile, zones, E, tracking_mod, V, P, methods, default_m, H, sv,
                                 acc, acc_seq, counts, args.warmup)
                    k = (res, mname, tname, "strefy", default_m)
                    print(f"  [{res} px] {mname:<28}{tname:<24} potok (strefy): "
                          f"{fps_of(float(np.mean(acc[k]['razem']))):6.1f} kl./s   (przebieg {pc() - t0:.0f} s)")
        seq_rows.append(row)
        del frames

    if not acc:
        sys.exit("[BŁĄD] Brak wyników.")
    write_csv(args.out / "sekwencje.csv", list(seq_rows[0].keys())[:7],
              [[r[k] for k in list(seq_rows[0].keys())[:7]] for r in seq_rows])
    report(E, args, hw, seq_rows, det_times, acc, acc_seq, counts, list(cars), list(parks), trackers,
           areas, methods, mlabel_pred, default_m, args.out, fps_set)
    print(f"\nWyniki zapisano w: {args.out}")
    print("Czas potoku = suma etapów w jednym wątku, bez dekodowania wideo i wyświetlania (GUI).")


if __name__ == "__main__":
    main()