# evaluation/eval_detection.py
"""
Ewaluacja modeli detekcji pojazdów na zbiorze z anotacjami w formacie YOLO
(eksport z Roboflow: data.yaml + test/images + test/labels).

Kategorie oceny:
  vehicle – wszystkie klasy pojazdów łącznie (car, bus, truck, ...; bez motocykli)
  person  – piesi (person / pedestrian), liczeni osobno
Klasy modeli i zbioru są mapowane po NAZWACH, więc numeracja klas nie musi się zgadzać.

Kolejność wyników dla każdego modelu (wszystko liczone OSOBNO dla kategorii):
  1. vehicle: wszystkie rozmiary, potem small (< 32² px) / medium (32²–96²) / large (> 96²)
  2. person:  wszystkie rozmiary, potem small / medium / large
  3. summary: wykresy zbiorcze z wyników policzonych osobno
     (kategoria wg rozmiaru, obie kategorie na jednym wykresie, macierz 3×3, słupki AP)
  na końcu comparison/: porównanie modeli

Metryki zgodne z rozdz. 1.4.5 pracy (numery wzorów w komentarzach kodu):
  IoU (1.4), TP/FP/FN, precyzja (1.5), czułość (1.6), F1 = 2TP/(2TP+FP+FN) (1.7),
  krzywa PR (1.8), AP (1.9–1.10), mAP (1.11), mAP@50:95 (1.12).

Dla każdej kategorii i rozmiaru:
  - AP@0.5 i AP@0.5:0.95 (COCO, interpolacja 101-punktowa) oraz AP@0.5 wg wzoru 1.9
    (suma prostokątów w punktach zmiany czułości) – kolumna AP50_allpoint
  - krzywa PR (pr_curve.png) i AP w funkcji progu IoU 0.50…0.95 (ap_vs_iou.png)
  - średnie IoU trafień (TP przy IoU >= 0.5) dla progu najlepszego F1 i progów 0.25/0.5/0.75
  - osobne wykresy Precision, Recall, F1 w funkcji progu confidence
  - macierze pomyłek 2×2 (TP, FN, FP; TN nie istnieje) dla progu najlepszego F1 oraz 0.25, 0.5, 0.75
    z etykietami jak w tab. 2.10: "brak obiektu" (wiersz) i "brak detekcji" (kolumna)
mAP = średnia AP kategorii vehicle i person (K = 2 we wzorze 1.11).

Tabela zbiorcza modeli (models_summary.csv / models_summary.tex – gotowa tabela LaTeX):
  liczba obrazów i obiektów, AP, mAP, precyzja / czułość / F1 przy progu najlepszego F1,
  czas przetwarzania obrazu, liczba obrazów na sekundę, rozmiar pliku wag
  oraz wykres comparison/speed_vs_accuracy.png i best_f1_conf.json (progi dla trackera).

Rozmiar obiektu (--size-ref):
  input    (domyślnie) – powierzchnia ramki przeliczona na piksele WEJŚCIA modelu:
             area * (imgsz / max(szer, wys))², gdzie szer i wys są odczytywane
             z każdego pliku obrazu; progi 32² / 96² dotyczą tego, co widzi model
  original – powierzchnia w pikselach oryginalnego obrazu (klasycznie jak w COCO)

Dodatkowo:
  per_resolution/ – wyniki dla każdej rozdzielczości oryginalnego obrazu (przed skalowaniem
                    do wejścia modelu); obrazy o tej samej rozdzielczości tworzą jedną grupę

Każdy obraz zbioru jest brany do ewaluacji dokładnie raz (bez losowania).

Przedziały wielkości jak w COCO: obiekty GT spoza przedziału są ignorowane
(dopasowana do nich predykcja nie jest ani TP, ani FP), a niedopasowane predykcje
spoza przedziału też są pomijane.

Przykład (z katalogu main_app):
python evaluation\eval_car_detection.py --imgsz 640 --size-ref input --out "evaluation/results_car_detection_640_input"
python evaluation\eval_car_detection.py --imgsz 640 --size-ref original --out "evaluation/results_car_detection_640_original"
python evaluation\eval_car_detection.py --imgsz 1280 --size-ref original --out "evaluation/results_car_detection_1280_original"
python evaluation\eval_car_detection.py --imgsz 1280 --size-ref input --out "evaluation/results_car_detection_1280_input"
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import yaml
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- konfiguracja
VEHICLE_NAMES = {"car", "bus", "truck", "van", "vehicle", "pickup", "minivan", "suv"}
PERSON_NAMES = {"person", "pedestrian", "people"}

CATS = ["vehicle", "person"]          # indeksy 0, 1
BG = len(CATS)                        # indeks tła w macierzy pomyłek
# nazewnictwo jak w tab. 2.10 pracy: wiersz "brak obiektu" (FP), kolumna "brak detekcji" (FN),
# komórka brak/brak = TN, która w detekcji nie istnieje ("–")
CM_ROW_BG = "brak obiektu"
CM_COL_BG = "brak detekcji"
CM_ROWS = CATS + [CM_ROW_BG]
CM_COLS = CATS + [CM_COL_BG]

SIZE_RANGES = {
    "all":    (0.0, float("inf")),
    "small":  (0.0, 32.0 ** 2),
    "medium": (32.0 ** 2, 96.0 ** 2),
    "large":  (96.0 ** 2, float("inf")),
}
SIZE_TITLES = {
    "all": "wszystkie obiekty",
    "small": "małe (< 32² px)",
    "medium": "średnie (32²–96² px)",
    "large": "duże (> 96² px)",
}

IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)
CONF_GRID = np.round(np.linspace(0.0, 1.0, 101), 2)
FIXED_THRS = (0.25, 0.5, 0.75)
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
def name_to_cat(name):
    n = str(name).strip().lower()
    if n in VEHICLE_NAMES:
        return 0
    if n in PERSON_NAMES:
        return 1
    return -1


# ---------------------------------------------------------------- dane
def load_gt(images_dir, labels_dir, data_yaml):
    with open(data_yaml, encoding="utf-8") as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    cls_map = {i: name_to_cat(n) for i, n in enumerate(names)}
    print(f"[GT] klasy zbioru: {names}")
    print(f"[GT] mapowanie: " + ", ".join(
        f"{names[i]}->{CATS[c] if c >= 0 else 'pomijana'}" for i, c in cls_map.items()))

    images = sorted(p for p in glob.glob(os.path.join(images_dir, "*"))
                    if p.lower().endswith(IMG_EXT))
    if not images:
        raise SystemExit(f"Brak obrazów w {images_dir}")

    gt = {}
    skipped = 0
    for path in images:
        with Image.open(path) as im:
            w, h = im.size
        stem = os.path.splitext(os.path.basename(path))[0]
        label_path = os.path.join(labels_dir, stem + ".txt")
        boxes, cats = [], []
        if os.path.isfile(label_path):
            with open(label_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    cat = cls_map.get(int(float(parts[0])), -1)
                    if cat < 0:
                        skipped += 1
                        continue
                    if len(parts) == 5:                      # cx cy w h
                        cx, cy, bw, bh = map(float, parts[1:5])
                        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
                    else:                                    # wielokąt -> ramka otaczająca
                        pts = np.array(list(map(float, parts[1:])), dtype=float).reshape(-1, 2)
                        x1, y1 = pts.min(axis=0)
                        x2, y2 = pts.max(axis=0)
                    boxes.append([x1 * w, y1 * h, x2 * w, y2 * h])
                    cats.append(cat)
        else:
            print(f"[GT] Uwaga: brak etykiet dla {os.path.basename(path)} (traktowane jako puste)")
        gt[path] = {
            "boxes": np.array(boxes, dtype=float).reshape(-1, 4),
            "cats": np.array(cats, dtype=int),
            "size": (w, h),                  # odczytane z pliku obrazu
            "area_scale": 1.0,               # ustawiane w set_size_reference()
        }
    n_obj = {c: int(sum((g["cats"] == i).sum() for g in gt.values())) for i, c in enumerate(CATS)}
    print(f"[GT] obrazów: {len(gt)}, obiektów: {n_obj}, pominiętych etykiet innych klas: {skipped}")
    return gt


def set_size_reference(gt, size_ref, imgsz):
    """
    Skala powierzchni ramek używana przy podziale na rozmiary.
    input: piksele wejścia modelu (letterbox Ultralytics skaluje dłuższy bok do imgsz),
    original: piksele oryginalnego obrazu.
    """
    for g in gt.values():
        w, h = g["size"]
        g["area_scale"] = (imgsz / max(w, h)) ** 2 if size_ref == "input" else 1.0
    for size in sorted({g["size"] for g in gt.values()}, key=lambda s: s[0] * s[1]):
        n = sum(1 for g in gt.values() if g["size"] == size)
        scale = imgsz / max(size) if size_ref == "input" else 1.0
        print(f"[GT] {size[0]}x{size[1]}: {n} obrazów, skala do wejścia modelu x{scale:.2f}")


def predict(model_path, image_paths, imgsz, device):
    from ultralytics import YOLO
    model = YOLO(model_path)
    names = model.names
    cls_map = {int(i): name_to_cat(n) for i, n in names.items()}
    classes = sorted(i for i, c in cls_map.items() if c >= 0)
    print(f"[PRED] {os.path.basename(model_path)}: klasy użyte -> "
          + ", ".join(f"{names[i]}({CATS[cls_map[i]]})" for i in classes))

    preds, times = {}, []
    for k, path in enumerate(image_paths):
        r = model.predict(path, conf=0.001, imgsz=imgsz, max_det=300, classes=classes,
                          device=device, verbose=False)[0]
        b = r.boxes
        preds[path] = {
            "boxes": b.xyxy.cpu().numpy().astype(float).reshape(-1, 4),
            "scores": b.conf.cpu().numpy().astype(float),
            "cats": np.array([cls_map[int(c)] for c in b.cls.cpu().numpy()], dtype=int),
        }
        if k > 0:                                            # pierwszy obraz = rozgrzewka
            times.append(sum(r.speed.values()))
    speed = float(np.mean(times)) if times else float("nan")
    print(f"[PRED] średni czas na obraz: {speed:.1f} ms (pre+inference+post)")
    return preds, speed


# ---------------------------------------------------------------- geometria
def box_area(b):
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def in_range(areas, rng):
    return (areas >= rng[0]) & (areas < rng[1])


# ---------------------------------------------------------------- dopasowanie
def match_image(p_boxes, p_scores, g_boxes, g_ignore, p_area_ok, iou_thr):
    """
    Dopasowanie zachłanne w kolejności malejącej pewności (jak w COCO).
    Zwraca (status, iou) dla każdej predykcji: 1 = TP, 0 = FP, -1 = ignorowana.
    """
    n_p = len(p_boxes)
    status = np.zeros(n_p, dtype=int)
    ious_out = np.zeros(n_p)
    if n_p == 0:
        return status, ious_out
    order = np.argsort(-p_scores, kind="stable")
    ious = iou_matrix(p_boxes, g_boxes)
    used = np.zeros(len(g_boxes), dtype=bool)
    for i in order:
        best, best_iou = -1, iou_thr
        # najpierw GT nieignorowane, potem ignorowane
        for want_ignore in (False, True):
            for j in range(len(g_boxes)):
                if used[j] or g_ignore[j] != want_ignore:
                    continue
                if ious[i, j] >= best_iou:
                    best, best_iou = j, ious[i, j]
            if best >= 0:
                break
        if best >= 0:
            used[best] = True
            status[i] = -1 if g_ignore[best] else 1
            ious_out[i] = ious[i, best]
        else:
            status[i] = 0 if p_area_ok[i] else -1
    return status, ious_out


def per_image(gt, preds, cat, size, iou_thr):
    """{ścieżka: (scores, status, ious, n_gt)} dla jednej kategorii i przedziału wielkości."""
    rng = SIZE_RANGES[size]
    out = {}
    for path, g in gt.items():
        p = preds[path]
        gm = g["cats"] == cat
        pm = p["cats"] == cat
        g_boxes = g["boxes"][gm]
        p_boxes = p["boxes"][pm]
        p_scores = p["scores"][pm]
        k = g["area_scale"]
        g_ignore = ~in_range(box_area(g_boxes) * k, rng)
        p_area_ok = in_range(box_area(p_boxes) * k, rng)
        st, io = match_image(p_boxes, p_scores, g_boxes, g_ignore, p_area_ok, iou_thr)
        out[path] = (p_scores, st, io, int((~g_ignore).sum()))
    return out


def concat(items):
    """Łączy wyniki per_image wybranych obrazów -> (scores, status, ious, n_gt)."""
    items = list(items)
    if not items:
        return np.zeros(0), np.zeros(0, dtype=int), np.zeros(0), 0
    return (np.concatenate([i[0] for i in items]), np.concatenate([i[1] for i in items]),
            np.concatenate([i[2] for i in items]), sum(i[3] for i in items))


def collect(gt, preds, cat, size, iou_thr):
    """Zbiera (scores, status, ious, n_gt) dla jednej kategorii i przedziału wielkości."""
    return concat(per_image(gt, preds, cat, size, iou_thr).values())


def pr_curve(scores, status, n_gt):
    """
    Krzywa precyzji i czułości P(R) (wzór 1.8 w pracy) dla kolejnych progów pewności.
    Zwraca (recall, precision, precision_interp), gdzie precision_interp to
    P_interp(R) = max_{R~ >= R} P(R~)  (wzór 1.10).
    """
    keep = status >= 0
    scores, status = scores[keep], status[keep]
    if n_gt == 0 or len(scores) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(status[order] == 1)
    fp = np.cumsum(status[order] == 0)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    interp = np.maximum.accumulate(precision[::-1])[::-1]       # obwiednia (1.10)
    return recall, precision, interp


def average_precision(scores, status, n_gt, method="coco101"):
    """
    AP – pole pod krzywą P(R), liczone dyskretnie:
      coco101  – interpolacja w 101 punktach czułości 0, 0.01, ..., 1 (COCO, główna metryka),
      allpoint – suma pól prostokątów w punktach zmiany czułości (wzór 1.9 w pracy):
                 AP = sum_n (R_n - R_{n-1}) * P_interp(R_n).
    """
    if n_gt == 0:
        return float("nan")
    recall, _, interp = pr_curve(scores, status, n_gt)
    if len(recall) == 0:
        return 0.0
    if method == "allpoint":
        r = np.concatenate([[0.0], recall])
        return float(np.sum((r[1:] - r[:-1]) * interp))
    rec_pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rec_pts, side="left")
    prec_at = np.array([interp[i] if i < len(interp) else 0.0 for i in idx])
    return float(prec_at.mean())


def curves_vs_conf(scores, status, ious, n_gt):
    """Precision, Recall, F1 i średnie IoU trafień dla każdego progu z CONF_GRID (IoU=0.5)."""
    P, R, F, M, TP, FP, FN = [], [], [], [], [], [], []
    for c in CONF_GRID:
        sel = scores >= c
        tp = int(((status == 1) & sel).sum())
        fp = int(((status == 0) & sel).sum())
        fn = n_gt - tp
        p = tp / (tp + fp) if tp + fp > 0 else float("nan")          # (1.5)
        r = tp / (tp + fn) if n_gt > 0 else float("nan")              # (1.6)
        f = 2 * tp / (2 * tp + fp + fn) if n_gt > 0 else float("nan")  # (1.7)
        m = float(ious[(status == 1) & sel].mean()) if tp > 0 else float("nan")
        P.append(p); R.append(r); F.append(f); M.append(m)
        TP.append(tp); FP.append(fp); FN.append(n_gt - tp)
    keys = ("P", "R", "F1", "mIoU", "TP", "FP", "FN")
    return {k: np.array(v, dtype=float) for k, v in zip(keys, (P, R, F, M, TP, FP, FN))}


def value_at(curves, thr):
    i = int(np.argmin(np.abs(CONF_GRID - thr)))
    return {k: float(v[i]) for k, v in curves.items()}


def best_f1(curves):
    f1 = np.nan_to_num(curves["F1"], nan=-1.0)
    # przy remisie wybierany najwyższy próg (mniej fałszywych wykryć przy tym samym F1)
    i = int(np.flatnonzero(f1 == f1.max())[-1])
    return float(CONF_GRID[i]), {k: float(v[i]) for k, v in curves.items()}


def confusion_matrix(gt, preds, conf_thr, size, iou_thr=0.5):
    """
    Macierz pomyłek (wiersze = prawda, kolumny = predykcja): vehicle, person, tło.
    Dopasowanie niezależne od klasy, pary o najwyższym IoU >= iou_thr.
    W przedziale wielkości liczone są pary i braki (FN) dla GT z przedziału
    oraz niedopasowane predykcje (FP), których ramka jest w przedziale.
    """
    rng = SIZE_RANGES[size]
    cm = np.zeros((len(CATS) + 1, len(CATS) + 1), dtype=int)
    for path, g in gt.items():
        p = preds[path]
        keep = p["scores"] >= conf_thr
        pb, pc = p["boxes"][keep], p["cats"][keep]
        gb, gc = g["boxes"], g["cats"]
        g_in = in_range(box_area(gb) * g["area_scale"], rng)
        p_in = in_range(box_area(pb) * g["area_scale"], rng)
        ious = iou_matrix(pb, gb)
        pairs = np.argwhere(ious >= iou_thr)
        pairs = pairs[np.argsort(-ious[pairs[:, 0], pairs[:, 1]])] if len(pairs) else pairs
        mp = np.zeros(len(pb), dtype=bool)
        mg = np.zeros(len(gb), dtype=bool)
        for i, j in pairs:
            if mp[i] or mg[j]:
                continue
            mp[i] = mg[j] = True
            if g_in[j]:
                cm[gc[j], pc[i]] += 1
        for j in np.where(~mg & g_in)[0]:
            cm[gc[j], BG] += 1                     # FN: obiekt niewykryty
        for i in np.where(~mp & p_in)[0]:
            cm[BG, pc[i]] += 1                     # FP: wykrycie tła
    return cm


# ---------------------------------------------------------------- wykresy
def plot_metric(curves_by_label, key, title, path, best_marks=None):
    """Jedna metryka (P, R albo F1) w funkcji progu confidence; jedna linia na etykietę."""
    fig, ax = plt.subplots(figsize=(7, 5))
    drawn = 0
    for label, curves in curves_by_label.items():
        y = curves[key]
        if np.all(np.isnan(y)):
            continue
        mark = best_marks.get(label) if best_marks else None
        leg = f"{label}  (max {mark[1]:.3f} @ {mark[0]:.2f})" if mark else label
        line, = ax.plot(CONF_GRID, y, linewidth=2, label=leg)
        drawn += 1
        if mark:
            ax.scatter([mark[0]], [mark[1]], color=line.get_color(), zorder=5)
    if drawn == 0:
        plt.close(fig)
        return
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("próg confidence")
    ax.set_ylabel(key)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    if drawn > 1 or best_marks:
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cm(cm, row_labels, col_labels, title, path):
    """
    Macierz pomyłek (wiersze = stan rzeczywisty, kolumny = predykcja).
    Ostatni wiersz = brak obiektu (FP), ostatnia kolumna = brak detekcji (FN);
    komórka brak/brak (TN) nie istnieje w detekcji obiektów.
    """
    n = len(row_labels)
    fig, ax = plt.subplots(figsize=(1.7 * n + 1.8, 1.4 * n + 1.4))
    show = cm.astype(float)
    show[n - 1, n - 1] = np.nan
    vmax = np.nanmax(show) if np.any(show > 0) else 1
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=vmax)
    for i in range(n):
        for j in range(n):
            if i == n - 1 and j == n - 1:
                ax.text(j, i, "–", ha="center", va="center", color="gray")
                continue
            v = int(cm[i, j])
            ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                    color="white" if v > vmax * 0.5 else "black")
    ax.set_xticks(range(n), col_labels)
    ax.set_yticks(range(n), row_labels)
    ax.set_xlabel("predykcja")
    ax.set_ylabel("stan rzeczywisty")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr(pr_by_label, title, path):
    """
    Krzywa precyzji i czułości P(R) (rozdz. 1.4.5, wzór 1.8): linia ciągła = P_interp(R)
    (obwiednia, wzór 1.10), linia przerywana = surowa P(R). AP@0.5 w legendzie.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    drawn = 0
    for label, (rec, prec, interp, ap) in pr_by_label.items():
        if len(rec) == 0:
            continue
        r = np.concatenate([[0.0], rec])
        line, = ax.plot(r, np.concatenate([[interp[0]], interp]), linewidth=2,
                        label=f"{label}  (AP@0.5 = {ap:.3f})", drawstyle="steps-post")
        ax.plot(rec, prec, linewidth=0.8, linestyle="--", alpha=0.5, color=line.get_color())
        drawn += 1
    if drawn == 0:
        plt.close(fig)
        return
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("czułość (recall)")
    ax.set_ylabel("precyzja (precision)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ap_vs_iou(ap_by_label, title, path):
    """AP w funkcji progu IoU 0.50…0.95 – ilustracja wzoru 1.12 (mAP@50:95 = średnia)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    drawn = 0
    for label, aps in ap_by_label.items():
        aps = np.asarray(aps, dtype=float)
        if np.all(np.isnan(aps)):
            continue
        ax.plot(IOU_THRS, aps, marker="o", linewidth=2,
                label=f"{label}  (AP@0.5:0.95 = {np.nanmean(aps):.3f})")
        drawn += 1
    if drawn == 0:
        plt.close(fig)
        return
    ax.set_xticks(IOU_THRS)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("próg IoU τ")
    ax.set_ylabel("AP")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_speed_accuracy(summary, path):
    """Kompromis szybkość–dokładność (rozdz. 2.5.1: wariant m vs x): mAP vs czas na obraz."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, nm, mk in (("mAP50", "mAP@0.5", "o"), ("mAP50-95", "mAP@0.5:0.95", "s")):
        xs = [s["time_ms"] for s in summary.values()]
        ys = [s[key] for s in summary.values()]
        ax.scatter(xs, ys, marker=mk, s=60, label=nm)
        for m, x, y in zip(summary, xs, ys):
            if np.isfinite(x) and np.isfinite(y):
                ax.annotate(m, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("średni czas przetwarzania obrazu [ms] (pre + inferencja + post)")
    ax.set_ylabel("mAP (vehicle + person)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Dokładność a szybkość modeli detekcji", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bars(group_labels, series, title, path, ylabel="AP"):
    """Wykres słupkowy: grupy (np. rozmiary) × serie (np. AP50 / AP50-95 albo modele)."""
    x = np.arange(len(group_labels))
    k = max(1, len(series))
    width = 0.8 / k
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(group_labels) + 2), 5))
    for idx, (name, vals) in enumerate(series.items()):
        vals = np.array(vals, dtype=float)
        pos = x - 0.4 + width / 2 + idx * width
        bars = ax.bar(pos, np.nan_to_num(vals), width, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.01,
                    "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, group_labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_cm_json(cm, row_labels, col_labels, thr, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"conf": thr, "rows_gt": row_labels, "cols_pred": col_labels,
                   "matrix": np.asarray(cm).astype(int).tolist()}, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------- ewaluacja
def evaluate_category(gt, preds, ci, size):
    """Wszystkie metryki jednej kategorii w jednym przedziale wielkości."""
    ap_per_thr, curves, n_gt, n_pred, pr, ap50_all = [], None, 0, 0, None, float("nan")
    for t in IOU_THRS:
        s, st, io, n = collect(gt, preds, ci, size, t)
        ap_per_thr.append(average_precision(s, st, n))
        if t == 0.5:
            curves = curves_vs_conf(s, st, io, n)
            n_gt, n_pred = n, int((st >= 0).sum())
            pr = pr_curve(s, st, n)
            ap50_all = average_precision(s, st, n, method="allpoint")
    ap50 = ap_per_thr[0]
    ap5095 = float(np.mean(ap_per_thr)) if n_gt > 0 else float("nan")   # (1.12)
    b_thr, b = best_f1(curves)
    if n_gt == 0:
        b_thr = float("nan")
    return {"n_gt": n_gt, "n_pred": n_pred, "AP50": ap50, "AP50-95": ap5095,
            "AP50_allpoint": ap50_all, "AP_per_iou": ap_per_thr, "pr": pr,
            "curves": curves, "best_thr": b_thr, "best": b}


def single_class_cm(curves, thr):
    """Macierz 2×2 dla jednej kategorii: [[TP, FN], [FP, –]] przy progu thr (IoU ≥ 0.5)."""
    v = value_at(curves, thr)
    return np.array([[v["TP"], v["FN"]], [v["FP"], 0]], dtype=int)


def make_row(model_name, cat, size, res):
    b = res["best"]
    row = {
        "model": model_name, "category": cat, "size": size,
        "n_gt": res["n_gt"], "n_pred_conf>=0.001": res["n_pred"],
        "AP50": res["AP50"], "AP50-95": res["AP50-95"],
        "AP50_allpoint": res["AP50_allpoint"],
        "best_F1_conf": res["best_thr"],
        "P@bestF1": b["P"], "R@bestF1": b["R"], "F1@bestF1": b["F1"],
        "meanIoU@bestF1": b["mIoU"],
        "TP@bestF1": b["TP"], "FP@bestF1": b["FP"], "FN@bestF1": b["FN"],
    }
    for t in FIXED_THRS:
        v = value_at(res["curves"], t)
        row.update({f"P@{t}": v["P"], f"R@{t}": v["R"], f"F1@{t}": v["F1"],
                    f"meanIoU@{t}": v["mIoU"]})
    return row


def evaluate_model(gt, preds, model_name, out_dir):
    """
    Kolejność wyników:
      1. pojazdy – wszystkie rozmiary, potem small / medium / large
      2. osoby   – wszystkie rozmiary, potem small / medium / large
      3. zbiorcze – wykresy łączące wyniki policzone osobno
    """
    results, rows = {}, []

    # ---- 1 i 2: każda kategoria osobno, każdy rozmiar osobno
    for ci, cat in enumerate(CATS):
        print(f"[EVAL] {model_name}: {cat}")
        for size in SIZE_RANGES:
            res = evaluate_category(gt, preds, ci, size)
            results[(cat, size)] = res
            rows.append(make_row(model_name, cat, size, res))

            if res["n_gt"] == 0:
                print(f"[EVAL]   {cat}/{size}: brak obiektów GT – pomijam wykresy")
                continue

            d = os.path.join(out_dir, cat, size)
            os.makedirs(d, exist_ok=True)
            t = f"{model_name} – {cat} – {SIZE_TITLES[size]} (n_gt={res['n_gt']})"
            single = {cat: res["curves"]}
            mark = {cat: (res["best_thr"], res["best"]["F1"])}
            plot_metric(single, "P", f"Precision\n{t}", os.path.join(d, "precision.png"))
            plot_metric(single, "R", f"Recall\n{t}", os.path.join(d, "recall.png"))
            plot_metric(single, "F1", f"F1-Score\n{t}", os.path.join(d, "f1.png"), best_marks=mark)
            plot_pr({cat: (*res["pr"], res["AP50"])}, f"Krzywa PR (IoU ≥ 0.5)\n{t}",
                    os.path.join(d, "pr_curve.png"))
            plot_ap_vs_iou({cat: res["AP_per_iou"]}, f"AP w funkcji progu IoU\n{t}",
                           os.path.join(d, "ap_vs_iou.png"))

            rows_l, cols_l = [cat, CM_ROW_BG], [cat, CM_COL_BG]
            thrs = [("best_f1", res["best_thr"], f"najlepszy F1 – conf {res['best_thr']:.2f}")]
            thrs += [(f"{x:.2f}", x, f"conf {x:.2f}") for x in FIXED_THRS]
            for tag, thr, desc in thrs:
                cm = single_class_cm(res["curves"], thr)
                plot_cm(cm, rows_l, cols_l,
                        f"{model_name} – {cat} – {SIZE_TITLES[size]}\n{desc}, IoU ≥ 0.5",
                        os.path.join(d, f"confusion_matrix_{tag}.png"))
                save_cm_json(cm, rows_l, cols_l, thr, os.path.join(d, f"confusion_matrix_{tag}.json"))

    # ---- mAP = średnia AP kategorii, które mają GT w danym przedziale
    for size in SIZE_RANGES:
        valid = [results[(c, size)] for c in CATS if results[(c, size)]["n_gt"] > 0]
        rows.append({
            "model": model_name, "category": "mAP (vehicle+person)", "size": size,
            "n_gt": sum(r["n_gt"] for r in valid),
            "AP50": float(np.mean([r["AP50"] for r in valid])) if valid else float("nan"),
            "AP50-95": float(np.mean([r["AP50-95"] for r in valid])) if valid else float("nan"),
            "AP50_allpoint": (float(np.mean([r["AP50_allpoint"] for r in valid]))
                              if valid else float("nan")),
        })

    # ---- 3: wykresy zbiorcze
    print(f"[EVAL] {model_name}: wykresy zbiorcze")
    sdir = os.path.join(out_dir, "summary")
    os.makedirs(sdir, exist_ok=True)

    # 3a. jedna kategoria, wszystkie rozmiary na jednym wykresie
    for cat in CATS:
        by_size = {SIZE_TITLES[s]: results[(cat, s)]["curves"] for s in SIZE_RANGES
                   if results[(cat, s)]["n_gt"] > 0}
        if not by_size:
            continue
        marks = {SIZE_TITLES[s]: (results[(cat, s)]["best_thr"], results[(cat, s)]["best"]["F1"])
                 for s in SIZE_RANGES if results[(cat, s)]["n_gt"] > 0}
        for key, nm in (("P", "Precision"), ("R", "Recall"), ("F1", "F1-Score")):
            plot_metric(by_size, key, f"{nm} – {model_name} – {cat} wg rozmiaru",
                        os.path.join(sdir, f"{cat}_{nm.lower().split('-')[0]}_by_size.png"),
                        best_marks=marks if key == "F1" else None)
        plot_pr({SIZE_TITLES[s]: (*results[(cat, s)]["pr"], results[(cat, s)]["AP50"])
                 for s in SIZE_RANGES if results[(cat, s)]["n_gt"] > 0},
                f"Krzywa PR – {model_name} – {cat} wg rozmiaru",
                os.path.join(sdir, f"{cat}_pr_by_size.png"))

    # 3b. jeden rozmiar, obie kategorie na jednym wykresie + macierz 3×3
    for size in SIZE_RANGES:
        both = {c: results[(c, size)]["curves"] for c in CATS if results[(c, size)]["n_gt"] > 0}
        if not both:
            continue
        d = os.path.join(sdir, size)
        os.makedirs(d, exist_ok=True)
        marks = {c: (results[(c, size)]["best_thr"], results[(c, size)]["best"]["F1"]) for c in both}
        for key, nm in (("P", "Precision"), ("R", "Recall"), ("F1", "F1-Score")):
            plot_metric(both, key, f"{nm} – {model_name} – {SIZE_TITLES[size]}",
                        os.path.join(d, f"{nm.lower().split('-')[0]}_vehicle_person.png"),
                        best_marks=marks if key == "F1" else None)
        plot_pr({c: (*results[(c, size)]["pr"], results[(c, size)]["AP50"]) for c in both},
                f"Krzywa PR – {model_name} – {SIZE_TITLES[size]}",
                os.path.join(d, "pr_vehicle_person.png"))
        plot_ap_vs_iou({c: results[(c, size)]["AP_per_iou"] for c in both},
                       f"AP w funkcji progu IoU – {model_name} – {SIZE_TITLES[size]}",
                       os.path.join(d, "ap_vs_iou_vehicle_person.png"))
        main = "vehicle" if "vehicle" in both else next(iter(both))
        thrs = [("best_f1", marks[main][0], f"najlepszy F1 ({main}) – conf {marks[main][0]:.2f}")]
        thrs += [(f"{x:.2f}", x, f"conf {x:.2f}") for x in FIXED_THRS]
        for tag, thr, desc in thrs:
            cm = confusion_matrix(gt, preds, thr, size)
            plot_cm(cm, CM_ROWS, CM_COLS, f"{model_name} – {SIZE_TITLES[size]}\n{desc}, IoU ≥ 0.5",
                    os.path.join(d, f"confusion_matrix_{tag}.png"))
            save_cm_json(cm, CM_ROWS, CM_COLS, thr, os.path.join(d, f"confusion_matrix_{tag}.json"))

    # 3c. słupki AP50 / AP50-95 dla wszystkich kategorii i rozmiarów
    groups = [f"{c}\n{s}\nn={results[(c, s)]['n_gt']}" for c in CATS for s in SIZE_RANGES]
    plot_bars(groups,
              {"AP@0.5": [results[(c, s)]["AP50"] for c in CATS for s in SIZE_RANGES],
               "AP@0.5:0.95": [results[(c, s)]["AP50-95"] for c in CATS for s in SIZE_RANGES]},
              f"AP – {model_name}", os.path.join(sdir, "ap_summary.png"))

    return rows, results


def plot_comparison(all_results, out_dir):
    """Porównanie modeli po policzeniu wszystkiego osobno."""
    os.makedirs(out_dir, exist_ok=True)
    models = list(all_results)
    for cat in CATS:
        d = os.path.join(out_dir, cat)
        for size in SIZE_RANGES:
            by_model = {m: all_results[m][(cat, size)]["curves"] for m in models
                        if all_results[m][(cat, size)]["n_gt"] > 0}
            if not by_model:
                continue
            os.makedirs(d, exist_ok=True)
            marks = {m: (all_results[m][(cat, size)]["best_thr"],
                         all_results[m][(cat, size)]["best"]["F1"]) for m in by_model}
            base = f"{cat} – {SIZE_TITLES[size]}"
            for key, nm in (("P", "Precision"), ("R", "Recall"), ("F1", "F1-Score")):
                plot_metric(by_model, key, f"{nm} – {base}",
                            os.path.join(d, f"{size}_{nm.lower().split('-')[0]}.png"),
                            best_marks=marks if key == "F1" else None)
            plot_pr({m: (*all_results[m][(cat, size)]["pr"], all_results[m][(cat, size)]["AP50"])
                     for m in by_model}, f"Krzywa PR – {base}", os.path.join(d, f"{size}_pr.png"))
            plot_ap_vs_iou({m: all_results[m][(cat, size)]["AP_per_iou"] for m in by_model},
                           f"AP w funkcji progu IoU – {base}", os.path.join(d, f"{size}_ap_vs_iou.png"))

    first = all_results[models[0]]
    groups = [f"{c}\n{s}\nn={first[(c, s)]['n_gt']}" for c in CATS for s in SIZE_RANGES]
    for key, nm in (("AP50", "AP@0.5"), ("AP50-95", "AP@0.5:0.95")):
        plot_bars(groups, {m: [all_results[m][(c, s)][key] for c in CATS for s in SIZE_RANGES]
                           for m in models},
                  f"Porównanie modeli – {nm}", os.path.join(out_dir, f"{key}_comparison.png"),
                  ylabel=nm)
    best = {m: [all_results[m][(c, s)]["best"]["F1"] if all_results[m][(c, s)]["n_gt"] > 0
                else float("nan") for c in CATS for s in SIZE_RANGES] for m in models}
    plot_bars(groups, best, "Porównanie modeli – najlepszy F1",
              os.path.join(out_dir, "bestF1_comparison.png"), ylabel="F1")


# ---------------------------------------------------------------- wyniki wg rozdzielczości
def res_key(size):
    """Klucz grupy: rozdzielczość oryginalnego obrazu, np. '1920x1080'."""
    return f"{size[0]}x{size[1]}"


def per_resolution_eval(gt, all_preds, out_dir, imgsz):
    """
    Metryki (wszystkie rozmiary obiektów) osobno dla każdej rozdzielczości oryginalnego
    obrazu, czyli przed skalowaniem do wejścia modelu. Grupy posortowane od najmniejszej.
    """
    os.makedirs(out_dir, exist_ok=True)
    sizes = sorted({g["size"] for g in gt.values()}, key=lambda s: (s[0] * s[1], s))
    rows, table = [], {}
    for model, preds in all_preds.items():
        for ci, cat in enumerate(CATS):
            for size in sizes:
                sub = {p: g for p, g in gt.items() if g["size"] == size}
                res = evaluate_category(sub, preds, ci, "all")
                table[(model, cat, size)] = res
                b = res["best"]
                rows.append({
                    "model": model, "category": cat, "resolution": res_key(size),
                    "input_scale": imgsz / max(size),
                    "n_images": len(sub), "n_gt": res["n_gt"],
                    "AP50": res["AP50"], "AP50-95": res["AP50-95"],
                    "best_F1_conf": res["best_thr"], "F1@bestF1": b["F1"],
                    "P@bestF1": b["P"], "R@bestF1": b["R"], "meanIoU@bestF1": b["mIoU"],
                })
    write_csv(rows, os.path.join(out_dir, "per_resolution.csv"))

    models = list(all_preds)
    for cat in CATS:
        n_gt = {s: table[(models[0], cat, s)]["n_gt"] for s in sizes}
        used = [s for s in sizes if n_gt[s] > 0]
        if not used:
            continue
        groups = [f"{res_key(s)}\n×{imgsz / max(s):.2f}\nn={n_gt[s]}" for s in used]
        for key, nm in (("AP50", "AP@0.5"), ("AP50-95", "AP@0.5:0.95")):
            plot_bars(groups, {m: [table[(m, cat, s)][key] for s in used] for m in models},
                      f"{nm} wg rozdzielczości obrazu – {cat}",
                      os.path.join(out_dir, f"{cat}_{key}_per_resolution.png"), ylabel=nm)
        plot_bars(groups, {m: [table[(m, cat, s)]["best"]["F1"] for s in used] for m in models},
                  f"Najlepszy F1 wg rozdzielczości obrazu – {cat}",
                  os.path.join(out_dir, f"{cat}_bestF1_per_resolution.png"), ylabel="F1")
    return rows

# ---------------------------------------------------------------- tabela zbiorcza (jak tab. 2.9)
def model_summary(all_results, speeds, model_paths, n_images):
    """Najważniejsze liczby każdego modelu (wszystkie rozmiary obiektów)."""
    out = {}
    for m, res in all_results.items():
        v, p = res[("vehicle", "all")], res[("person", "all")]
        valid = [r for r in (v, p) if r["n_gt"] > 0]
        t = speeds.get(m, float("nan"))
        path = model_paths.get(m)
        out[m] = {
            "n_images": n_images, "n_gt_vehicle": v["n_gt"], "n_gt_person": p["n_gt"],
            "AP50_vehicle": v["AP50"], "AP50-95_vehicle": v["AP50-95"],
            "AP50_person": p["AP50"], "AP50-95_person": p["AP50-95"],
            "mAP50": float(np.mean([r["AP50"] for r in valid])) if valid else float("nan"),
            "mAP50-95": float(np.mean([r["AP50-95"] for r in valid])) if valid else float("nan"),
            "bestF1_conf_vehicle": v["best_thr"], "P_vehicle": v["best"]["P"],
            "R_vehicle": v["best"]["R"], "F1_vehicle": v["best"]["F1"],
            "mIoU_vehicle": v["best"]["mIoU"],
            "bestF1_conf_person": p["best_thr"], "P_person": p["best"]["P"],
            "R_person": p["best"]["R"], "F1_person": p["best"]["F1"],
            "time_ms": t, "fps": 1000.0 / t if t and np.isfinite(t) and t > 0 else float("nan"),
            "file_MB": os.path.getsize(path) / 2 ** 20 if path and os.path.isfile(path) else float("nan"),
        }
    return out


# (klucz, opis w tabeli, format: "pct" = procent z przecinkiem, "int", "f2", "f1")
SUMMARY_ROWS = [
    ("n_images", "Liczba obrazów", "int"),
    ("n_gt_vehicle", "Liczba pojazdów", "int"),
    ("n_gt_person", "Liczba pieszych", "int"),
    ("AP50_vehicle", "AP@50 – pojazdy", "pct"),
    ("AP50-95_vehicle", "AP@50:95 – pojazdy", "pct"),
    ("AP50_person", "AP@50 – piesi", "pct"),
    ("AP50-95_person", "AP@50:95 – piesi", "pct"),
    ("mAP50", "mAP@50", "pct"),
    ("mAP50-95", "mAP@50:95", "pct"),
    ("bestF1_conf_vehicle", "Próg pewności (najlepszy F1, pojazdy)", "f2"),
    ("P_vehicle", "Precyzja – pojazdy", "pct"),
    ("R_vehicle", "Czułość – pojazdy", "pct"),
    ("F1_vehicle", "F1 – pojazdy", "pct"),
    ("mIoU_vehicle", "Średnie IoU trafień – pojazdy", "f2"),
    ("bestF1_conf_person", "Próg pewności (najlepszy F1, piesi)", "f2"),
    ("P_person", "Precyzja – piesi", "pct"),
    ("R_person", "Czułość – piesi", "pct"),
    ("F1_person", "F1 – piesi", "pct"),
    ("time_ms", "Czas przetwarzania obrazu [ms]", "f1"),
    ("fps", "Liczba obrazów na sekundę", "f1"),
    ("file_MB", "Rozmiar pliku wag [MB]", "int"),
]


def fmt_pl(v, kind):
    """Format liczby jak w tekście pracy: przecinek dziesiętny, procenty z jednym miejscem."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if kind == "pct":
        s = f"{100 * v:.1f}" + r"\%"
    elif kind == "int":
        s = f"{int(round(v))}"
    elif kind == "f2":
        s = f"{v:.2f}"
    else:
        s = f"{v:.1f}"
    return s.replace(".", ",")


def write_summary_tables(summary, out_dir, imgsz):
    """models_summary.csv (liczby) i models_summary.tex (tabela booktabs do wklejenia w pracy)."""
    models = list(summary)
    write_csv([{"model": m, **summary[m]} for m in models], os.path.join(out_dir, "models_summary.csv"))
    esc = lambda s: s.replace("_", r"\_")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Wyniki modeli detekcji pojazdów i pieszych na zbiorze testowym "
        rf"(rozmiar wejścia {imgsz} px, dopasowanie przy IoU $\geq$ 0,5; precyzja, czułość i F1 "
        r"przy progu najlepszego F1)}",
        r"\label{tab:wyniki-detekcji-pojazdow}",
        r"\begin{tabular}{l" + "c" * len(models) + "}",
        r"\toprule",
        r"\textbf{Miara} & " + " & ".join(rf"\textbf{{{esc(m)}}}" for m in models) + r" \\",
        r"\midrule",
    ]
    for key, label, kind in SUMMARY_ROWS:
        lines.append(f"{label} & " + " & ".join(fmt_pl(summary[m][key], kind) for m in models) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out_dir, "models_summary.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def fmt(v):
    return "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter=";")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Ewaluacja modeli detekcji pojazdów")
    p.add_argument("--images", default=r"evaluation\images_ss_car_det_annotated\test\images")
    p.add_argument("--labels", default=None, help="domyślnie: ../labels obok images")
    p.add_argument("--data", default=None, help="data.yaml; domyślnie: ../../data.yaml od images")
    p.add_argument("--models", nargs="+",
                   default=sorted(glob.glob("models/yolo_models/car_det_models/*.pt")))
    p.add_argument("--out", default="evaluation/results_detection")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="np. 0 (GPU) albo cpu; domyślnie automatycznie")
    p.add_argument("--size-ref", choices=("input", "original"), default="input",
                   help="w jakich pikselach liczyć rozmiar obiektu: wejścia modelu albo oryginału")
    args = p.parse_args()

    images_dir = os.path.normpath(args.images)
    labels_dir = args.labels or os.path.join(os.path.dirname(images_dir), "labels")
    data_yaml = args.data or os.path.join(os.path.dirname(os.path.dirname(images_dir)), "data.yaml")
    if not args.models:
        raise SystemExit("Nie znaleziono modeli – podaj --models")

    gt = load_gt(images_dir, labels_dir, data_yaml)
    set_size_reference(gt, args.size_ref, args.imgsz)
    print(f"[GT] rozmiar obiektów liczony w pikselach: "
          f"{'wejścia modelu (imgsz=' + str(args.imgsz) + ')' if args.size_ref == 'input' else 'oryginału'}")
    os.makedirs(args.out, exist_ok=True)

    all_rows, all_results, all_preds, speeds, model_paths = [], {}, {}, {}, {}
    for model_path in args.models:
        name = os.path.splitext(os.path.basename(model_path))[0]
        model_paths[name] = model_path
        print(f"\n===== {name} =====")
        preds, speed = predict(model_path, list(gt), args.imgsz, args.device)
        speeds[name] = speed
        all_preds[name] = preds
        rows, results = evaluate_model(gt, preds, name, os.path.join(args.out, name))
        all_rows += rows
        all_results[name] = results

    print("\n[EVAL] porównanie modeli")
    plot_comparison(all_results, os.path.join(args.out, "comparison"))

    print("\n[EVAL] wyniki wg rozdzielczości obrazu")
    res_rows = per_resolution_eval(gt, all_preds, os.path.join(args.out, "per_resolution"),
                                   args.imgsz)

    # tabele: całość + osobno pojazdy i osoby
    write_csv(all_rows, os.path.join(args.out, "metrics.csv"))
    for cat in CATS:
        write_csv([r for r in all_rows if r["category"] == cat],
                  os.path.join(args.out, f"metrics_{cat}.csv"))

    # tabela zbiorcza modeli (dokładność + szybkość + rozmiar, jak tab. 2.6 / 2.9 w pracy)
    summary = model_summary(all_results, speeds, model_paths, len(gt))
    write_summary_tables(summary, args.out, args.imgsz)
    plot_speed_accuracy(summary, os.path.join(args.out, "comparison", "speed_vs_accuracy.png"))

    # progi najlepszego F1 – do przepisania w BEST_F1_CONF w eval_tracking.py / eval_parking.py
    with open(os.path.join(args.out, "best_f1_conf.json"), "w", encoding="utf-8") as f:
        json.dump({m: {"vehicle": s["bestF1_conf_vehicle"], "person": s["bestF1_conf_person"]}
                   for m, s in summary.items()}, f, indent=2)

    try:
        import torch
        import ultralytics
        env = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception:                                        # informacyjnie, nie blokuje wyników
        env = {}

    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump({"images": images_dir, "labels": labels_dir, "data": data_yaml,
                   "models": args.models, "imgsz": args.imgsz,
                   "device": args.device, "environment": env,
                   "ap_method": "COCO 101 punktów (AP50, AP50-95); AP50_allpoint = wzór 1.9",
                   "size_reference": args.size_ref,
                   "resolutions": {res_key(sz): sum(1 for g in gt.values() if g["size"] == sz)
                                   for sz in sorted({g["size"] for g in gt.values()},
                                                    key=lambda s: s[0] * s[1])},
                   "mean_time_ms_per_image": speeds,
                   "iou_thresholds_map": IOU_THRS.tolist(),
                   "size_ranges_px2": {k: list(v) for k, v in SIZE_RANGES.items()}},
                  f, indent=2, default=str)

    # podsumowanie w konsoli: najpierw pojazdy, potem osoby
    line = "=" * 100
    for cat in CATS:
        print(f"\n{line}\n{cat.upper()}")
        print(f"{'model':34} {'rozmiar':7} {'n_gt':>5} {'AP50':>6} {'AP50-95':>8} "
              f"{'bestF1':>7} {'@conf':>6} {'P':>6} {'R':>6} {'mIoU':>6}")
        for r in all_rows:
            if r["category"] != cat:
                continue
            print(f"{r['model'][:34]:34} {r['size']:7} {r['n_gt']:>5} {fmt(r['AP50']):>6} "
                  f"{fmt(r['AP50-95']):>8} {fmt(r['F1@bestF1']):>7} {fmt(r['best_F1_conf']):>6} "
                  f"{fmt(r['P@bestF1']):>6} {fmt(r['R@bestF1']):>6} {fmt(r['meanIoU@bestF1']):>6}")
    print(f"\n{line}\nmAP (średnia vehicle + person)")
    print(f"{'model':34} {'rozmiar':7} {'n_gt':>5} {'mAP50':>6} {'mAP50-95':>8} {'mAP50(1.9)':>10}")
    for r in all_rows:
        if r["category"].startswith("mAP"):
            print(f"{r['model'][:34]:34} {r['size']:7} {r['n_gt']:>5} {fmt(r['AP50']):>6} "
                  f"{fmt(r['AP50-95']):>8} {fmt(r['AP50_allpoint']):>10}")
    print(f"\n{line}\nSZYBKOŚĆ")
    for m, s in summary.items():
        print(f"{m[:34]:34} {s['time_ms']:7.1f} ms/obraz  {s['fps']:6.1f} obr./s  "
              f"plik {s['file_MB']:6.0f} MB  próg F1 (vehicle) {s['bestF1_conf_vehicle']:.2f}")
    print(f"\n{line}\nROZDZIELCZOŚĆ OBRAZU (AP@0.5, wszystkie rozmiary obiektów)")
    for cat in CATS:
        for r in res_rows:
            if r["category"] == cat:
                print(f"{r['model'][:30]:30} {cat:8} {r['resolution']:>10} "
                      f"skala x{r['input_scale']:.2f} obrazów={r['n_images']:>3} "
                      f"n_gt={r['n_gt']:>5} AP50={fmt(r['AP50'])} F1={fmt(r['F1@bestF1'])}")
    print(line)
    print(f"Tabele: {args.out}/metrics.csv, metrics_vehicle.csv, metrics_person.csv, "
          f"models_summary.csv, models_summary.tex, best_f1_conf.json, "
          f"per_resolution/per_resolution.csv")
    print(f"Wykresy: {args.out}/<model>/vehicle|person/<rozmiar>/, "
          f"{args.out}/<model>/summary/, {args.out}/comparison/")


if __name__ == "__main__":
    main()