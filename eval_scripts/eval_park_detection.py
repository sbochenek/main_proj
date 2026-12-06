#!/usr/bin/env python
# main_app/evaluation/eval_park_detection.py
"""
Ewaluacja modelu detekcji miejsc parkingowych (YOLO) na zbiorze z etykietami w formacie YOLO
– zgodna z ewaluacją detekcji pojazdów (eval_car_detection.py) i z rozdz. 1.4.5 pracy.

Wszystkie zdjęcia z katalogu danych (także z podkatalogów) są zbiorem testowym,
bez losowania i bez podziału na train/val/test.

Oceniane serie:
  * każda klasa modelu osobno (empty -> „Wolne”, occupied -> „Zajęte”),
  * wszystkie miejsca bez podziału na klasy – walidator parkowania nie rozróżnia klas
    (podrozdz. 2.5.2), więc o przydatności modelu w systemie decyduje ta seria.

Miary (numery wzorów z pracy):
  * AP@50 i AP@50:95 (COCO, interpolacja 101-punktowa; 1.8–1.12) oraz AP@50 wg wzoru 1.9
    (suma prostokątów w punktach zmiany czułości) – kolumna AP50_allpoint,
  * mAP@50 i mAP@50:95 = średnia AP klas (1.11),
  * precyzja, czułość, F1 = 2TP/(2TP+FP+FN) w funkcji progu pewności z krokiem 0,01 (1.5–1.7),
    próg najlepszego F1 oraz wartości przy progach --thresholds (domyślnie 0,25 / 0,4 / 0,5 / 0,75;
    0,4 to domyślny próg aplikacji – tylko w tabeli, nie na wykresach),
  * średnie IoU trafień (TP przy IoU ≥ 0,5) i jego histogram przy progu najlepszego F1,
  * macierz pomyłek 3×3 (Wolne, Zajęte, brak) przy progu najlepszego F1 miejsc bez podziału na klasy,
  * czas przetwarzania obrazu jak w aplikacji (batch 1, klatka w pamięci, po rozgrzewce).
Wszystko dla wszystkich obiektów oraz osobno dla małych (< 32²), średnich (32²–96²) i dużych (> 96²).
Obiekty GT spoza ocenianego przedziału są ignorowane, tak jak w pycocotools.

Pole obiektu (--size-ref):
  original (domyślnie) – piksele oryginalnego obrazu (definicja COCO, jak w rozdz. 3.1 pracy);
                         grupy zawierają te same obiekty dla każdego --imgsz,
  input                – pole po przeskalowaniu do wejścia modelu: area · (imgsz / max(szer, wys))².

Rozmiar wejścia (--imgsz): domyślnie 640, jak w aplikacji (yolo_detection.py). Można podać kilka
wartości, np. --imgsz 640 1280 – wtedy powstają też wykresy porównujące rozdzielczości.

Wykresy (PDF + PNG 300 dpi) wg wytycznych redakcyjnych (prof. Jajszczyk, sekcje D–F):
opisy po polsku od dużej litery, przecinek dziesiętny, jednostki w nawiasach kwadratowych,
zmienne kursywą, krój Times New Roman, jednolite grubości linii i kolory serii, serie
rozróżnione też kształtem znacznika (druk czarno-biały), bez tytułów (--titles je włącza).

Wyniki (domyślnie evaluation/results_park_detection/):
  imgsz_<N>/metrics.csv         wszystkie miary: przedział wielkości × seria
  imgsz_<N>/per_image.csv       TP / FP / FN każdego zdjęcia (do szukania porażek)
  imgsz_<N>/confusion_matrix.csv / .json
  imgsz_<N>/speed.json          czas przetwarzania
  imgsz_<N>/wykresy/            rysunki do pracy
  summary.csv / summary.tex     tabela zbiorcza (jak tab. 2.9), kolumna = rozmiar wejścia
  wykresy_porownanie/           porównanie rozmiarów wejścia (gdy --imgsz ma kilka wartości)
  run_info.json                 ustawienia, sprzęt, liczebności

Uruchomienie (z katalogu main_app):
    python evaluation/eval_park_detection.py
    python evaluation/eval_park_detection.py --imgsz 640 1280
    python evaluation/eval_park_detection.py --size-ref input --titles
"""

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator

try:
    import yaml
except ImportError:  # PyYAML jest zależnością ultralytics, ale na wszelki wypadek
    yaml = None


# --------------------------------------------------------------------------- #
# Konfiguracja
# --------------------------------------------------------------------------- #
DEFAULT_DATA = Path("evaluation/images_ss_park_annotated")
DEFAULT_WEIGHTS = Path("models/yolo_models/park_det_models/YOLO_DET_26_m_mixed_dataset.pt")
DEFAULT_OUT = Path("evaluation/results_park_detection")
APP_IMGSZ = 640                     # yolo_detection.py: self.imgsz
APP_CONF = 0.4                      # yolo_detection.py: self.park_conf (tylko do tabel i testu szybkości)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IOU_THRS = np.round(np.linspace(0.5, 0.95, 10), 2)     # progi IoU dla AP@50:95
CONF_GRID = np.round(np.linspace(0.0, 1.0, 101), 2)    # krok 0,01, jak w ewaluacji pojazdów

SIZE_RANGES = {
    "all":    (0.0, math.inf),
    "small":  (0.0, 32.0 ** 2),
    "medium": (32.0 ** 2, 96.0 ** 2),
    "large":  (96.0 ** 2, math.inf),
}
SIZE_PL = {"all": "Wszystkie", "small": "Małe", "medium": "Średnie", "large": "Duże"}
SIZE_RULE = {"all": "", "small": "< 32² px²", "medium": "32²–96² px²", "large": "> 96² px²"}

AGN = "agn"                                   # klucz serii „bez podziału na klasy”
AGN_LABEL = "Bez podziału na klasy"

# Synonimy nazw klas spotykane w publicznych zbiorach (np. PKLot: "space-empty").
CLASS_ALIASES = {
    "empty":    {"empty", "free", "vacant", "spaceempty", "emptyspace", "wolne", "wolnemiejsce"},
    "occupied": {"occupied", "taken", "full", "spaceoccupied", "occupiedspace", "zajete", "zajetemiejsce"},
}
CLASS_PL = {"empty": ("Wolne", "Wolne miejsce"), "occupied": ("Zajęte", "Zajęte miejsce")}

# kolor, znacznik – ta sama seria zawsze tak samo (cienka ciągła linia ze znacznikami)
STYLE = {
    "empty": ("#2e8b57", "o"),
    "occupied": ("#c0392b", "s"),
    AGN: ("#1f4e9c", "D"),
}
FALLBACK = [("#6a4c93", "^"), ("#d68910", "v"), ("#555555", "P")]
RUN_SHADES = ["////", None]                    # mniejsze wejście kreskowane, większe pełne
LW, MS, MARKEVERY, FONT_PT = 1.0, 3.5, 0.05, 10


# --------------------------------------------------------------------------- #
# Klasy
# --------------------------------------------------------------------------- #
def _norm(name) -> str:
    return re.sub(r"[\s\-_]+", "", str(name).strip().lower())


def canonical(name):
    n = _norm(name)
    for canon, aliases in CLASS_ALIASES.items():
        if n in aliases:
            return canon
    return None


def class_key(model_name):
    """Klucz stylu i nazwy: 'empty' / 'occupied' albo znormalizowana nazwa modelu."""
    return canonical(model_name) or _norm(model_name)


def class_label(model_name, long=False):
    c = canonical(model_name)
    if c in CLASS_PL:
        return CLASS_PL[c][1 if long else 0]
    s = str(model_name)
    return s[:1].upper() + s[1:]


def style_of(key):
    return STYLE.get(key, FALLBACK[sum(map(ord, key)) % len(FALLBACK)])


def _load_yaml_names(path: Path):
    try:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"[DATA] nie udało się wczytać {path}: {exc}")
        return None
    names = cfg.get("names") if isinstance(cfg, dict) else None
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return None


def find_dataset_names(root: Path):
    """Pliki .yaml/.yml z polem `names` w katalogu danych i nadrzędnym; różne listy -> błąd."""
    if yaml is None:
        raise SystemExit("[BŁĄD] Brak pakietu PyYAML (pip install pyyaml) – nie da się odczytać nazw klas.")
    paths = sorted({*root.rglob("*.yaml"), *root.rglob("*.yml"),
                    *root.parent.glob("data.yaml"), *root.parent.glob("data.yml")})
    found = [(p, n) for p in paths if (n := _load_yaml_names(p)) is not None]
    if not found:
        return None
    first_path, first_names = found[0]
    for p, n in found[1:]:
        if {k: _norm(v) for k, v in n.items()} != {k: _norm(v) for k, v in first_names.items()}:
            raise SystemExit(
                "[BŁĄD] Pliki yaml podają różne nazwy/kolejność klas:\n"
                + "\n".join(f"  {pp}: {nn}" for pp, nn in found)
                + "\nZostaw jeden właściwy plik albo wskaż go opcją --data-yaml."
            )
    return first_names, first_path


def build_class_map(ds_names, model_names):
    """ID klasy w etykietach -> ID klasy modelu, wyłącznie po nazwie (z synonimami)."""
    model_by_norm = {_norm(n): int(i) for i, n in model_names.items()}
    model_by_canon = {}
    for i, n in model_names.items():
        c = canonical(n)
        if c is not None:
            model_by_canon.setdefault(c, int(i))
    mapping = {}
    for ds_id, ds_name in ds_names.items():
        n = _norm(ds_name)
        if n in model_by_norm:
            mapping[int(ds_id)] = model_by_norm[n]
        elif canonical(ds_name) in model_by_canon:
            mapping[int(ds_id)] = model_by_canon[canonical(ds_name)]
    targets = {}
    for ds_id, m_id in mapping.items():
        targets.setdefault(m_id, []).append(ds_id)
    clashes = {model_names[m]: [ds_names[d] for d in ds] for m, ds in targets.items() if len(ds) > 1}
    if clashes:
        raise SystemExit(f"[BŁĄD] Kilka klas zbioru wskazuje na tę samą klasę modelu: {clashes}")
    return mapping


def print_class_map(ds_names, model_names, mapping, source):
    print(f"[KLASY] mapowanie po nazwie ({source}):")
    for ds_id, ds_name in sorted(ds_names.items()):
        if ds_id in mapping:
            m = mapping[ds_id]
            flag = "" if ds_id == m else "   <- inny numer w etykietach niż w modelu, przenumerowano"
            print(f"   etykieta {ds_id} '{ds_name}'  ->  model {m} '{model_names[m]}'{flag}")
        else:
            print(f"   etykieta {ds_id} '{ds_name}'  ->  brak w modelu (dozwolone tylko, gdy klasa nie ma obiektów)")


# --------------------------------------------------------------------------- #
# Dane i predykcje
# --------------------------------------------------------------------------- #
def find_images(root: Path):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def label_path_for(img: Path):
    """Plik etykiety: obok zdjęcia albo w strukturze .../images/... -> .../labels/..."""
    candidates = [img.with_suffix(".txt")]
    parts = list(img.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].lower() == "images":
            candidates.append(Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))
            break
    for c in candidates:
        if c.exists():
            return c
    return None


def read_labels(path, w, h, class_map, model_names, unmapped):
    """Etykiety YOLO (cls cx cy w h, znormalizowane; poligony -> prostokąt otaczający)."""
    boxes, classes = [], []
    if path is None:
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            vals = line.split()
            if not vals:
                continue
            cls = int(float(vals[0]))
            nums = np.array(vals[1:], dtype=float)
            if len(nums) == 4:
                cx, cy, bw, bh = nums
                x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            elif len(nums) >= 6 and len(nums) % 2 == 0:
                xs, ys = nums[0::2] * w, nums[1::2] * h
                x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            else:
                print(f"[DATA] pominięto błędną linię {path.name}:{line_no}: {line.strip()}")
                continue
            if class_map is not None:
                if cls not in class_map:
                    unmapped[cls] = unmapped.get(cls, 0) + 1
                    continue
                cls = class_map[cls]
            elif cls not in model_names:
                unmapped[cls] = unmapped.get(cls, 0) + 1
                continue
            boxes.append([max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)])
            classes.append(cls)
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0, dtype=int)
    return np.array(boxes, dtype=float), np.array(classes, dtype=int)


def collect_records(model, images, class_map, model_names, imgsz, args):
    """Predykcje modelu (próg 0,001 – pełne krzywe) + etykiety GT dla wszystkich zdjęć."""
    records, unmapped, missing_labels = [], {}, 0
    t0 = time.perf_counter()
    for start in range(0, len(images), args.batch):
        chunk = images[start:start + args.batch]
        results = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=args.min_conf,
                                iou=args.nms_iou, max_det=args.max_det, device=args.device,
                                verbose=False)
        for img, r in zip(chunk, results):
            h, w = r.orig_shape
            lbl = label_path_for(img)
            if lbl is None:
                missing_labels += 1
            gt_boxes, gt_cls = read_labels(lbl, w, h, class_map, model_names, unmapped)
            b = r.boxes
            pb = b.xyxy.cpu().numpy().astype(float).reshape(-1, 4)
            pc = b.conf.cpu().numpy().astype(float)
            pk = b.cls.cpu().numpy().astype(int)
            order = np.argsort(-pc, kind="mergesort")
            records.append({
                "name": str(img.relative_to(args.data)), "w": int(w), "h": int(h),
                "gt_boxes": gt_boxes, "gt_cls": gt_cls,
                "pred_boxes": pb[order], "pred_conf": pc[order], "pred_cls": pk[order],
            })
        done = min(start + args.batch, len(images))
        print(f"\r[PREDYKCJA imgsz={imgsz}] {done}/{len(images)} zdjęć "
              f"({time.perf_counter() - t0:.1f} s)", end="", flush=True)
    print()
    if missing_labels:
        print(f"[DATA] {missing_labels} zdjęć bez pliku etykiet – traktowane jako zdjęcia bez obiektów")
    if unmapped:
        raise SystemExit(f"[BŁĄD] W etykietach są klasy, których nie ma w modelu: {unmapped} "
                         f"(ID klasy: liczba obiektów). Klasy modelu: {model_names}.")
    return records


def set_size_reference(records, size_ref, imgsz):
    for rec in records:
        s = imgsz / max(rec["w"], rec["h"]) if size_ref == "input" else 1.0
        rec["area_scale"] = s * s


# --------------------------------------------------------------------------- #
# Geometria i dopasowanie
# --------------------------------------------------------------------------- #
def box_area(b):
    if len(b) == 0:
        return np.zeros(0)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def size_area(boxes, rec):
    return box_area(boxes) * rec.get("area_scale", 1.0)


def box_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def match_detections(ious, gt_ignore, pred_out, iou_thrs=IOU_THRS):
    """
    Dopasowanie COCO (zachłanne w kolejności malejącej pewności) dla jednej serii na jednym zdjęciu.
    ious (P, G) – predykcje posortowane malejąco wg pewności. Zwraca tp, ign, iou (P, T).
    """
    P, G = ious.shape
    T = len(iou_thrs)
    tp = np.zeros((P, T), dtype=bool)
    ign = np.zeros((P, T), dtype=bool)
    miou = np.zeros((P, T))
    if P == 0:
        return tp, ign, miou
    if G == 0:
        ign[:] = pred_out[:, None]
        return tp, ign, miou
    for t, thr in enumerate(iou_thrs):
        taken = np.zeros(G, dtype=bool)
        for p in range(P):
            row = ious[p]
            ok = ~taken & (row >= thr)
            if not ok.any():
                ign[p, t] = pred_out[p]          # FP liczony tylko w swoim przedziale
                continue
            cand = ok & ~gt_ignore               # pierwszeństwo dla ocenianych GT
            if not cand.any():
                cand = ok
            idx = np.flatnonzero(cand)
            g = idx[np.argmax(row[idx])]
            taken[g] = True
            if gt_ignore[g]:
                ign[p, t] = True
            else:
                tp[p, t] = True
                miou[p, t] = row[g]
    return tp, ign, miou


# --------------------------------------------------------------------------- #
# Miary
# --------------------------------------------------------------------------- #
def ap_coco101(rec, interp):
    rs = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(rec, rs, side="left")
    return float(np.where(idx < len(interp), interp[np.minimum(idx, len(interp) - 1)], 0.0).mean())


def ap_allpoint(rec, interp):
    """Wzór 1.9: suma (R_n − R_{n−1}) · P_interp(R_n)."""
    r = np.concatenate([[0.0], rec])
    return float(np.sum((r[1:] - r[:-1]) * interp))


def pr_from_hits(hits, n_gt):
    ctp, cfp = np.cumsum(hits), np.cumsum(~hits)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1)
    interp = np.maximum.accumulate(prec[::-1])[::-1]      # obwiednia (1.10)
    return rec, prec, interp


def eval_series(records, cls, lo, hi):
    """
    Wszystkie miary jednej serii w jednym przedziale wielkości.
    cls = ID klasy modelu albo None (wszystkie miejsca bez podziału na klasy).
    """
    T = len(IOU_THRS)
    confs, tps, igns, ious, n_gt = [], [], [], [], 0
    for rec in records:
        ga, pa = size_area(rec["gt_boxes"], rec), size_area(rec["pred_boxes"], rec)
        gm = np.ones(len(ga), bool) if cls is None else rec["gt_cls"] == cls
        pm = np.ones(len(pa), bool) if cls is None else rec["pred_cls"] == cls
        g_ign = ~((ga >= lo) & (ga < hi))
        p_out = ~((pa >= lo) & (pa < hi))
        tp, ign, miou = match_detections(box_iou(rec["pred_boxes"][pm], rec["gt_boxes"][gm]),
                                         g_ign[gm], p_out[pm])
        confs.append(rec["pred_conf"][pm])
        tps.append(tp)
        igns.append(ign)
        ious.append(miou)
        n_gt += int((~g_ign[gm]).sum())
    conf = np.concatenate(confs) if confs else np.zeros(0)
    tp = np.concatenate(tps) if tps else np.zeros((0, T), bool)
    ign = np.concatenate(igns) if igns else np.zeros((0, T), bool)
    miou = np.concatenate(ious) if ious else np.zeros((0, T))

    out = {"n_gt": n_gt, "n_pred": int((~ign[:, 0]).sum())}
    order = np.argsort(-conf, kind="mergesort")
    # AP dla każdego progu IoU
    aps = []
    for t in range(T):
        keep = ~ign[order, t]
        hits = tp[order, t][keep]
        if n_gt == 0:
            aps.append(np.nan)
        elif hits.size == 0:
            aps.append(0.0)
        else:
            r_, _, i_ = pr_from_hits(hits, n_gt)
            aps.append(ap_coco101(r_, i_))
    out["AP_per_iou"] = np.array(aps)
    out["AP50"] = float(aps[0])
    out["AP50-95"] = float(np.mean(aps)) if n_gt > 0 else float("nan")

    # krzywa PR, AP wg wzoru 1.9 i krzywe od progu pewności – IoU ≥ 0,5
    keep = ~ign[order, 0]
    c, h, io = conf[order][keep], tp[order, 0][keep], miou[order, 0][keep]
    if n_gt > 0 and h.size:
        out["pr"] = pr_from_hits(h, n_gt)
        out["AP50_allpoint"] = ap_allpoint(out["pr"][0], out["pr"][2])
    else:
        out["pr"] = (np.zeros(0), np.zeros(0), np.zeros(0))
        out["AP50_allpoint"] = float("nan") if n_gt == 0 else 0.0

    ctp = np.concatenate([[0], np.cumsum(h)]).astype(float)
    cfp = np.concatenate([[0], np.cumsum(~h)]).astype(float)
    ciou = np.concatenate([[0.0], np.cumsum(io * h)])
    k = np.searchsorted(-c, -CONF_GRID, side="right")         # liczba predykcji z pewnością ≥ próg
    TP, FP = ctp[k], cfp[k]
    FN = n_gt - TP
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(TP + FP > 0, TP / (TP + FP), np.nan)                       # (1.5)
        R = TP / n_gt if n_gt > 0 else np.full_like(TP, np.nan)                 # (1.6)
        F1 = 2 * TP / (2 * TP + FP + FN) if n_gt > 0 else np.full_like(TP, np.nan)   # (1.7)
        M = np.where(TP > 0, ciou[k] / TP, np.nan)
    out["curves"] = {"P": P, "R": R, "F1": F1, "mIoU": M, "TP": TP, "FP": FP, "FN": FN}

    f1 = np.nan_to_num(F1, nan=-1.0)
    bi = int(np.flatnonzero(f1 == f1.max())[-1])            # przy remisie najwyższy próg
    out["best_thr"] = float(CONF_GRID[bi]) if n_gt > 0 else float("nan")
    out["best"] = {key: float(v[bi]) for key, v in out["curves"].items()}
    out["tp_ious"] = io[h & (c >= CONF_GRID[bi])] if n_gt > 0 else np.zeros(0)
    return out


def value_at(curves, thr):
    i = int(np.argmin(np.abs(CONF_GRID - thr)))
    return {k: float(v[i]) for k, v in curves.items()}


def confusion_matrix(records, nc, thr, lo, hi, iou_thr):
    """
    Macierz pomyłek (wiersze = stan rzeczywisty, kolumny = predykcja, ostatni indeks = brak).
    Dopasowanie niezależne od klasy, zachłanne wg IoU (jak w ultralytics).
    """
    M = np.zeros((nc + 1, nc + 1), dtype=int)
    for rec in records:
        keep = rec["pred_conf"] >= thr
        pb, pc = rec["pred_boxes"][keep], rec["pred_cls"][keep]
        gb, gc = rec["gt_boxes"], rec["gt_cls"]
        ga, pa = size_area(gb, rec), size_area(pb, rec)
        g_in, p_in = (ga >= lo) & (ga < hi), (pa >= lo) & (pa < hi)
        ious = box_iou(gb, pb)
        g_used = np.zeros(len(gb), dtype=bool)
        p_used = np.zeros(len(pb), dtype=bool)
        if ious.size:
            gi, pi = np.nonzero(ious >= iou_thr)
            for o in np.argsort(-ious[gi, pi], kind="mergesort"):
                g, p = gi[o], pi[o]
                if g_used[g] or p_used[p]:
                    continue
                g_used[g] = p_used[p] = True
                if g_in[g]:
                    M[gc[g], pc[p]] += 1
        for g in np.flatnonzero(~g_used & g_in):
            M[gc[g], nc] += 1                      # FN: miejsce niewykryte
        for p in np.flatnonzero(~p_used & p_in):
            M[nc, pc[p]] += 1                      # FP: fałszywa detekcja
    return M


def per_image_report(records, nc, thr, iou_thr, path):
    """TP / FP / FN każdego zdjęcia (wszystkie obiekty, próg najlepszego F1) – do szukania porażek."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["zdjecie", "szer", "wys", "n_gt", "n_pred", "TP", "zla_klasa", "FP", "FN"])
        for rec in records:
            M = confusion_matrix([rec], nc, thr, 0.0, math.inf, iou_thr)
            tp = int(np.trace(M[:nc, :nc]))
            w.writerow([rec["name"], rec["w"], rec["h"], len(rec["gt_cls"]),
                        int((rec["pred_conf"] >= thr).sum()), tp, int(M[:nc, :nc].sum() - tp),
                        int(M[nc, :nc].sum()), int(M[:nc, nc].sum())])


# --------------------------------------------------------------------------- #
# Czas działania (jak w aplikacji)
# --------------------------------------------------------------------------- #
SPEED_KEYS = ("preprocess", "inference", "postprocess")


def speed_test(model, images, imgsz, args):
    """Batch 1, klatka już w pamięci (bez odczytu z dysku), próg pewności jak w aplikacji, po rozgrzewce."""
    try:
        import cv2
    except ImportError:
        print("[CZAS] brak OpenCV – test szybkości pominięty")
        return {}
    n = min(args.speed_test, len(images))
    frames = [f for f in (cv2.imread(str(p)) for p in images[:n]) if f is not None]
    if not frames:
        return {}
    kw = dict(imgsz=imgsz, conf=APP_CONF, iou=args.nms_iou, max_det=args.max_det,
              device=args.device, verbose=False)
    warmup = min(10, len(frames))
    for f in frames[:warmup]:
        model.predict(f, **kw)
    totals = {k: [] for k in SPEED_KEYS}
    for f in frames:
        r = model.predict(f, **kw)[0]
        for k in SPEED_KEYS:
            totals[k].append(float(r.speed.get(k, np.nan)))
    out = {k: float(np.nanmean(v)) for k, v in totals.items()}
    out["total_ms"] = sum(out[k] for k in SPEED_KEYS)
    out["fps"] = 1000.0 / out["total_ms"] if out["total_ms"] > 0 else None
    out.update({"n": len(frames), "warmup": warmup, "batch": 1, "conf": APP_CONF, "imgsz": imgsz})
    return out


def environment(device_arg):
    info = {"device_arg": device_arg}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available() and str(device_arg).lower() != "cpu":
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import platform
        info["cpu"] = platform.processor() or platform.machine()
        info["python"] = platform.python_version()
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------- #
# Wykresy (wytyczne redakcyjne)
# --------------------------------------------------------------------------- #
def setup_style(font):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [font, "Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
        "xtick.labelsize": FONT_PT - 1, "ytick.labelsize": FONT_PT - 1, "legend.fontsize": FONT_PT - 1,
        "legend.frameon": True, "legend.framealpha": 0.9, "legend.edgecolor": "0.7",
        "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.6,
        "lines.linewidth": LW, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
    })


def pl(v, d=1):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",")


def pct(v, d=1):
    return "–" if v is None or not np.isfinite(v) else pl(100 * v, d) + "%"


def pct_axis(axis):
    axis.set_major_locator(MultipleLocator(0.2))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}"))


def frac_axis(axis, step=0.2, d=1):
    axis.set_major_locator(MultipleLocator(step))
    axis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, d)))


class Saver:
    def __init__(self, args):
        self.args = args

    def new(self, h_ratio=0.62, w_cm=None):
        w = (w_cm or self.args.width_cm) / 2.54
        return plt.subplots(figsize=(w, w * h_ratio))

    def save(self, fig, folder, name, title=None):
        if title and self.args.titles:
            fig.axes[0].set_title(title)
        folder.mkdir(parents=True, exist_ok=True)
        for ext in self.args.formats:
            fig.savefig(folder / f"{name}.{ext}", dpi=300 if ext == "png" else None)
        plt.close(fig)


def series_list(run):
    """[(klucz stylu, etykieta, wyniki)] – klasy, potem miejsca bez podziału na klasy."""
    out = [(class_key(run["names"][c]), class_label(run["names"][c]), run["res"][(c, "all")])
           for c in run["class_ids"] if run["res"][(c, "all")]["n_gt"] > 0]
    out.append((AGN, AGN_LABEL, run["res"][(AGN, "all")]))
    return out


def plot_pr(S, folder, items, title):
    """items: [(klucz stylu, etykieta, wyniki, kreskowanie_linii)]"""
    fig, ax = S.new()
    for key, label, r, ls in items:
        rec, _, interp = r["pr"]
        if len(rec) == 0:
            continue
        col, mk = style_of(key)
        ax.step(np.concatenate([[0.0], rec]), np.concatenate([[interp[0]], interp]), where="pre",
                color=col, ls=ls, lw=LW, marker=mk, ms=MS, markevery=MARKEVERY,
                label=f"{label} (AP@50 = {pct(r['AP50'])})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    pct_axis(ax.xaxis)
    pct_axis(ax.yaxis)
    ax.set_xlabel("Czułość [%]")
    ax.set_ylabel("Precyzja [%]")
    ax.legend(loc="lower left")
    S.save(fig, folder, title[0], title[1])


def plot_ap_vs_iou(S, folder, run, name):
    fig, ax = S.new()
    for key, label, r in series_list(run):
        col, mk = style_of(key)
        ax.plot(IOU_THRS, r["AP_per_iou"], color=col, lw=LW, marker=mk, ms=MS,
                label=f"{label} (AP@50:95 = {pct(r['AP50-95'])})")
    ax.set_xlim(0.48, 0.97)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_locator(FixedLocator(IOU_THRS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pl(v, 2)))
    pct_axis(ax.yaxis)
    ax.set_xlabel(r"Próg IoU $\tau$")
    ax.set_ylabel("AP [%]")
    ax.legend(loc="lower left")
    S.save(fig, folder, name, f"AP w funkcji progu IoU, wejście {run['imgsz']} px")


METRIC_PL = {"P": ("Precyzja [%]", "precyzja"), "R": ("Czułość [%]", "czulosc"),
             "F1": ("Miara F1 [%]", "f1")}


def plot_vs_conf(S, folder, run, key_m):
    ylabel, fname = METRIC_PL[key_m]
    fig, ax = S.new()
    for key, label, r in series_list(run):
        col, mk = style_of(key)
        y = r["curves"][key_m]
        if np.all(np.isnan(y)):
            continue
        lab = label
        if key_m == "F1" and np.isfinite(r["best_thr"]):
            lab = f"{label} (maks. {pct(r['best']['F1'])} przy {pl(r['best_thr'], 2)})"
        ax.plot(CONF_GRID, y, color=col, lw=LW, marker=mk, ms=MS, markevery=MARKEVERY, label=lab)
        if key_m == "F1" and np.isfinite(r["best_thr"]):
            ax.plot([r["best_thr"]], [r["best"]["F1"]], marker=mk, color=col, ms=6, ls="none",
                    markeredgecolor="white", markeredgewidth=0.8, zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    frac_axis(ax.xaxis)
    pct_axis(ax.yaxis)
    ax.set_xlabel("Próg pewności")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right" if key_m == "P" else "lower left")
    S.save(fig, folder, f"{fname}_od_progu_{run['imgsz']}",
           f"{ylabel.split(' [')[0]} w funkcji progu pewności, wejście {run['imgsz']} px")


def grouped_bars(ax, n_groups, series):
    """series: [(etykieta, wartości, kolor, kreskowanie, przezroczystość)]"""
    k = len(series)
    width = 0.84 / k
    x = np.arange(n_groups)
    for i, (label, vals, color, hatch, alpha) in enumerate(series):
        vals = np.asarray(vals, dtype=float)
        bars = ax.bar(x - 0.42 + width / 2 + i * width, np.nan_to_num(vals), width, label=label,
                      color=color, alpha=alpha, hatch=hatch,
                      edgecolor=color if hatch else "white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.012,
                    "–" if np.isnan(v) else f"{100 * v:.0f}", ha="center", va="bottom",
                    fontsize=FONT_PT - 3, rotation=90 if k > 4 else 0)
    return x


def size_ticks(ax, x, n_by_size):
    ax.set_xticks(x, [SIZE_PL[s] + (f" ({SIZE_RULE[s]})" if SIZE_RULE[s] else "")
                      + f"\n$n$ = {n_by_size[s]}" for s in SIZE_RANGES])
    ax.tick_params(axis="x", length=0)


def plot_ap_by_size(S, folder, run, metric="AP50"):
    sizes = list(SIZE_RANGES)
    series = []
    for c in run["class_ids"]:
        if run["res"][(c, "all")]["n_gt"] == 0:
            continue
        col, _ = style_of(class_key(run["names"][c]))
        series.append((class_label(run["names"][c]), [run["res"][(c, s)][metric] for s in sizes],
                       col, None, 1.0))
    col, _ = style_of(AGN)
    series.append((AGN_LABEL, [run["res"][(AGN, s)][metric] for s in sizes], col, None, 1.0))
    fig, ax = S.new(h_ratio=0.5)
    x = grouped_bars(ax, len(sizes), series)
    size_ticks(ax, x, {s: run["res"][(AGN, s)]["n_gt"] for s in sizes})
    ax.set_ylim(0, 1.1)
    pct_axis(ax.yaxis)
    ax.set_ylabel(("AP@50" if metric == "AP50" else "AP@50:95") + " [%]")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=len(series), frameon=False)
    S.save(fig, folder, f"{metric.lower().replace('-', '_')}_wg_wielkosci_{run['imgsz']}",
           f"AP wg wielkości miejsc, wejście {run['imgsz']} px")


def plot_iou_hist(S, folder, run):
    r = run["res"][(AGN, "all")]
    ious = r["tp_ious"]
    fig, ax = S.new()
    col, _ = style_of(AGN)
    if len(ious):
        ax.hist(ious, bins=np.linspace(0.5, 1.0, 26), color=col, alpha=0.85, edgecolor="white",
                linewidth=0.6)
        ax.axvline(float(np.mean(ious)), color="0.15", lw=1.0, ls="--",
                   label=f"Średnie IoU = {pl(float(np.mean(ious)), 2)}")
        ax.legend(loc="upper left")
    ax.set_xlim(0.5, 1.0)
    frac_axis(ax.xaxis, 0.05, 2)
    ax.set_xlabel("IoU dopasowanej pary (predykcja – obiekt referencyjny)")
    ax.set_ylabel("Liczba par")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))       # liczności – tylko liczby całkowite
    ax.grid(axis="x", visible=False)
    S.save(fig, folder, f"histogram_iou_{run['imgsz']}",
           f"IoU trafień przy progu {pl(r['best_thr'], 2)}, wejście {run['imgsz']} px")


def plot_confusion(S, folder, run, M, thr):
    nc = M.shape[0] - 1
    rows = [class_label(run["names"].get(c, str(c)), long=True) for c in range(nc)] + ["Brak obiektu"]
    cols = [class_label(run["names"].get(c, str(c)), long=True) for c in range(nc)] + ["Brak detekcji"]
    n = nc + 1
    fig, ax = S.new(h_ratio=0.75, w_cm=min(S.args.width_cm, 12))
    show = M.astype(float)
    show[n - 1, n - 1] = np.nan
    vmax = np.nanmax(show) if np.nanmax(show) > 0 else 1
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=vmax)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            if i == n - 1 and j == n - 1:
                ax.text(j, i, "–", ha="center", va="center", color="0.4")
                continue
            v = int(M[i, j])
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > 0.55 * vmax else "black")
    ax.set_xticks(range(n), cols)
    ax.set_yticks(range(n), rows)
    ax.tick_params(length=0)
    ax.set_xlabel("Predykcja")
    ax.set_ylabel("Stan rzeczywisty")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Liczba obiektów")
    cb.outline.set_linewidth(0.5)
    S.save(fig, folder, f"macierz_pomylek_{run['imgsz']}",
           f"Macierz pomyłek, wejście {run['imgsz']} px, próg {pl(thr, 2)}, IoU $\\geq$ 0,5")


def plot_runs_ap_by_size(S, folder, runs, metric="AP50"):
    sizes = list(SIZE_RANGES)
    col, _ = style_of(AGN)
    series = []
    for k, run in enumerate(runs):
        last = k == len(runs) - 1
        series.append((f"Wejście {run['imgsz']} px", [run["res"][(AGN, s)][metric] for s in sizes],
                       col, None if last else "////", 1.0 if last else 0.45))
    fig, ax = S.new(h_ratio=0.5)
    x = grouped_bars(ax, len(sizes), series)
    size_ticks(ax, x, {s: runs[0]["res"][(AGN, s)]["n_gt"] for s in sizes})
    ax.set_ylim(0, 1.1)
    pct_axis(ax.yaxis)
    ax.set_ylabel(("AP@50" if metric == "AP50" else "AP@50:95") + " [%]")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=len(series), frameon=False)
    S.save(fig, folder, f"{metric.lower().replace('-', '_')}_wg_wielkosci_rozdzielczosci",
           "AP miejsc bez podziału na klasy wg wielkości i rozmiaru wejścia")


# --------------------------------------------------------------------------- #
# Tabele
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


def metric_rows(run, thresholds):
    rows = []
    keys = [(c, class_label(run["names"][c])) for c in run["class_ids"]] + [(AGN, AGN_LABEL)]
    for s in SIZE_RANGES:
        for key, label in keys:
            r = run["res"][(key, s)]
            b = r["best"]
            row = {"imgsz": run["imgsz"], "size": s, "series": label, "n_gt": r["n_gt"],
                   "n_pred_conf>=0.001": r["n_pred"], "AP50": r["AP50"], "AP50-95": r["AP50-95"],
                   "AP50_allpoint": r["AP50_allpoint"], "best_F1_conf": r["best_thr"],
                   "P@bestF1": b["P"], "R@bestF1": b["R"], "F1@bestF1": b["F1"],
                   "meanIoU@bestF1": b["mIoU"], "TP@bestF1": b["TP"], "FP@bestF1": b["FP"],
                   "FN@bestF1": b["FN"]}
            for t in thresholds:
                v = value_at(r["curves"], t)
                row.update({f"P@{t:g}": v["P"], f"R@{t:g}": v["R"], f"F1@{t:g}": v["F1"],
                            f"meanIoU@{t:g}": v["mIoU"]})
            rows.append(row)
        valid = [run["res"][(c, s)] for c in run["class_ids"] if run["res"][(c, s)]["n_gt"] > 0]
        rows.append({"imgsz": run["imgsz"], "size": s, "series": "mAP (średnia klas)",
                     "n_gt": sum(v["n_gt"] for v in valid),
                     "AP50": float(np.mean([v["AP50"] for v in valid])) if valid else float("nan"),
                     "AP50-95": float(np.mean([v["AP50-95"] for v in valid])) if valid else float("nan"),
                     "AP50_allpoint": (float(np.mean([v["AP50_allpoint"] for v in valid]))
                                       if valid else float("nan"))})
    return rows


def summary_values(run):
    a = run["res"][(AGN, "all")]
    valid = [run["res"][(c, "all")] for c in run["class_ids"] if run["res"][(c, "all")]["n_gt"] > 0]
    out = {"n_images": run["n_images"], "n_gt_all": a["n_gt"]}
    for c in run["class_ids"]:
        k = class_key(run["names"][c])
        out[f"n_gt_{k}"] = run["res"][(c, "all")]["n_gt"]
        out[f"AP50_{k}"] = run["res"][(c, "all")]["AP50"]
        out[f"AP50-95_{k}"] = run["res"][(c, "all")]["AP50-95"]
    out.update({
        "mAP50": float(np.mean([v["AP50"] for v in valid])) if valid else float("nan"),
        "mAP50-95": float(np.mean([v["AP50-95"] for v in valid])) if valid else float("nan"),
        "AP50_agn": a["AP50"], "AP50-95_agn": a["AP50-95"],
        "bestF1_conf": a["best_thr"], "P": a["best"]["P"], "R": a["best"]["R"],
        "F1": a["best"]["F1"], "mIoU": a["best"]["mIoU"],
    })
    app = value_at(a["curves"], APP_CONF)
    out.update({"P_app": app["P"], "R_app": app["R"], "F1_app": app["F1"],
                "time_ms": run["speed"].get("total_ms", float("nan")),
                "fps": run["speed"].get("fps") or float("nan")})
    return out


def summary_table_rows(run):
    rows = [("n_images", "Liczba obrazów", "int"), ("n_gt_all", "Liczba miejsc", "int")]
    for c in run["class_ids"]:
        k, lab = class_key(run["names"][c]), class_label(run["names"][c])
        rows.append((f"n_gt_{k}", f"– w tym {lab.lower()}", "int"))
    for c in run["class_ids"]:
        k, lab = class_key(run["names"][c]), class_label(run["names"][c])
        rows += [(f"AP50_{k}", f"AP@50 – {lab.lower()}", "pct"),
                 (f"AP50-95_{k}", f"AP@50:95 – {lab.lower()}", "pct")]
    rows += [
        ("mAP50", "mAP@50 (średnia klas)", "pct"), ("mAP50-95", "mAP@50:95 (średnia klas)", "pct"),
        ("AP50_agn", "AP@50 – bez podziału na klasy", "pct"),
        ("AP50-95_agn", "AP@50:95 – bez podziału na klasy", "pct"),
        ("bestF1_conf", "Próg najlepszego F1", "f2"), ("P", "Precyzja", "pct"),
        ("R", "Czułość", "pct"), ("F1", "F1", "pct"), ("mIoU", "Średnie IoU trafień", "f2"),
        ("P_app", f"Precyzja przy progu aplikacji ({pl(APP_CONF, 1)})", "pct"),
        ("R_app", f"Czułość przy progu aplikacji ({pl(APP_CONF, 1)})", "pct"),
        ("time_ms", "Czas przetwarzania obrazu [ms]", "f1"),
    ]
    return rows


def fmt_tex(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if kind == "pct":
        return pl(100 * v, 1)
    if kind == "int":
        return f"{int(round(v))}"
    return pl(v, 2 if kind == "f2" else 1)


def write_summary(runs, out_dir):
    vals = {r["imgsz"]: summary_values(r) for r in runs}
    write_csv([{"imgsz": k, **v} for k, v in vals.items()], out_dir / "summary.csv")
    spec = summary_table_rows(runs[0])
    head = " & ".join(rf"\textbf{{Wejście {r['imgsz']} pikseli}}" for r in runs)
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Wyniki modelu detekcji miejsc parkingowych na obrazach z~kamer miejskich "
        r"(dopasowanie przy IoU $\geq$ 0,5; precyzja, czułość i~F1 miejsc bez podziału na klasy "
        r"przy progu najlepszego F1; wartości AP, precyzji, czułości i~F1 w~[\%])}",
        r"\label{tab:wyniki_detekcji_miejsc}",
        r"\small",
        r"\renewcommand{\arraystretch}{1.3}",
        r"\begin{tabular}{l" + "c" * len(runs) + "}",
        r"\toprule",
        r"\textbf{Miara} & " + head + r" \\",
        r"\midrule",
    ]
    for key, label, kind in spec:
        lines.append(f"{label} & " + " & ".join(fmt_tex(vals[r['imgsz']].get(key), kind)
                                               for r in runs) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return vals


# --------------------------------------------------------------------------- #
# Przebieg
# --------------------------------------------------------------------------- #
def evaluate_run(model, images, class_map, model_names, imgsz, args, S):
    out = args.out / f"imgsz_{imgsz}"
    out.mkdir(parents=True, exist_ok=True)
    records = collect_records(model, images, class_map, model_names, imgsz, args)
    set_size_reference(records, args.size_ref, imgsz)
    class_ids = sorted(model_names)
    nc = max(model_names) + 1

    res = {}
    for s, (lo, hi) in SIZE_RANGES.items():
        for c in class_ids:
            res[(c, s)] = eval_series(records, c, lo, hi)
        res[(AGN, s)] = eval_series(records, None, lo, hi)
    speed = speed_test(model, images, imgsz, args) if args.speed_test > 0 else {}
    run = {"imgsz": imgsz, "names": model_names, "class_ids": class_ids, "res": res,
           "n_images": len(records), "speed": speed}

    thr = res[(AGN, "all")]["best_thr"]
    thr = thr if np.isfinite(thr) else 0.25
    M = confusion_matrix(records, nc, thr, 0.0, math.inf, args.cm_iou)
    labels_r = [model_names.get(c, str(c)) for c in range(nc)] + ["brak obiektu"]
    labels_c = [model_names.get(c, str(c)) for c in range(nc)] + ["brak detekcji"]
    with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["stan rzeczywisty \\ predykcja"] + labels_c)
        for lab, row in zip(labels_r, M):
            w.writerow([lab] + row.tolist())
    with open(out / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"conf": thr, "iou": args.cm_iou, "rows": labels_r, "cols": labels_c,
                   "matrix": M.tolist()}, f, ensure_ascii=False, indent=2)
    write_csv(metric_rows(run, args.thresholds), out / "metrics.csv")
    per_image_report(records, nc, thr, args.cm_iou, out / "per_image.csv")
    with open(out / "speed.json", "w", encoding="utf-8") as f:
        json.dump(speed, f, indent=2)

    figs = out / "wykresy"
    plot_pr(S, figs, [(k, l, r, "-") for k, l, r in series_list(run)],
            (f"krzywa_pr_{imgsz}", f"Krzywa precyzji i czułości, wejście {imgsz} px"))
    plot_ap_vs_iou(S, figs, run, f"ap_od_iou_{imgsz}")
    for k in ("F1", "P", "R"):
        plot_vs_conf(S, figs, run, k)
    plot_ap_by_size(S, figs, run, "AP50")
    plot_ap_by_size(S, figs, run, "AP50-95")
    plot_iou_hist(S, figs, run)
    plot_confusion(S, figs, run, M, thr)
    run["cm"], run["cm_thr"] = M, thr
    return run


def print_summary(runs, vals):
    line = "=" * 96
    for run in runs:
        print(f"\n{line}\nWEJŚCIE {run['imgsz']} px (wielkość obiektów: {run['size_ref']})")
        print(f"{'seria':28} {'rozmiar':9} {'n_gt':>5} {'AP50':>6} {'AP50-95':>8} {'próg':>5} "
              f"{'P':>6} {'R':>6} {'F1':>6} {'mIoU':>5}")
        keys = [(c, class_label(run["names"][c])) for c in run["class_ids"]] + [(AGN, AGN_LABEL)]
        for key, label in keys:
            for s in SIZE_RANGES:
                r = run["res"][(key, s)]
                b = r["best"]
                print(f"{label[:28]:28} {SIZE_PL[s]:9} {r['n_gt']:>5} {pl(r['AP50'], 3):>6} "
                      f"{pl(r['AP50-95'], 3):>8} {pl(r['best_thr'], 2):>5} {pl(b['P'], 3):>6} "
                      f"{pl(b['R'], 3):>6} {pl(b['F1'], 3):>6} {pl(b['mIoU'], 2):>5}")
        v = vals[run["imgsz"]]
        print(f"mAP@50 = {pct(v['mAP50'])}, mAP@50:95 = {pct(v['mAP50-95'])}; przy progu aplikacji "
              f"{pl(APP_CONF, 1)}: P = {pct(v['P_app'])}, R = {pct(v['R_app'])}; "
              f"czas {pl(v['time_ms'], 1)} ms/obraz")
    print(line)


def parse_args():
    ap = argparse.ArgumentParser(description="Ewaluacja modelu detekcji miejsc parkingowych (YOLO).")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="katalog ze zdjęciami i etykietami YOLO")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="plik wag .pt")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="katalog wyników")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[APP_IMGSZ],
                    help="rozmiar(y) wejścia modelu; domyślnie 640 jak w aplikacji, np. --imgsz 640 1280")
    ap.add_argument("--size-ref", choices=["original", "input"], default="original",
                    help="pole obiektu w pikselach oryginalnego obrazu (COCO) albo wejścia modelu")
    ap.add_argument("--min-conf", type=float, default=0.001, help="minimalna pewność predykcji (krzywe, AP)")
    ap.add_argument("--nms-iou", type=float, default=0.7, help="próg IoU dla NMS (modele z NMS)")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--cm-iou", type=float, default=0.5, help="próg IoU dopasowania w macierzy pomyłek")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.25, APP_CONF, 0.5, 0.75],
                    help="progi pewności, dla których w tabeli podawane są P / R / F1")
    ap.add_argument("--data-yaml", type=Path, default=None, help="plik yaml z nazwami klas zbioru")
    ap.add_argument("--assume-model-ids", action="store_true",
                    help="gdy brak yaml: przyjmij, że ID klas w etykietach = ID klas modelu")
    ap.add_argument("--batch", type=int, default=8, help="paczka przy zbieraniu predykcji (nie wpływa na miary)")
    ap.add_argument("--speed-test", type=int, default=50, help="liczba obrazów w teście szybkości; 0 = pomiń")
    ap.add_argument("--device", default=None, help="np. 0 (GPU) albo cpu; domyślnie automatycznie")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    ap.add_argument("--width-cm", type=float, default=15.0,
                    help="szerokość rysunku [cm]; ~15 na całą szerokość, ~7,5 do podrysunków obok siebie")
    ap.add_argument("--font", default="Times New Roman")
    ap.add_argument("--titles", action="store_true", help="tytuły na rysunkach (domyślnie bez)")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.data.is_dir():
        sys.exit(f"[BŁĄD] Brak katalogu danych: {args.data}")
    if not args.weights.is_file():
        sys.exit(f"[BŁĄD] Brak pliku wag: {args.weights}")
    images = find_images(args.data)
    if not images:
        sys.exit(f"[BŁĄD] Nie znaleziono zdjęć w {args.data}")
    print(f"[DATA] {len(images)} zdjęć (wszystkie użyte do testu, bez losowania)")

    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    model_names = {int(k): str(v) for k, v in model.names.items()}
    print(f"[MODEL] {args.weights.name}, klasy: {model_names}, imgsz z treningu: "
          f"{model.overrides.get('imgsz')}, w ewaluacji: {args.imgsz}")

    if args.data_yaml is not None:
        ds_names = _load_yaml_names(args.data_yaml)
        if ds_names is None:
            sys.exit(f"[BŁĄD] W {args.data_yaml} nie ma pola `names`.")
        yaml_path = args.data_yaml
    else:
        found = find_dataset_names(args.data)
        ds_names, yaml_path = found if found else (None, None)
    if ds_names is not None:
        class_map = build_class_map(ds_names, model_names)
        print_class_map(ds_names, model_names, class_map, yaml_path)
        if not class_map:
            sys.exit("[BŁĄD] Żadna klasa zbioru nie pasuje nazwą do klas modelu.")
    elif args.assume_model_ids:
        class_map = None
        print("[KLASY] brak pliku yaml – przyjęto ID etykiet = ID modelu (--assume-model-ids)")
    else:
        sys.exit(f"[BŁĄD] Nie znaleziono pliku yaml z nazwami klas w {args.data}. "
                 "Podaj --data-yaml albo świadomie --assume-model-ids.")

    setup_style(args.font)
    args.out.mkdir(parents=True, exist_ok=True)
    S = Saver(args)
    runs = []
    for imgsz in args.imgsz:
        run = evaluate_run(model, images, class_map, model_names, imgsz, args, S)
        run["size_ref"] = args.size_ref
        runs.append(run)

    vals = write_summary(runs, args.out)
    if len(runs) > 1:
        cmp_dir = args.out / "wykresy_porownanie"
        runs_sorted = sorted(runs, key=lambda r: r["imgsz"])
        plot_pr(S, cmp_dir, [(AGN, f"Wejście {r['imgsz']} px", r["res"][(AGN, "all")],
                              "-" if k == len(runs_sorted) - 1 else "--")
                             for k, r in enumerate(runs_sorted)],
                ("krzywa_pr_rozdzielczosci", "Krzywa PR miejsc bez podziału na klasy"))
        plot_runs_ap_by_size(S, cmp_dir, runs_sorted, "AP50")
        plot_runs_ap_by_size(S, cmp_dir, runs_sorted, "AP50-95")

    sizes_n = {s: {**{class_label(model_names[c]): runs[0]["res"][(c, s)]["n_gt"] for c in sorted(model_names)},
                   AGN_LABEL: runs[0]["res"][(AGN, s)]["n_gt"]} for s in SIZE_RANGES}
    res_count = {}
    for p in images:
        try:
            from PIL import Image
            with Image.open(p) as im:
                key = f"{im.size[0]}x{im.size[1]}"
            res_count[key] = res_count.get(key, 0) + 1
        except Exception:
            pass
    with open(args.out / "run_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "data": str(args.data), "weights": str(args.weights), "imgsz": args.imgsz,
            "size_reference": args.size_ref, "n_images": len(images),
            "classes": model_names, "class_names_source": str(yaml_path) if ds_names else None,
            "class_map_labels_to_model": ({int(k): int(v) for k, v in class_map.items()}
                                          if class_map is not None else "identity"),
            "objects_per_size": sizes_n, "resolutions": dict(sorted(res_count.items())),
            "iou_thresholds_map": IOU_THRS.tolist(), "conf_grid_step": 0.01,
            "app_conf": APP_CONF, "min_conf": args.min_conf, "cm_iou": args.cm_iou,
            "best_f1_conf_agnostic": {r["imgsz"]: r["cm_thr"] for r in runs},
            "speed": {r["imgsz"]: r["speed"] for r in runs},
            "environment": environment(args.device),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, ensure_ascii=False, indent=2, default=float)

    print_summary(runs, vals)
    print(f"[WYNIKI] {args.out}: summary.tex / summary.csv, imgsz_<N>/metrics.csv, imgsz_<N>/wykresy/")


if __name__ == "__main__":
    main()