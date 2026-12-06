#!/usr/bin/env python
# main_app/evaluation/eval_prediction.py
"""
Ewaluacja modułu predykcji ruchu (backend/predictions/predictions.py).

Oceniane są WYŁĄCZNIE metody z klasy Predictions aplikacji (lista Predictions.predictors):
    Kalman – stała prędkość (CV), UKF – CTRV (skręt), Stała prędkość (bez filtru).
Skrypt nie liczy żadnej predykcji sam. Każda metoda działa w osobnym obiekcie Predictions,
wywoływanym raz na klatkę metodą predict() – tak jak w aplikacji (także w klatkach bez
obiektów, bo licznik klatek odmierza przerwy w detekcji). Prognoza na horyzont H klatek
to pierwsze H punktów trajektorii Predictions.trajectories[id] (kolejne punkty to klatki
t+1, t+2, …). Parametry metod (okno regresji 1/3 s, usuwanie śladu po 1 s, krok UKF 1/f)
są takie jak w aplikacji, przeliczane z sekund na klatki według liczby klatek na sekundę
sekwencji (Predictions(fps=f)).

Liczony jest TYLKO błąd położenia środka ramki (podrozdz. 1.5.5, wzory 1.35–1.37):
    ADE = średnia z ||p^_{t+j} − p_{t+j}||, j = 1..H      [px]
    FDE = ||p^_{t+H} − p_{t+H}||                         [px]
    ADE_norm = ADE / d,  FDE_norm = FDE / d,  d – przekątna ramki odniesienia w chwili t.
Agregacja po próbkach: średnia (ADE, FDE z definicji), dodatkowo mediana i 90. percentyl FDE.

Położenia odniesienia: środki ramek z ręcznych adnotacji (eksport CVAT "MOT 1.1" w zipie
*_parkval_GT.zip w katalogu sekwencji – GT_ZIP_GLOB / --gt-zip-glob; odczyt funkcjami
eval_tracking.py), we współrzędnych pikselowych oryginalnej klatki. Próbka
(obiekt, t, H) jest oceniana tylko wtedy, gdy obiekt ma adnotację w każdej klatce t+1..t+H.

Horyzont: podawany w sekundach h, w klatkach H = round(h · f), f – liczba klatek na sekundę
sekwencji (seqinfo.ini albo plik wideo). Rzeczywisty czas H/f zapisywany jest w tabeli
tabela_horyzonty.tex i w summary.json – przy różnych f horyzont w sekundach jest ten sam,
a liczba klatek różna.

Ruch i postój – każda próbka (obiekt, t, H) jest klasyfikowana na podstawie odniesienia:
    ruch    – ||p_{t+H} − p_t|| > MOVE_FRAC · d,
    postój  – w przeciwnym razie.
Błąd położenia jest określony dla obu klas (także przy zerowym przemieszczeniu), więc wyniki
podawane są osobno dla ruchu i postoju. Miary oparte na wektorze przemieszczenia (kierunek,
stosunek prędkości) nie są liczone – dla postoju nie są określone.

Wejście predykcji (dwa warianty):
    gt       – ramki i identyfikatory z adnotacji (ocena samej metody predykcji),
    tracker  – wyjście detektora i trackera aplikacji (--weights); ślad w klatce t jest
               dopasowywany do odniesienia (algorytm węgierski, IoU ≥ MATCH_IOU), a prawdą
               jest przyszłość dopasowanego obiektu. Progi jak w eval_tracking.py (--mode).

Rozruch: próbka jest oceniana, gdy ślad ma co najmniej WARMUP_S sekund obserwacji (tyle,
ile okno regresji metody bez filtru), żeby wszystkie metody miały oszacowaną prędkość.
Wszystkie metody są oceniane na tym samym zbiorze próbek.

Wyniki (results_prediction/<wariant>/):
    metrics.csv, summary.json,
    tabela_ruch.tex, tabela_postoj.tex, tabela_horyzonty.tex, tabela_probki.tex,
    wykresy/  – błąd od horyzontu (ruch, postój), dystrybuanta FDE_norm, wyniki wg sekwencji,
    przyklady/ – trajektorie na wycinkach klatek + przyklady.txt (opisy do podpisów).

Dane domyślne: DEFAULT_DATA (sekwencja 10 kl./s 2026-11-21-14-11_1920_1080).

Uruchomienie (z katalogu main_app):
    python evaluation/eval_prediction.py
    python evaluation/eval_prediction.py --data D:\\inny\\katalog --gt-zip-glob "*_cars_GT.zip"
    python evaluation/eval_prediction.py --weights models/yolo_models/car_det_models/yolo26x.pt
    python evaluation/eval_prediction.py --horizons 0.5 1 2 3 --move-frac 0.1

Wymaga eval_tracking.py w tym samym katalogu (odczyt GT, cache detekcji, uruchamianie trackera).
"""

import argparse
import importlib.util
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.optimize import linear_sum_assignment


# =========================================================================== #
# KONFIGURACJA
# =========================================================================== #
HORIZONS_S = (0.5, 1.0, 2.0, 3.0)   # horyzonty [s]; H = round(h · f) klatek danej sekwencji
APP_HORIZON_S = 3.0                 # domyślny horyzont aplikacji (Predictions.horizon_s)
MOVE_FRAC = 0.10                    # ruch: ||p_{t+H} − p_t|| > MOVE_FRAC · d
WARMUP_S = 1 / 3                    # min. czas obserwacji śladu przed oceną (= cv_window_s)
MATCH_IOU = 0.5                     # wariant tracker: dopasowanie śladu do odniesienia w klatce t
TRACKER_DEFAULT = "ByteTrackTracker"
CDF_XMAX = 2.0                      # zakres osi dystrybuanty FDE_norm

N_EXAMPLES = 6                      # przykładowe obrazy na wariant (0 = brak)
EXAMPLE_QUANTILES = (0.10, 0.30, 0.50, 0.70, 0.90, 1.00)   # percentyle FDE_norm metody Kalman CV
EXAMPLE_STRIDE = 3                  # kandydaci co EXAMPLE_STRIDE klatek (pamięć)
PAST_S = 1.0                        # ile sekund przeszłości śladu rysować

STATES = ("ruch", "postoj")
STATE_LABEL = {"ruch": "pojazdy w ruchu", "postoj": "pojazdy stojące", "wszystkie": "wszystkie próbki"}
INPUT_LABEL = {"gt": "ślady z adnotacji", "tracker": "ślady z trackera"}

APP_ROOT = Path(__file__).resolve().parents[1]                     # main_app
DEFAULT_OUT = APP_ROOT / "evaluation" / "results_prediction"

# Dane predykcji: sekwencja 10 kl./s z GT śladów (eksport CVAT "MOT 1.1") w zipie *_parkval_GT.zip.
# Wartości nadpisują DEFAULT_DATA / GT_ZIP_GLOB z eval_tracking.py tylko w tym skrypcie.
DEFAULT_DATA = Path(r"D:\studia_main\7_inzynierka\GT_for_tracking\video_for_GT_10fps")
GT_ZIP_GLOB = "*_cars_GT.zip"

# Opis metod na rysunkach i w tabelach: klucz = stała klasy Predictions.
# (etykieta, kolor, znacznik, styl linii na przykładach, kreskowanie słupków)
METHOD_STYLE_BY_ATTR = {
    "KALMAN_CV": ("Kalman CV", "#1f4e9c", "o", "-", None),
    "UKF_CTRV": ("UKF CTRV", "#c0392b", "s", "--", "///"),
    "CONST_VEL": ("Stała prędkość", "#2e8b57", "^", ":", "..."),
}
C_GT, C_PAST = "#111111", "#e0a100"


# =========================================================================== #
# Moduły aplikacji
# =========================================================================== #
def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REQUIRED_E = ("Sequence", "find_sequences", "read_gt", "split_by_frame", "box_iou", "prepare_model",
              "detect_sequence", "run_tracker", "resolve_mode", "apply_thresholds", "load_tracking_module",
              "load_params", "load_best_f1_json", "setup_style", "Saver", "pl", "tex", "plural", "write_csv",
              "mlabel", "tlabel", "pct_axis")


def load_eval_module(explicit):
    p = explicit or Path(__file__).resolve().parent / "eval_tracking.py"
    if not p.is_file():
        sys.exit(f"[BŁĄD] Nie znaleziono {p} (albo podaj --eval-module).")
    mod = load_module(p, "eval_tracking_mod")
    missing = [f for f in REQUIRED_E if not hasattr(mod, f)]
    if missing:
        sys.exit(f"[BŁĄD] {p.name} nie ma {missing} – użyj aktualnej wersji eval_tracking.py.")
    print(f"[MODUŁ] ewaluacja śledzenia: {p}")
    return mod


def load_predictions_module(explicit):
    if explicit:
        cands = [explicit]
    else:
        cands = [p for p in sorted(APP_ROOT.rglob("predictions.py"))
                 if "evaluation" not in p.parts and "site-packages" not in p.parts
                 and "class Predictions" in p.read_text(encoding="utf-8", errors="ignore")]
    if not cands:
        sys.exit(f"[BŁĄD] Nie znaleziono predictions.py z klasą Predictions w {APP_ROOT} (--predictions-py).")
    print(f"[MODUŁ] predykcja: {cands[0]}")
    mod = load_module(cands[0], "app_predictions")
    probe = mod.Predictions(fps=30.0)
    if not hasattr(probe, "trajectories") or not hasattr(probe, "predictors"):
        sys.exit("[BŁĄD] Klasa Predictions nie ma atrybutów predictors / trajectories – zaktualizuj predictions.py.")
    return mod


def method_styles(P_mod):
    """{nazwa metody z Predictions: (etykieta, kolor, znacznik, linia, kreskowanie)} w kolejności z GUI."""
    P = P_mod.Predictions
    by_name = {getattr(P, a): s for a, s in METHOD_STYLE_BY_ATTR.items() if hasattr(P, a)}
    methods = list(P(fps=30.0).predictors)
    spare = iter([("#6a4c93", "D", "-.", "xxx"), ("#d68910", "v", "-", "\\\\")])
    out = {}
    for m in methods:
        out[m] = by_name.get(m) or (m, *next(spare))
    return out


# =========================================================================== #
# Pomocnicze
# =========================================================================== #
def centers(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.c_[(b[:, 0] + b[:, 2]) / 2.0, (b[:, 1] + b[:, 3]) / 2.0]


def diag(b):
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


def comma_fmt(d=None):
    """Formatter osi: przecinek dziesiętny i znak minus (−)."""
    def f(v, _):
        s = f"{v:g}" if d is None else f"{v:.{d}f}"
        return s.replace(".", ",").replace("-", "−")
    return FuncFormatter(f)


def make_detections(sv, ids, boxes):
    n = len(ids)
    return sv.Detections(xyxy=np.asarray(boxes, np.float32).reshape(-1, 4),
                         confidence=np.ones(n, np.float32),
                         class_id=np.zeros(n, int),
                         tracker_id=np.asarray(ids, int))


# =========================================================================== #
# Ewaluacja jednej sekwencji
# =========================================================================== #
def evaluate_sequence(seq_name, inp, obs_by_frame, n_frames, fps, horizons, truth, matcher, P_mod, methods,
                      sv, acc, cnt, args, examples=None, ex_hs=None):
    """
    obs_by_frame[f] = (ids, xyxy) – obserwacje podawane metodom predykcji w klatce f
    horizons        = [(h_s, H)] – horyzont w sekundach i w klatkach tej sekwencji
    truth           = {gid: {klatka: box}} – położenia odniesienia (adnotacje)
    matcher(f, ids, boxes) -> gid dla każdej obserwacji (−1 = brak dopasowania)
    """
    H_max = max(H for _, H in horizons)
    warmup = max(2, int(round(args.warmup_s * fps)))
    past_len = max(2, int(round(PAST_S * fps)))
    preds = {m: P_mod.Predictions(fps=fps, predictor=m, default_predictor=m) for m in methods}
    ref = preds[methods[0]]                     # ten sam cykl życia śladu we wszystkich metodach
    age, past = {}, {}

    for f in range(1, n_frames + 1):
        ids, boxes = obs_by_frame[f]
        ids = np.asarray(ids, int)
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        for tid in ids:
            if int(tid) not in ref.tracks:      # nowy albo usunięty ślad – metody startują od nowa
                age[int(tid)] = 0
                past[int(tid)] = []
        det = make_detections(sv, ids, boxes)
        for m in methods:                       # predykcja wyłącznie metodami z predictions.py
            preds[m].predict(det, {0: "vehicle"}, frames_ahead=H_max)
        if len(ids) == 0:
            continue
        cxy = centers(boxes)
        for k, tid in enumerate(ids):
            age[int(tid)] += 1
            past[int(tid)] = (past[int(tid)] + [cxy[k]])[-past_len:]

        gids = matcher(f, ids, boxes)
        for k, (tid, gid) in enumerate(zip(ids, gids)):
            tid, gid = int(tid), int(gid)
            if gid < 0:
                cnt[inp]["bez_dopasowania"] += 1
                continue
            if age[tid] < warmup:
                cnt[inp]["rozruch"] += 1
                continue
            tr = truth[gid]
            g0 = tr[f]
            c0 = centers(g0)[0]
            d0 = max(diag(g0), 1e-9)
            paths = {m: preds[m].trajectories.get(tid) for m in methods}
            if any(p is None or len(p) < H_max for p in paths.values()):
                cnt[inp]["brak_prognozy"] += 1
                continue
            for hs, H in horizons:
                if not all((f + j) in tr for j in range(1, H + 1)):
                    cnt[(inp, hs)]["bez_przyszlosci"] += 1
                    continue
                tbox = np.array([tr[f + j] for j in range(1, H + 1)])
                tc = centers(tbox)                               # p_{t+1} … p_{t+H}
                state = "ruch" if np.linalg.norm(tc[-1] - c0) > args.move_frac * d0 else "postoj"
                cnt[(inp, hs)][state] += 1
                rec_err = {}
                for m in methods:
                    err = np.linalg.norm(np.asarray(paths[m][:H], float) - tc, axis=1)
                    a = acc[(inp, state, m, hs)]
                    a["seq"].append(seq_name)
                    a["ade_px"].append(float(err.mean()))
                    a["fde_px"].append(float(err[-1]))
                    a["d"].append(d0)
                    rec_err[m] = float(err[-1])
                if examples is not None and state == "ruch" and hs == ex_hs and f % EXAMPLE_STRIDE == 0:
                    examples.append({
                        "seq": seq_name, "inp": inp, "t": f, "gid": gid, "hs": hs, "H": H, "fps": fps,
                        "d": d0, "past": np.array(past[tid]), "obs_box": boxes[k].copy(),
                        "true_path": np.vstack([c0, tc]), "true_box": np.asarray(tbox[-1], float),
                        "paths": {m: np.vstack([cxy[k], np.asarray(paths[m][:H], float)]) for m in methods},
                        "fde": rec_err,
                    })


# =========================================================================== #
# Agregacja
# =========================================================================== #
def _stat(x, fn):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(fn(x)) if x.size else float("nan")


def aggregate(a, mask):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    ade, fde = np.asarray(a["ade_px"])[mask], np.asarray(a["fde_px"])[mask]
    d = np.asarray(a["d"])[mask]
    ade_n, fde_n = ade / d, fde / d
    p90 = lambda x: np.percentile(x, 90)   # noqa: E731
    return {
        "n": n,
        "ADE_px": _stat(ade, np.mean), "FDE_px": _stat(fde, np.mean),
        "ADE_px_med": _stat(ade, np.median), "FDE_px_med": _stat(fde, np.median), "FDE_px_p90": _stat(fde, p90),
        "ADE_norm": _stat(ade_n, np.mean), "FDE_norm": _stat(fde_n, np.mean),
        "ADE_norm_med": _stat(ade_n, np.median), "FDE_norm_med": _stat(fde_n, np.median),
        "FDE_norm_p90": _stat(fde_n, p90),
    }


def merge(a1, a2):
    return {k: list(a1.get(k, [])) + list(a2.get(k, [])) for k in ("seq", "ade_px", "fde_px", "d")}


def build_table(acc, inp, methods, horizons_s, seq_names):
    table, rows = {}, []
    for state in STATES + ("wszystkie",):
        for hs in horizons_s:
            for m in methods:
                a = merge(acc[(inp, "ruch", m, hs)], acc[(inp, "postoj", m, hs)]) if state == "wszystkie" \
                    else acc[(inp, state, m, hs)]
                seqs = np.asarray(a["seq"], dtype=object)
                for s in list(seq_names) + ["COMBINED"]:
                    mask = np.ones(len(seqs), bool) if s == "COMBINED" else (seqs == s)
                    r = aggregate(a, mask)
                    table[(state, m, hs, s)] = r
                    rows.append({"wejscie": inp, "stan": state, "metoda": m, "horyzont_s": hs,
                                 "sekwencja": s, **r})
    return table, rows


# =========================================================================== #
# Tabele LaTeX
# =========================================================================== #
def table_errors_tex(E, table, methods, styles, horizons_s, state, caption, label, path):
    cols = [("ADE_px", 1), ("FDE_px", 1), ("ADE_norm", 3), ("FDE_norm", 3), ("FDE_norm_med", 3)]
    lines = [
        r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\small", r"\begin{tabular}{c l r r r r r r}", r"\toprule",
        r"$h$ [s] & Metoda & $n$ & ADE [px] & FDE [px] & $\mathrm{ADE}_{\mathrm{norm}}$ & "
        r"$\mathrm{FDE}_{\mathrm{norm}}$ & $\mathrm{FDE}_{\mathrm{norm}}$ (med.) \\",
        r"\midrule",
    ]
    for i, hs in enumerate(horizons_s):
        best = min((table[(state, m, hs, "COMBINED")].get("FDE_norm", np.inf) for m in methods),
                   default=np.inf)
        for j, m in enumerate(methods):
            r = table[(state, m, hs, "COMBINED")]
            h_cell = E.pl(hs, 1) if j == 0 else ""
            if not r.get("n"):
                lines.append(f"{h_cell} & {styles[m][0]} & 0 & – & – & – & – & – \\\\")
                continue
            cells = []
            for k, d in cols:
                s = E.tex(E.pl(r[k], d))
                if k == "FDE_norm" and np.isfinite(best) and abs(r[k] - best) < 1e-12:
                    s = rf"\textbf{{{s}}}"
                cells.append(s)
            lines.append(f"{h_cell} & {styles[m][0]} & {r['n']} & " + " & ".join(cells) + r" \\")
        if i < len(horizons_s) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_horizons_tex(E, seq_info, horizons_s, path):
    spec = "l r " + " ".join("r" for _ in horizons_s)
    head = " & ".join(rf"$h = {E.pl(h, 1)}$~s" for h in horizons_s)
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Horyzonty predykcji wyrażone w klatkach $H = \mathrm{round}(h \cdot f)$ "
             r"oraz odpowiadający im czas $H/f$}",
             r"\label{tab:predykcja_horyzonty}", r"\small", rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
             rf"Sekwencja & $f$ [kl./s] & {head} \\", r"\midrule"]
    for name, inf in seq_info.items():
        cells = []
        for h in horizons_s:
            hf = inf["horyzonty"][f"{h:g}"]
            cells.append(f"{hf['H']} ({E.pl(hf['czas_s'], 2)}~s)")
        name_tex = name.replace("_", r"\_")
        fps_tex = E.pl(inf["fps"], 0 if float(inf["fps"]).is_integer() else 2)
        lines.append(f"{name_tex} & {fps_tex} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table_samples_tex(E, counts, inp, horizons_s, path):
    c_in = counts[inp]
    lines = [r"\begin{table}[htbp]", r"\centering",
             rf"\caption{{Liczba próbek predykcji ({INPUT_LABEL[inp]})}}",
             rf"\label{{tab:predykcja_probki_{inp}}}", r"\small", r"\begin{tabular}{c r r r r}", r"\toprule",
             r"$h$ [s] & Ruch & Postój & Odsetek postoju [\%] & Bez pełnego odniesienia \\", r"\midrule"]
    for hs in horizons_s:
        c = counts[f"{inp}_{hs:g}s"]
        mv, st, nf = c.get("ruch", 0), c.get("postoj", 0), c.get("bez_przyszlosci", 0)
        share = E.pl(100 * st / (mv + st), 1) if mv + st else "–"
        lines.append(rf"{E.pl(hs, 1)} & {mv} & {st} & {share} & {nf} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    note = (f"% obserwacje pominięte niezależnie od horyzontu: rozruch śladu {c_in.get('rozruch', 0)}, "
            f"bez dopasowania do odniesienia {c_in.get('bez_dopasowania', 0)}")
    path.write_text("\n".join(lines) + "\n" + note + "\n", encoding="utf-8")


# =========================================================================== #
# Wykresy (bez tytułów – opis w podpisie rysunku w pracy)
# =========================================================================== #
def ylab(key):
    return {
        "ADE_norm": r"Średni $\mathrm{ADE}_{\mathrm{norm}}$",
        "FDE_norm": r"Średni $\mathrm{FDE}_{\mathrm{norm}}$",
        "ADE_px": "Średni ADE [px]",
        "FDE_px": "Średni FDE [px]",
    }[key]


def plot_vs_horizon(E, S, folder, table, methods, styles, horizons_s, state, key, name):
    fig, ax = S.new(h_ratio=0.6)
    any_data = False
    for m in methods:
        lab, col, mk, _, _ = styles[m]
        ys = [table[(state, m, hs, "COMBINED")].get(key, np.nan) for hs in horizons_s]
        any_data |= bool(np.isfinite(ys).any())
        ax.plot(horizons_s, ys, "-", color=col, marker=mk, ms=E.MS + 1, lw=E.LW, label=lab)
    if not any_data:
        plt.close(fig)
        return False
    ax.set_xlabel("Horyzont predykcji $h$ [s]")
    ax.set_ylabel(ylab(key))
    ax.set_xticks(horizons_s)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(comma_fmt())
    ax.yaxis.set_major_formatter(comma_fmt())
    ax.legend(loc="upper left")
    S.save(fig, folder, name)
    return True


def plot_cdf(E, S, folder, acc, inp, state, methods, styles, hs, name, xmax=CDF_XMAX):
    fig, ax = S.new(h_ratio=0.6)
    drawn = False
    for m in methods:
        a = acc[(inp, state, m, hs)]
        if not a["fde_px"]:
            continue
        v = np.sort(np.asarray(a["fde_px"]) / np.asarray(a["d"]))
        y = np.arange(1, len(v) + 1) / len(v)
        lab, col, mk, _, _ = styles[m]
        ax.plot(np.r_[0.0, v], np.r_[0.0, y], drawstyle="steps-post", color=col, lw=E.LW)
        # znaczniki w stałych odstępach osi x – rozróżnienie metod także w druku czarno-białym
        xs = np.linspace(0.1, xmax * 0.95, 8)
        ax.plot(xs, np.interp(xs, v, y, left=0.0, right=1.0), ls="none", marker=mk, ms=E.MS + 1, color=col)
        ax.plot([], [], "-", color=col, marker=mk, ms=E.MS + 1, label=lab)
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel(r"$\mathrm{FDE}_{\mathrm{norm}}$")
    ax.set_ylabel("Odsetek próbek [%]")
    ax.xaxis.set_major_formatter(comma_fmt())
    E.pct_axis(ax.yaxis, 0.2)
    ax.legend(loc="lower right")
    S.save(fig, folder, name)
    return True


def plot_per_sequence(E, S, folder, table, methods, styles, seq_names, state, hs, name):
    vals = {m: [table[(state, m, hs, s)].get("FDE_norm", np.nan) for s in seq_names] for m in methods}
    if not any(np.isfinite(v).any() for v in vals.values()):
        return False
    fig, ax = S.new(h_ratio=0.55)
    x = np.arange(len(seq_names))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        lab, col, _, _, hatch = styles[m]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, np.nan_to_num(vals[m]), w, color=col, alpha=0.85,
               hatch=hatch, edgecolor="white", linewidth=0.4, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels(seq_names, rotation=20 if len(seq_names) > 4 else 0,
                       ha="right" if len(seq_names) > 4 else "center")
    ax.set_xlabel("Sekwencja")
    ax.set_ylabel(ylab("FDE_norm"))
    ax.yaxis.set_major_formatter(comma_fmt())
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    S.save(fig, folder, name)
    return True


# =========================================================================== #
# Przykładowe obrazy
# =========================================================================== #
def select_examples(recs, ref_method, n):
    """Przykłady z różnych percentyli FDE_norm metody ref_method, każdy z innego pojazdu."""
    if not recs or n <= 0:
        return []
    recs = sorted(recs, key=lambda r: r["fde"][ref_method] / r["d"])
    qs = list(EXAMPLE_QUANTILES)[:n] if n <= len(EXAMPLE_QUANTILES) else list(np.linspace(0.05, 1.0, n))
    chosen, used = [], set()
    for q in qs:
        i0 = int(round(q * (len(recs) - 1)))
        for off in range(len(recs)):
            hit = next((i for i in (i0 - off, i0 + off)
                        if 0 <= i < len(recs) and (recs[i]["seq"], recs[i]["gid"]) not in used), None)
            if hit is not None:
                chosen.append(dict(recs[hit], quantile=q))
                used.add((recs[hit]["seq"], recs[hit]["gid"]))
                break
    return chosen


def read_frames(seq, wanted):
    import cv2
    wanted, out = set(wanted), {}
    if not wanted:
        return out
    last = max(wanted)
    for fno, frame in seq.frames():
        if fno in wanted:
            out[fno] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if fno >= last:
            break
    return out


def draw_example(ax, img, r, methods, styles, letter=None):
    pts = [r["past"].reshape(-1, 2), r["true_path"], r["obs_box"].reshape(2, 2), r["true_box"].reshape(2, 2)]
    pts += [r["paths"][m] for m in methods]
    pts = np.vstack(pts)
    h_img, w_img = img.shape[:2]
    bw = max(r["obs_box"][2] - r["obs_box"][0], r["obs_box"][3] - r["obs_box"][1])
    mg = 0.8 * bw + 30
    vx0, vy0 = pts[:, 0].min() - mg, pts[:, 1].min() - mg
    vx1, vy1 = pts[:, 0].max() + mg, pts[:, 1].max() + mg
    x0, y0 = max(0, int(vx0)), max(0, int(vy0))
    x1, y1 = min(w_img, int(vx1)), min(h_img, int(vy1))
    ax.set_facecolor("#3a3a3a")                       # obszar poza kadrem
    if x1 > x0 and y1 > y0:
        ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="bilinear")

    def box(b, color, ls, lw=1.2):
        ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                   edgecolor=color, linestyle=ls, linewidth=lw))

    box(r["obs_box"], C_PAST, "-")
    box(r["true_box"], "white", "-", 1.6)
    box(r["true_box"], C_GT, "-", 0.8)
    if len(r["past"]):
        ax.plot(r["past"][:, 0], r["past"][:, 1], "-", color=C_PAST, lw=1.6)
    ax.plot(r["true_path"][:, 0], r["true_path"][:, 1], "-", color="white", lw=3.2)
    ax.plot(r["true_path"][:, 0], r["true_path"][:, 1], "-", color=C_GT, lw=1.6)
    ax.scatter(*r["true_path"][-1], s=45, color=C_GT, edgecolors="white", linewidths=1.0, zorder=6, marker="*")
    for m in methods:
        lab, col, mk, ls, _ = styles[m]
        p = r["paths"][m]
        ax.plot(p[:, 0], p[:, 1], ls, color=col, lw=1.6)
        ax.scatter(*p[-1], s=34, color=col, edgecolors="white", linewidths=0.9, zorder=7, marker=mk)
    ax.set_xlim(vx0, vx1)
    ax.set_ylim(vy1, vy0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    if letter:
        ax.text(0.02, 0.97, letter, transform=ax.transAxes, va="top", ha="left",
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.85))


def legend_handles(methods, styles):
    h = [Line2D([], [], color=C_PAST, lw=1.6, label="Przeszłość śladu"),
         Line2D([], [], color=C_GT, lw=1.6, marker="*", ms=7, label="Trajektoria odniesienia")]
    for m in methods:
        lab, col, mk, ls, _ = styles[m]
        h.append(Line2D([], [], color=col, lw=1.6, ls=ls, marker=mk, ms=5, label=lab))
    return h


def describe_example(E, r, methods, styles, letter):
    errs = ", ".join(f"{styles[m][0]} {E.pl(r['fde'][m], 0)} px ({E.pl(r['fde'][m] / r['d'], 2)} d)"
                     for m in methods)
    q = "największa wartość" if r["quantile"] >= 0.999 else f"{int(round(r['quantile'] * 100))}. percentyl"
    return (f"{letter}) {r['seq']}, klatka {r['t']}, h = {E.pl(r['hs'], 1)} s (H = {r['H']} kl.), "
            f"{q} FDE_norm metody {styles[methods[0]][0]}; FDE: {errs}")


def save_examples(E, S, examples, seqs_by_name, inp, methods, styles, out_dir, n):
    chosen = select_examples([r for r in examples if r["inp"] == inp], methods[0], n)
    if not chosen:
        print(f"[PRZYKŁADY] {inp}: brak próbek w ruchu dla horyzontu przykładów")
        return
    ex_dir = out_dir / "przyklady"
    ex_dir.mkdir(parents=True, exist_ok=True)
    frames = {s: read_frames(seqs_by_name[s], [r["t"] for r in chosen if r["seq"] == s])
              for s in sorted({r["seq"] for r in chosen})}
    drawable = [r for r in chosen if r["t"] in frames.get(r["seq"], {})]
    letters = [chr(ord("a") + i) for i in range(len(drawable))]
    desc = []
    w_in = S.args.width_cm / 2.54
    for r, L in zip(drawable, letters):
        fig, ax = plt.subplots(figsize=(w_in * 0.6, w_in * 0.5))
        draw_example(ax, frames[r["seq"]][r["t"]], r, methods, styles)
        ax.legend(handles=legend_handles(methods, styles), loc="upper left", fontsize=E.FONT_PT - 3,
                  framealpha=0.85)
        q = "max" if r["quantile"] >= 0.999 else f"p{int(round(r['quantile'] * 100)):02d}"
        S.save(fig, ex_dir, f"{L}_{q}_{r['seq']}_kl{r['t']}")
        desc.append(describe_example(E, r, methods, styles, L))

    cols = min(3, len(drawable))
    rows = int(np.ceil(len(drawable) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(w_in, w_in / cols * 0.85 * rows + 0.5), squeeze=False)
    for ax, r, L in zip(axes.ravel(), drawable, letters):
        draw_example(ax, frames[r["seq"]][r["t"]], r, methods, styles, letter=f"{L})")
    for ax in axes.ravel()[len(drawable):]:
        ax.axis("off")
    fig.legend(handles=legend_handles(methods, styles), loc="lower center", ncol=min(5, 2 + len(methods)),
               frameon=False, fontsize=E.FONT_PT - 2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    S.save(fig, ex_dir, "zestawienie")
    (ex_dir / "przyklady.txt").write_text(
        "Ramki: żółta = obserwacja w chwili t, czarna = odniesienie w chwili t+H.\n" + "\n".join(desc) + "\n",
        encoding="utf-8")
    print(f"[PRZYKŁADY] {inp}: {len(drawable)} obrazów + zestawienie w {ex_dir}")


# =========================================================================== #
# Argumenty
# =========================================================================== #
def parse_args(E):
    ap = argparse.ArgumentParser(description="Ewaluacja predykcji ruchu – błąd położenia (ADE, FDE).")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="katalog sekwencji (albo katalog z wieloma sekwencjami)")
    ap.add_argument("--gt-zip-glob", default=GT_ZIP_GLOB,
                    help=f"wzorzec nazwy zipa z GT śladów w formacie MOT (domyślnie {GT_ZIP_GLOB})")
    ap.add_argument("--gt-source", choices=("zip", "dir"), default="zip")
    ap.add_argument("--horizons", type=float, nargs="+", default=list(HORIZONS_S), help="horyzonty h [s]")
    ap.add_argument("--move-frac", type=float, default=MOVE_FRAC,
                    help="próg ruchu: przemieszczenie odniesienia w horyzoncie / przekątna ramki")
    ap.add_argument("--warmup-s", type=float, default=WARMUP_S, help="min. czas obserwacji śladu [s]")
    ap.add_argument("--fps", type=float, default=None, help="wymuszone fps wszystkich sekwencji")
    ap.add_argument("--weights", type=Path, default=None, help="wagi detektora -> wariant z trackerem")
    ap.add_argument("--tracker", default=TRACKER_DEFAULT, choices=E.TRACKER_ORDER)
    ap.add_argument("--mode", choices=E.MODES, default="app",
                    help="progi detektora i trackera jak w eval_tracking.py (app / f1)")
    ap.add_argument("--imgsz", type=int, default=E.APP_IMGSZ)
    ap.add_argument("--app-det-conf", type=float, default=E.APP_DET_CONF)
    ap.add_argument("--det-conf", type=float, default=E.DET_CONF)
    ap.add_argument("--activation-thr", type=float, default=None)
    ap.add_argument("--high-conf-thr", type=float, default=None)
    ap.add_argument("--best-f1-json", type=Path, default=E.BEST_F1_JSON)
    ap.add_argument("--tracker-params", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-gt-input", action="store_true", help="pomiń wariant z wejściem z adnotacji")
    ap.add_argument("--examples", type=int, default=N_EXAMPLES, help="liczba przykładowych obrazów (0 = brak)")
    ap.add_argument("--example-horizon", type=float, default=APP_HORIZON_S,
                    help="horyzont [s] przykładów, dystrybuanty i wykresu wg sekwencji")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"])
    ap.add_argument("--width-cm", type=float, default=15.0, help="szerokość rysunku [cm]")
    ap.add_argument("--font", default="Times New Roman")
    ap.add_argument("--eval-module", type=Path, default=None)
    ap.add_argument("--predictions-py", type=Path, default=None)
    ap.add_argument("--tracking-py", type=Path, default=None)
    return ap.parse_args()


# =========================================================================== #
# Główna funkcja
# =========================================================================== #
def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--eval-module", type=Path, default=None)
    E = load_eval_module(pre.parse_known_args()[0].eval_module)
    args = parse_args(E)
    args.titles = False                         # rysunki bez tytułów – opis w podpisie w pracy
    # odczyt GT funkcjami eval_tracking.py, ale z zipów predykcji: inny wzorzec nazwy i bez wykluczeń
    # (GT_ZIP_EXCLUDE z eval_tracking.py może odrzucać nazwy z "parkval")
    E.GT_ZIP_GLOB = args.gt_zip_glob
    E.GT_ZIP_EXCLUDE = ()
    if not args.data.is_dir():
        sys.exit(f"[BŁĄD] Brak katalogu danych: {args.data}")
    import supervision as sv
    P_mod = load_predictions_module(args.predictions_py)
    styles = method_styles(P_mod)
    methods = list(styles)
    print(f"[METODY] {methods}")

    inputs = ([] if args.no_gt_input else ["gt"]) + (["tracker"] if args.weights else [])
    if not inputs:
        sys.exit("[BŁĄD] Brak wariantu do oceny (--no-gt-input bez --weights).")
    horizons_s = sorted(set(float(h) for h in args.horizons))
    ex_hs = min(horizons_s, key=lambda h: abs(h - args.example_horizon))

    seq_dirs = E.find_sequences(args.data, args.gt_source)
    if not seq_dirs:
        sys.exit(f"[BŁĄD] Nie znaleziono plików {args.gt_zip_glob} w {args.data}")
    print(f"[DATA] {E.plural(len(seq_dirs), 'sekwencja', 'sekwencje', 'sekwencji')} z GT ({args.gt_zip_glob}): {[d.name for d in seq_dirs]}")
    gt_args = SimpleNamespace(gt_class_names=None, gt_default_group="vehicle", min_vis=0.0, pedestrians=False)

    # --- wariant z trackerem: detektor + tracker z tymi samymi progami co eval_tracking.py ---
    trk_env = None
    if "tracker" in inputs:
        if not args.weights.is_file():
            sys.exit(f"[BŁĄD] Brak pliku wag: {args.weights}")
        args.cache_conf = min(E.DET_CONF, args.det_conf, args.app_det_conf)   # ten sam cache co eval_tracking
        args.pedestrians = False
        model, class_names, trk_groups, classes, det_tag = E.prepare_model(args, args.weights, ["vehicle"])
        tracking = E.load_tracking_module(args.tracking_py).Tracking_algorithms()
        thr = E.resolve_mode(args, args.mode, args.weights.stem, E.load_best_f1_json(args.best_f1_json))
        E.apply_thresholds(tracking, [args.tracker], thr)
        for name, p in E.load_params(args.tracker_params).items():
            if not tracking.update_config(name, p):
                sys.exit(f"[BŁĄD] Nieprawidłowe parametry dla {name}: {p}")
        trk_env = dict(model=model, class_names=class_names, trk_groups=trk_groups, classes=classes,
                       det_tag=det_tag, tracking=tracking, thr=thr)

    examples = [] if args.examples > 0 else None
    seqs_by_name, seq_info = {}, {}
    acc = defaultdict(lambda: defaultdict(list))
    cnt = defaultdict(lambda: defaultdict(int))
    t_all = time.perf_counter()
    for sd in seq_dirs:
        seq = E.Sequence(sd, args.gt_source)
        seqs_by_name[seq.name] = seq
        fps = args.fps or seq.fps_source
        if not fps:
            print(f"[DATA] {seq.name}: nieznane fps – przyjęto 30 (użyj --fps)")
            fps = 30.0
        gt = E.read_gt(seq, gt_args)
        n = seq.n_frames
        horizons = [(hs, max(1, int(round(hs * fps)))) for hs in horizons_s]
        valid = (~gt["ignore"]) & (gt["group"] == "vehicle")
        truth = defaultdict(dict)
        for fr, gid, box in zip(gt["frame"][valid], gt["id"][valid], gt["xyxy"][valid]):
            truth[int(gid)][int(fr)] = np.asarray(box, float)
        gt_by_frame = E.split_by_frame(gt["frame"][valid], gt["id"][valid], gt["xyxy"][valid], n_frames=n)
        seq_info[seq.name] = {
            "klatki": n, "fps": float(fps), "gt": seq.gt_origin, "pojazdy_gt": len(truth),
            "rozruch_klatki": max(2, int(round(args.warmup_s * fps))),
            "horyzonty": {f"{hs:g}": {"H": H, "czas_s": H / fps} for hs, H in horizons},
        }
        print(f"[SEKWENCJA] {seq.name}: {n} klatek, f = {fps:g} kl./s, H = "
              + ", ".join(f"{hs:g} s → {H} kl. ({H / fps:.3f} s)" for hs, H in horizons)
              + f", pojazdów {len(truth)}")

        if "gt" in inputs:
            t0 = time.perf_counter()
            evaluate_sequence(seq.name, "gt", gt_by_frame, n, fps, horizons, truth,
                              lambda f, ids, boxes: [int(i) for i in ids], P_mod, methods, sv, acc, cnt,
                              args, examples, ex_hs)
            print(f"[PREDYKCJA] {seq.name} / adnotacje: {time.perf_counter() - t0:.1f} s")

        if "tracker" in inputs:
            env = trk_env
            cache = E.DEFAULT_OUT / "_det_cache" / f"{seq.name}__{env['det_tag']}.npz"
            det = E.detect_sequence(env["model"], seq, env["classes"], args, cache)
            keep = det[2] >= env["thr"]["det_conf"] - 1e-9
            det = tuple(a[keep] for a in det)
            dets_by_frame = E.split_by_frame(det[0], det[1], det[2], det[3], n_frames=n)
            trk = E.run_tracker(env["tracking"], args.tracker, seq, dets_by_frame, env["class_names"], fps, sv)
            vmask = np.array([env["trk_groups"].get(int(c)) == "vehicle" for c in trk["cls"]], dtype=bool)
            trk_by_frame = E.split_by_frame(trk["frame"][vmask], trk["id"][vmask], trk["xyxy"][vmask], n_frames=n)

            def matcher(f, ids, boxes, _g=gt_by_frame):
                g_ids, g_box = _g[f]
                out = np.full(len(ids), -1, int)
                if len(g_ids) == 0 or len(ids) == 0:
                    return out
                iou = E.box_iou(np.asarray(boxes, float), np.asarray(g_box, float))
                r, c = linear_sum_assignment(-iou)
                ok = iou[r, c] >= MATCH_IOU
                out[r[ok]] = g_ids[c[ok]]
                return out

            t0 = time.perf_counter()
            evaluate_sequence(seq.name, "tracker", trk_by_frame, n, fps, horizons, truth, matcher, P_mod,
                              methods, sv, acc, cnt, args, examples, ex_hs)
            print(f"[PREDYKCJA] {seq.name} / {E.tlabel(args.tracker)}: {time.perf_counter() - t0:.1f} s")

    # --- wyniki dla każdego wariantu wejścia ---
    E.setup_style(args.font)
    S = E.Saver(args)
    base = args.out or DEFAULT_OUT
    seq_names = list(seq_info)
    for inp in inputs:
        if inp == "gt":
            run = "wejscie_adnotacje"
        else:
            run = f"wejscie_tracker_{args.weights.stem}_img{args.imgsz}_{E.tlabel(args.tracker)}_{E.MODE_DIR[args.mode]}"
        out_dir = base / (run + (f"_{args.tag}" if args.tag else ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        table, rows = build_table(acc, inp, methods, horizons_s, seq_names)
        E.write_csv(rows, out_dir / "metrics.csv")

        counts = {inp: dict(cnt[inp])}
        for hs in horizons_s:
            counts[f"{inp}_{hs:g}s"] = dict(cnt[(inp, hs)])
        cfg = {"horyzonty_s": horizons_s, "move_frac": args.move_frac, "rozruch_s": args.warmup_s,
               "metody": methods, "wejscie": inp, "odniesienie": "środki ramek z adnotacji (CVAT), piksele "
               "oryginalnej klatki", "horyzont_w_klatkach": "H = round(h * f)"}
        if inp == "tracker":
            cfg.update({"tracker": args.tracker, "wagi": str(args.weights), "imgsz": args.imgsz,
                        "progi": trk_env["thr"], "dopasowanie_iou": MATCH_IOU})
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump({"data": time.strftime("%Y-%m-%d %H:%M:%S"), "konfiguracja": cfg, "sekwencje": seq_info,
                       "liczba_probek": counts, "metryki": rows}, f, ensure_ascii=False, indent=2, default=float)

        sfx = "" if inp == "gt" else "_tracker"
        what = INPUT_LABEL[inp]
        table_errors_tex(E, table, methods, styles, horizons_s, "ruch",
                         f"Błąd położenia predykcji dla pojazdów w ruchu ({what})",
                         f"tab:predykcja_ruch{sfx}", out_dir / "tabela_ruch.tex")
        table_errors_tex(E, table, methods, styles, horizons_s, "postoj",
                         f"Błąd położenia predykcji dla pojazdów stojących ({what})",
                         f"tab:predykcja_postoj{sfx}", out_dir / "tabela_postoj.tex")
        table_horizons_tex(E, seq_info, horizons_s, out_dir / "tabela_horyzonty.tex")
        table_samples_tex(E, counts, inp, horizons_s, out_dir / "tabela_probki.tex")

        plots = out_dir / "wykresy"
        for state in STATES:
            for key in ("ADE_norm", "FDE_norm", "ADE_px", "FDE_px"):
                plot_vs_horizon(E, S, plots, table, methods, styles, horizons_s, state, key,
                                f"{key.lower()}_od_horyzontu_{state}")
            plot_cdf(E, S, plots, acc, inp, state, methods, styles, ex_hs,
                     f"dystrybuanta_fde_norm_{state}_h{ex_hs:g}".replace(".", "_"))
            if len(seq_names) > 1:
                plot_per_sequence(E, S, plots, table, methods, styles, seq_names, state, ex_hs,
                                  f"fde_norm_wg_sekwencji_{state}_h{ex_hs:g}".replace(".", "_"))
        if examples:
            save_examples(E, S, examples, seqs_by_name, inp, methods, styles, out_dir, args.examples)

        # --- konsola ---
        print(f"\n[PODSUMOWANIE] {what}; średnie z próbek; ruch: przemieszczenie > {args.move_frac:g} d")
        head = (f"{'stan':<7} {'h[s]':>5} {'metoda':<16} {'n':>7} {'ADE px':>8} {'FDE px':>8} "
                f"{'ADEn':>6} {'FDEn':>6} {'FDEn med':>8}")
        print(head + "\n" + "-" * len(head))
        for state in STATES:
            for hs in horizons_s:
                for m in methods:
                    r = table[(state, m, hs, "COMBINED")]
                    if not r.get("n"):
                        continue
                    print(f"{state:<7} {hs:>5g} {styles[m][0]:<16} {r['n']:>7} {r['ADE_px']:>8.1f} "
                          f"{r['FDE_px']:>8.1f} {r['ADE_norm']:>6.3f} {r['FDE_norm']:>6.3f} {r['FDE_norm_med']:>8.3f}")
        c_in = cnt[inp]
        print(f"pominięte obserwacje: rozruch {c_in['rozruch']}, bez dopasowania {c_in['bez_dopasowania']}, "
              f"brak prognozy {c_in['brak_prognozy']}")
        print(f"[WYNIKI] {out_dir}")
    print(f"\n[CZAS] {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()