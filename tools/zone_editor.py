#!/usr/bin/env python
# main_app/tools/zone_editor.py
"""
Edytor stref parkowania: rysowanie wielokątów myszką na klatce z nagrania lub zdjęciu.
Zapisuje plik JSON w formacie czytanym przez ParkingValidator.load_zones().

Uruchomienie (z katalogu main_app):
    python tools/zone_editor.py nagranie.mp4                    # -> zones/nagranie_zones.json
    python tools/zone_editor.py nagranie.mp4 --time 12.5        # klatka z 12.5 s
    python tools/zone_editor.py klatka.png -o kamera1.json      # -> zones/kamera1.json
    python tools/zone_editor.py nagranie.mp4 -o D:/inne/s.json  # ścieżka z katalogiem – zapis dokładnie tam
Pliki trafiają do katalogu "zones" w katalogu, z którego uruchomiono skrypt (tworzony
automatycznie). Gdy plik już istnieje, jego strefy są wczytywane do edycji.

Sterowanie (okno obrazu musi być aktywne):
    lewy klik         dodaj punkt bieżącego wielokąta
    prawy klik / BKSP cofnij ostatni punkt
    ENTER / SPACJA    zamknij wielokąt (min. 3 punkty) -> nowa strefa
    z                 usuń ostatnią strefę
    s                 zapisz plik
    q / ESC           wyjście (pyta o zapis, jeśli są niezapisane zmiany; z --autosave zapisuje bez pytania)
Z aplikacji: przycisk "Rysuj strefy na klatce" uruchamia edytor na ostatniej klatce
nagrania (z --autosave), a po zamknięciu okna strefy są od razu wczytywane do walidatora.
Nazwy stref: "strefa 1", "strefa 2", ... – można je potem zmienić w pliku JSON.
Współrzędne są zapisywane w pikselach ORYGINALNEJ klatki (+ image_size), więc okno
może być pomniejszone, a walidator przeskaluje strefy do rozdzielczości nagrania.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WINDOW = "Strefy parkowania  [klik: punkt | ENTER: zamknij | BKSP: cofnij | z: usun strefe | s: zapisz | q: wyjscie]"
MAX_VIEW = (1600, 900)              # maks. rozmiar okna (szer., wys.) – klatki 4K są pomniejszane


def load_frame(path: Path, time_s: float | None, frame_no: int | None):
    img = cv2.imread(str(path))
    if img is not None:
        return img
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"[BŁĄD] Nie można otworzyć {path} (ani jako obraz, ani jako wideo)")
    if time_s is not None:
        cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    elif frame_no is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, img = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"[BŁĄD] Nie udało się odczytać klatki z {path}")
    return img


def load_existing(path: Path, w: int, h: int):
    """Strefy z istniejącego pliku (przeskalowane do bieżącej klatki)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    size = data.get("image_size") or [w, h]
    sx, sy = w / float(size[0]), h / float(size[1])
    if data.get("normalized"):
        sx, sy = w, h
    zones = []
    for i, z in enumerate(data.get("zones", []), 1):
        if "points" in z:
            pts = np.asarray(z["points"], float)
        else:
            x1, y1, x2, y2 = z["box"]
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
        zones.append({"name": z.get("name") or f"strefa {i}", "points": pts * (sx, sy)})
    return zones


def save(path: Path, zones, w: int, h: int):
    data = {
        "image_size": [w, h],
        "zones": [{"name": z["name"], "points": [[round(float(x), 1), round(float(y), 1)] for x, y in z["points"]]}
                  for z in zones],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ZAPIS] {len(zones)} stref -> {path}")


ZONES_DIR = "zones"                 # katalog na pliki stref – względem katalogu, z którego uruchomiono skrypt


def resolve_out(out: Path | None, source: Path) -> Path:
    """
    Plik wynikowy w <katalog wywołania>/zones/:
      bez -o            -> zones/<nazwa źródła>_zones.json
      -o nazwa.json     -> zones/nazwa.json
      -o kat/nazwa.json albo ścieżka bezwzględna -> dokładnie ta ścieżka
    """
    zones_dir = Path.cwd() / ZONES_DIR
    if out is None:
        return zones_dir / f"{source.stem}_zones.json"
    if out.is_absolute() or out.parent != Path("."):
        return out
    return zones_dir / (out.name if out.suffix else out.name + ".json")


def main():
    ap = argparse.ArgumentParser(description="Rysowanie stref parkowania na klatce.")
    ap.add_argument("source", type=Path, help="plik wideo albo obraz")
    ap.add_argument("-o", "--out", type=Path, default=None, help="plik JSON (domyślnie <źródło>_zones.json)")
    ap.add_argument("--time", type=float, default=None, help="sekunda nagrania, z której wziąć klatkę")
    ap.add_argument("--frame", type=int, default=None, help="numer klatki nagrania (od 0)")
    ap.add_argument("--autosave", action="store_true",
                    help="przy wyjściu zapisz zmiany bez pytania (używane przy uruchomieniu z aplikacji)")
    args = ap.parse_args()

    img = load_frame(args.source, args.time, args.frame)
    h, w = img.shape[:2]
    out = resolve_out(args.out, args.source)
    print(f"[PLIK] strefy: {out}")
    scale = min(1.0, MAX_VIEW[0] / w, MAX_VIEW[1] / h)

    zones = load_existing(out, w, h) if out.exists() else []
    if zones:
        print(f"[WCZYTANO] {len(zones)} stref z {out}")
    state = {"current": [], "dirty": False, "mouse": None}

    def on_mouse(event, x, y, flags, param):
        p = (x / scale, y / scale)                      # współrzędne oryginalnej klatki
        state["mouse"] = p
        if event == cv2.EVENT_LBUTTONDOWN:
            state["current"].append(p)
        elif event == cv2.EVENT_RBUTTONDOWN and state["current"]:
            state["current"].pop()

    def render():
        view = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        overlay = view.copy()
        for z in zones:
            poly = np.round(z["points"] * scale).astype(np.int32)
            cv2.fillPoly(overlay, [poly], (80, 200, 80))
        view = cv2.addWeighted(overlay, 0.25, view, 0.75, 0)
        for z in zones:
            poly = np.round(z["points"] * scale).astype(np.int32)
            cv2.polylines(view, [poly], True, (80, 200, 80), 2, cv2.LINE_AA)
            x0, y0 = poly[:, 0].min(), poly[:, 1].min()
            cv2.putText(view, z["name"], (int(x0) + 4, int(y0) + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (80, 230, 80), 2, cv2.LINE_AA)
        cur = [(round(x * scale), round(y * scale)) for x, y in state["current"]]
        if cur:
            pts = cur + ([tuple(round(v * scale) for v in state["mouse"])] if state["mouse"] else [])
            cv2.polylines(view, [np.array(pts, np.int32)], False, (0, 200, 255), 2, cv2.LINE_AA)
            for p in cur:
                cv2.circle(view, p, 4, (0, 200, 255), -1, cv2.LINE_AA)
        info = f"stref: {len(zones)}   punktow: {len(state['current'])}" + ("   * niezapisane" if state["dirty"] else "")
        cv2.putText(view, info, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, info, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return view

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    print(__doc__.split("Sterowanie")[1].split("Nazwy")[0].strip())

    while True:
        cv2.imshow(WINDOW, render())
        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            key = ord("q")                              # zamknięte krzyżykiem
        if key in (13, 32):                             # ENTER / SPACJA
            if len(state["current"]) >= 3:
                zones.append({"name": f"strefa {len(zones) + 1}", "points": np.array(state["current"])})
                state["current"], state["dirty"] = [], True
            else:
                print("[INFO] wielokąt potrzebuje co najmniej 3 punktów")
        elif key == 8 and state["current"]:             # BACKSPACE
            state["current"].pop()
        elif key == ord("z") and zones:
            print(f"[USUNIĘTO] {zones.pop()['name']}")
            state["dirty"] = True
        elif key == ord("s"):
            save(out, zones, w, h)
            state["dirty"] = False
        elif key in (ord("q"), 27):                     # q / ESC
            if state["dirty"]:
                if args.autosave:
                    save(out, zones, w, h)
                else:
                    ans = input("Zapisać zmiany przed wyjściem? [T/n]: ").strip().lower()
                    if ans in ("", "t", "tak", "y", "yes"):
                        save(out, zones, w, h)
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()