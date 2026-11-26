# main_app/backend/predictions/predictions.py
"""
Predykcja ruchu śledzonych obiektów. Trzy metody do wyboru (lista w GUI):

  * "Kalman – stała prędkość (CV)"
        liniowy filtr Kalmana z ultralytics (KalmanFilterXYAH), stan
        [cx, cy, a, h, vx, vy, va, vh]; przyszła trajektoria = linia prosta.
  * "UKF – CTRV (skręt)"
        bezśladowy filtr Kalmana (UKF) z nieliniowym modelem CTRV
        (Constant Turn Rate and Velocity), stan [px, py, v, theta, omega];
        przyszła trajektoria = łuk (przy omega ~ 0 prosta).
  * "Stała prędkość (bez filtru)"
        prędkość z regresji liniowej ostatnich pozycji, bez filtracji;
        punkt odniesienia dla metod z filtrem.

Wszystkie metody działają w pikselach, krok czasu = 1 klatka.
Przerwa w detekcji (obiekt zgubiony na k klatek) jest uwzględniana:
przy powrocie model wykonuje k kroków predykcji, zanim zostanie poprawiony pomiarem.
"""
import threading
from collections import deque

import numpy as np
import supervision as sv
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH


# =========================================================================== #
# Pomocnicze
# =========================================================================== #
def _xyxy_to_xyah(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    h = max(h, 1e-3)
    return np.array([x1 + w / 2.0, y1 + h / 2.0, w / h, h], dtype=np.float64)


def _center_size(box):
    x1, y1, x2, y2 = (float(v) for v in box)
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0]), np.array([max(x2 - x1, 1.0), max(y2 - y1, 1.0)])


def _box_from_center(c, size):
    w, h = size
    return [c[0] - w / 2.0, c[1] - h / 2.0, c[0] + w / 2.0, c[1] + h / 2.0]


def wrap_angle(a):
    """Kąt do przedziału [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _safe_cholesky(P):
    """Dolna macierz Choleskiego; przy utracie dodatniej określoności – naprawa przez wartości własne."""
    P = 0.5 * (P + P.T)
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(P)
        P = (vecs * np.maximum(vals, 1e-9)) @ vecs.T
        return np.linalg.cholesky(P + 1e-9 * np.eye(len(P)))


# =========================================================================== #
# Model CTRV
# =========================================================================== #
# stan x = [px, py, v, theta, omega]
#   px, py – środek boxa [px], v – szybkość [px/kl], theta – kierunek [rad],
#   omega – prędkość kątowa [rad/kl]. Oś y obrazu rośnie w dół, więc
#   dodatnie omega to na ekranie skręt zgodnie z ruchem wskazówek zegara.
CTRV_DIM = 5
CTRV_EPS_W = 1e-4          # |omega| poniżej -> ruch prostoliniowy (granica wzoru dla omega -> 0)
CTRV_MAX_W = 0.03          # ograniczenie |omega| [rad/kl] (~50°/s przy 30 fps) – ciasny skręt auta
CTRV_W_STD0 = 0.005        # początkowa niepewność omega [rad/kl]
CTRV_THETA_STD_MAX = np.pi / 3   # maks. niepewność kierunku; większa = punkty sigma "okrążają" koło
CTRV_SLOW_FRAC = 0.015     # v < CTRV_SLOW_FRAC * h [px/kl] -> obiekt praktycznie stoi, kierunek nieobserwowalny
CTRV_START_FRAC = 0.2      # start filtru dopiero po przesunięciu o CTRV_START_FRAC * h od pierwszej pozycji


def ctrv_fx(x, dt=1.0):
    """Model ruchu CTRV: stan po czasie dt."""
    px, py, v, th, w = x
    if abs(w) > CTRV_EPS_W:
        px_n = px + v / w * (np.sin(th + w * dt) - np.sin(th))
        py_n = py + v / w * (np.cos(th) - np.cos(th + w * dt))
    else:
        px_n = px + v * np.cos(th) * dt
        py_n = py + v * np.sin(th) * dt
    return np.array([px_n, py_n, v, wrap_angle(th + w * dt), w])


def ctrv_hx(x):
    """Model pomiaru: mierzony jest środek boxa."""
    return x[:2]


def ctrv_residual(a, b):
    """Różnica stanów (kąt odejmowany z zawinięciem)."""
    y = np.asarray(a, float) - np.asarray(b, float)
    y[..., 3] = wrap_angle(y[..., 3])
    return y


def ctrv_mean(sigmas, Wm):
    """Średnia ważona punktów sigma; kąt uśredniany przez sin/cos."""
    x = Wm @ sigmas
    x[3] = np.arctan2(Wm @ np.sin(sigmas[:, 3]), Wm @ np.cos(sigmas[:, 3]))
    return x


def ctrv_Q(h, dt=1.0, accel_frac=0.01, std_yawdd=0.001):
    """
    Szum procesu CTRV: losowe przyspieszenie liniowe (std = accel_frac * h [px/kl^2])
    i losowe przyspieszenie kątowe (std_yawdd [rad/kl^2]).
    Skalowanie wysokością boxa h – jak w KalmanFilterXYAH (bliskie, duże obiekty
    mogą przesuwać się o więcej pikseli).
    """
    std_a = accel_frac * max(h, 1.0)
    q_pos = (0.5 * dt ** 2 * std_a) ** 2
    return np.diag([q_pos, q_pos,
                    (dt * std_a) ** 2,
                    (0.5 * dt ** 2 * std_yawdd) ** 2,
                    (dt * std_yawdd) ** 2])


def ctrv_R(h, pos_frac=0.05):
    """Szum pomiaru środka boxa: std = pos_frac * h (jak 1/20 w KalmanFilterXYAH)."""
    s = pos_frac * max(h, 1.0)
    return np.eye(2) * s * s


def ctrv_canonical(x):
    """
    Szybkość >= 0, kąt w [-pi, pi), omega w +-CTRV_MAX_W.
    Ujemna szybkość NIE jest zamieniana na obrót kierunku o 180°: przy wolnym aucie
    szum przerzuca v przez zero i kierunek "kręciłby się" co klatkę. Zmiana kierunku
    jazdy (np. cofanie) przechodzi przez postój, a po ruszeniu kierunek jest brany
    z przesunięcia detekcji (_UkfCTRV.update).
    """
    x = np.array(x, float)
    x[2] = max(x[2], 0.0)
    x[3] = wrap_angle(x[3])
    x[4] = float(np.clip(x[4], -CTRV_MAX_W, CTRV_MAX_W))
    return x


def _cap_variance(P, i, max_std):
    """
    Ogranicza wariancję i-tej zmiennej do max_std^2, skalując jej wiersz i kolumnę
    (P' = D P D, D diagonalna) – macierz pozostaje dodatnio określona.
    """
    if P[i, i] > max_std ** 2:
        s = max_std / np.sqrt(P[i, i])
        P = P.copy()
        P[i, :] *= s
        P[:, i] *= s
    return P


def _reset_heading(P, theta_std, w_std):
    """Kierunek i skręt 'nieznane': zerowanie korelacji, ustawienie wariancji (P pozostaje PSD)."""
    P = P.copy()
    for i, s in ((3, theta_std), (4, w_std)):
        P[i, :] = 0.0
        P[:, i] = 0.0
        P[i, i] = s ** 2
    return P


# =========================================================================== #
# Bezśladowy filtr Kalmana (UKF), punkty sigma van der Merwe
# =========================================================================== #
class UnscentedKalmanFilter:
    """
    Ogólny UKF: model ruchu fx, model pomiaru hx oraz funkcje różnicy i średniej
    stanu (potrzebne, gdy stan zawiera kąt).

    predict:  punkty sigma -> fx -> średnia i kowariancja (+ Q)
    update:   punkty sigma -> hx -> przewidywany pomiar, kowariancja pomiaru S,
              kowariancja krzyżowa Pxz, wzmocnienie K = Pxz S^-1, korekta stanu.
    """

    # alpha=1, kappa=1 -> lambda = 1: wszystkie wagi Wm dodatnie (Wm0 = 1/6, Wi = 1/12 dla n = 5).
    # Przy ujemnej wadze środka (np. alpha=0.5 -> Wm0 = -3) średnia kąta przez sin/cos
    # potrafi wyjść odwrócona o 180°, gdy punkty sigma są rozrzucone po okręgu.
    def __init__(self, dim_x, fx, hx, residual_x=None, mean_x=None, alpha=1.0, beta=2.0, kappa=1.0):
        self.n = dim_x
        self.fx, self.hx = fx, hx
        self.residual_x = residual_x or (lambda a, b: np.asarray(a) - np.asarray(b))
        self.mean_x = mean_x or (lambda s, w: w @ s)
        lam = alpha ** 2 * (dim_x + kappa) - dim_x
        self.c = dim_x + lam
        self.Wm = np.full(2 * dim_x + 1, 1.0 / (2.0 * self.c))
        self.Wc = self.Wm.copy()
        self.Wm[0] = lam / self.c
        self.Wc[0] = lam / self.c + (1.0 - alpha ** 2 + beta)

    def sigma_points(self, x, P):
        L = _safe_cholesky(self.c * P)
        pts = np.empty((2 * self.n + 1, self.n))
        pts[0] = x
        for i in range(self.n):
            pts[1 + i] = x + L[:, i]
            pts[1 + self.n + i] = x - L[:, i]
        return pts

    def predict(self, x, P, Q, dt=1.0):
        """Zwraca (x, P, punkty sigma po modelu ruchu)."""
        Y = np.array([self.fx(s, dt) for s in self.sigma_points(x, P)])
        x_p = self.mean_x(Y, self.Wm)
        d = self.residual_x(Y, x_p)
        P_p = (d.T * self.Wc) @ d + Q
        return x_p, 0.5 * (P_p + P_p.T), Y

    def update(self, x, P, Y, z, R):
        """Korekta pomiarem z na podstawie punktów sigma Y z predict()."""
        Z = np.array([self.hx(s) for s in Y])
        z_p = self.Wm @ Z
        dz = Z - z_p
        dx = self.residual_x(Y, x)
        S = (dz.T * self.Wc) @ dz + R
        Pxz = (dx.T * self.Wc) @ dz
        K = Pxz @ np.linalg.inv(S)
        x_u = x + K @ (np.asarray(z, float) - z_p)
        P_u = P - K @ S @ K.T
        return x_u, 0.5 * (P_u + P_u.T)


# =========================================================================== #
# Metody predykcji – każda operuje na słowniku stanu jednego śladu
# =========================================================================== #
class _KalmanCV:
    """Liniowy filtr Kalmana, model stałej prędkości w przestrzeni (cx, cy, a, h)."""

    def __init__(self, kf):
        self.kf = kf

    def init(self, trk, box):
        trk["mean"], trk["cov"] = self.kf.initiate(_xyxy_to_xyah(box))

    def update(self, trk, box, steps):
        mean, cov = trk["mean"], trk["cov"]
        for _ in range(steps):                      # przerwa w detekcji = kilka kroków predykcji
            mean, cov = self.kf.predict(mean, cov)
        trk["mean"], trk["cov"] = self.kf.update(mean, cov, _xyxy_to_xyah(box))

    def forecast(self, trk, n):
        mean, cov = trk["mean"].copy(), trk["cov"].copy()
        path = []
        for _ in range(n):
            mean, cov = self.kf.predict(mean, cov)
            path.append(mean[:2].copy())
        x, y, a, h = mean[:4]
        h = max(h, 1.0)
        w = max(a * h, 1.0)
        return np.array(path), [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0]


class _UkfCTRV:
    """UKF z modelem CTRV. Rozmiar boxa poza filtrem (wygładzany wykładniczo)."""

    SIZE_ALPHA = 0.3                                # waga nowego pomiaru rozmiaru
    MOTION_WINDOW = 10                              # klatki do oceny, czy obiekt stoi (z pomiarów)

    def __init__(self):
        self.ukf = UnscentedKalmanFilter(CTRV_DIM, ctrv_fx, ctrv_hx,
                                         residual_x=ctrv_residual, mean_x=ctrv_mean)

    def init(self, trk, box):
        c, size = _center_size(box)
        trk["first"] = c                            # pozycja odniesienia przed startem filtru
        trk["first_t"] = trk["last_t"]
        trk["size"] = size
        trk["x"] = np.array([c[0], c[1], 0.0, 0.0, 0.0])
        trk["P"] = None
        trk["recent"] = deque([(trk["last_t"], c)], maxlen=self.MOTION_WINDOW + 1)
        trk["frozen"] = True

    @staticmethod
    def _measured_motion(trk):
        """Przesunięcie [px] i czas [kl] między najstarszym a najnowszym pomiarem w oknie."""
        (t0, c0), (t1, c1) = trk["recent"][0], trk["recent"][-1]
        return c1 - c0, max(1, t1 - t0)

    def _try_start(self, trk, c):
        """
        Start filtru dopiero, gdy obiekt przesunął się wyraźnie (> CTRV_START_FRAC * h)
        od pierwszej pozycji. Kierunek z dwóch pozycji odległych o 1–2 px to sam szum –
        stojące auto dostawałoby losowy kierunek. Do tego czasu predykcja = stoi w miejscu.
        """
        h = trk["size"][1]
        disp = c - trk["first"]
        dist = float(np.hypot(*disp))
        trk["x"] = np.array([c[0], c[1], 0.0, trk["x"][3], 0.0])
        if dist < CTRV_START_FRAC * h:
            return
        frames = max(1, trk["last_t"] + 1 - trk["first_t"])
        sp = 0.05 * h                               # std pozycji
        th_std = min(CTRV_THETA_STD_MAX, np.sqrt(2.0) * sp / dist)
        trk["x"] = ctrv_canonical([c[0], c[1], dist / frames, np.arctan2(disp[1], disp[0]), 0.0])
        trk["P"] = np.diag([sp ** 2, sp ** 2, self._speed_std(h, frames) ** 2, th_std ** 2, CTRV_W_STD0 ** 2])
        trk["frozen"] = False

    @staticmethod
    def _speed_std(h, frames):
        """Niepewność szybkości zmierzonej z przesunięcia na `frames` klatkach (+ zapas)."""
        return np.sqrt(2.0) * 0.05 * h / frames + CTRV_SLOW_FRAC * h

    def update(self, trk, box, steps):
        c, size = _center_size(box)
        trk["size"] = (1 - self.SIZE_ALPHA) * trk["size"] + self.SIZE_ALPHA * size
        trk["recent"].append((trk["last_t"] + steps, c))
        if trk["P"] is None:
            self._try_start(trk, c)
            return
        h = trk["size"][1]
        x, P = trk["x"], trk["P"]
        theta_prev = x[3]
        Q = ctrv_Q(h)
        for _ in range(steps - 1):                  # klatki bez pomiaru
            x, P, _ = self.ukf.predict(x, P, Q)
        x, P, Y = self.ukf.predict(x, P, Q)
        x, P = self.ukf.update(x, P, Y, c, ctrv_R(h))
        x = ctrv_canonical(x)

        # Czy obiekt stoi – z przesunięcia DETEKCJI w ostatnich MOTION_WINDOW klatkach,
        # a nie z v filtru (przy złym kierunku filtr zaniża v i auto "nie może ruszyć").
        # Histereza: zamrożenie poniżej progu, odmrożenie dopiero powyżej 2x progu.
        disp, frames = self._measured_motion(trk)
        speed = float(np.hypot(*disp)) / frames
        slow = CTRV_SLOW_FRAC * h
        was_frozen = trk["frozen"]
        trk["frozen"] = speed < (2 * slow if was_frozen else slow)

        if trk["frozen"]:
            # Prawie stoi: przy v ~ 0 pozycja nie zależy od kierunku, więc filtr "dopasowuje"
            # theta i omega do szumu detekcji (skoki nawet o 180° co klatkę). Kierunek zostaje
            # zamrożony, skręt wyzerowany, szybkość = zmierzona, a niepewność kierunku
            # ustawiona na "nieznany".
            x[2], x[3], x[4] = speed, theta_prev, 0.0
            P = _reset_heading(P, CTRV_THETA_STD_MAX, CTRV_W_STD0)
        elif was_frozen:
            # Ruszenie: kierunek i szybkość z przesunięcia w oknie (pewniejsze niż filtr,
            # który przez postój nie miał informacji o kierunku), skręt od zera.
            sp = 0.05 * h
            th_std = min(CTRV_THETA_STD_MAX, np.sqrt(2.0) * sp / max(np.hypot(*disp), 1e-6))
            x[2], x[3], x[4] = speed, np.arctan2(disp[1], disp[0]), 0.0
            P = _reset_heading(P, th_std, CTRV_W_STD0)
            P[2, :] = 0.0
            P[:, 2] = 0.0
            P[2, 2] = self._speed_std(h, frames) ** 2
        else:
            P = _cap_variance(P, 3, CTRV_THETA_STD_MAX)
            P = _cap_variance(P, 4, 2 * CTRV_MAX_W)
        trk["x"], trk["P"] = x, P

    def forecast(self, trk, n):
        x = np.array(trk["x"], float)
        if trk["P"] is None or trk.get("frozen"):
            # stoi (albo filtr jeszcze nie wystartował): bez losowej "kreski" w kierunku szumu
            path = np.repeat(x[None, :2], n, axis=0)
            return path, _box_from_center(path[-1], trk["size"])
        path = []
        for _ in range(n):
            x = ctrv_fx(x)
            path.append(x[:2].copy())
        path = np.array(path)
        return path, _box_from_center(path[-1], trk["size"])


class _ConstVelocity:
    """
    Bez filtru: prędkość = nachylenie prostej dopasowanej (MNK) do pozycji
    z ostatnich `window` klatek; start predykcji w punkcie prostej dla bieżącej klatki.
    """

    def __init__(self, window=10):
        self.window = max(2, int(window))

    def init(self, trk, box):
        c, size = _center_size(box)
        trk["hist"] = deque([(trk["last_t"], c)], maxlen=self.window)
        trk["size"] = size

    def update(self, trk, box, steps):
        c, size = _center_size(box)
        trk["hist"].append((trk["last_t"] + steps, c))
        trk["size"] = size

    def _fit(self, trk):
        t_now = trk["hist"][-1][0]
        pts = [(t, c) for t, c in trk["hist"] if t > t_now - self.window]
        if len(pts) < 2:
            return pts[-1][1].copy(), np.zeros(2)
        t = np.array([p[0] for p in pts], float) - t_now
        xy = np.array([p[1] for p in pts])
        A = np.c_[np.ones_like(t), t]
        coef, *_ = np.linalg.lstsq(A, xy, rcond=None)   # xy = p0 + v * t
        return coef[0], coef[1]

    def forecast(self, trk, n):
        p0, v = self._fit(trk)
        path = p0 + v * np.arange(1, n + 1)[:, None]
        return path, _box_from_center(path[-1], trk["size"])


# =========================================================================== #
# Klasa używana przez aplikację
# =========================================================================== #
class Predictions:
    KALMAN_CV = "Kalman – stała prędkość (CV)"
    UKF_CTRV = "UKF – CTRV (skręt)"
    CONST_VEL = "Stała prędkość (bez filtru)"

    def __init__(self, frames_to_predict: int = 30, max_missed: int = 30,
                 predictor: str | None = None, cv_window: int = 10,
                 default_predictor: str | None = KALMAN_CV):
        self.kf = KalmanFilterXYAH()
        self._methods = {
            self.KALMAN_CV: _KalmanCV(self.kf),
            self.UKF_CTRV: _UkfCTRV(),
            self.CONST_VEL: _ConstVelocity(cv_window),
        }
        self.predictors = list(self._methods)         # kolejność = lista w GUI
        self.current_predictor = predictor if predictor in self._methods else None
        # metoda, gdy nic nie wybrano: Kalman CV (skrypty ewaluacji),
        # None w aplikacji -> bez wyboru na liście GUI predykcja jest wyłączona
        self.default_predictor = default_predictor if default_predictor in self._methods else None
        self.frames_to_predict = frames_to_predict
        self.max_missed = max_missed      # po ilu klatkach bez detekcji usunąć ślad
        self._lock = threading.RLock()    # reset() wołany z GUI, predict() z wątku przetwarzania
        self._t = 0                       # licznik klatek przekazanych do predict()
        self.tracks = {}                  # {track_id: stan metody + "last_t"}
        self.trajectories = {}            # {track_id: ndarray (N, 2)} do rysowania

    @property
    def active_method(self) -> str | None:
        """Metoda używana w predict(): wybrana w GUI, a gdy brak wyboru – default_predictor."""
        return self.current_predictor or self.default_predictor

    def change_predictor(self, text):
        print(f"zmiana predykcji z: {self.current_predictor} na: {text}")
        if self.current_predictor == text:
            self.current_predictor = None
        elif text in self._methods:
            self.current_predictor = text
        self.reset()
        print(f"predictor zmieniony: {self.current_predictor}")

    def reset(self):
        # nowe słowniki zamiast clear(): annotator może jeszcze iterować po starych
        with self._lock:
            self.tracks = {}
            self.trajectories = {}
            self._t = 0

    def set_horizon(self, frames: int):
        self.frames_to_predict = max(1, int(frames))

    def predict(self, tracked, class_names, frames_ahead=None):
        """
        tracked:     sv.Detections z tracker_id (wynik Tracking_algorithms.track_cars)
        class_names: dict {class_id: nazwa}
        zwraca:      (sv.Detections z pozycją za `frames_ahead` klatek, labels)
        Wywoływać raz na klatkę (także bez detekcji) – licznik klatek odmierza przerwy.
        """
        with self._lock:
            return self._predict(tracked, class_names, frames_ahead)

    def _predict(self, tracked, class_names, frames_ahead=None):
        self._t += 1
        n = frames_ahead or self.frames_to_predict
        if self.active_method is None:              # nic nie wybrano w GUI
            self.trajectories = {}
            return None, None
        method = self._methods[self.active_method]

        if tracked is None or len(tracked) == 0 or tracked.tracker_id is None:
            self.trajectories = {}
            self._age_tracks(set())
            return None, None

        seen = set()
        xyxy_list, id_list, conf_list, cls_list = [], [], [], []
        trajectories = {}

        confidences = (tracked.confidence if tracked.confidence is not None
                       else np.ones(len(tracked), dtype=np.float32))
        class_ids = (tracked.class_id if tracked.class_id is not None
                     else np.zeros(len(tracked), dtype=int))

        for box, tid, cid, conf in zip(tracked.xyxy, tracked.tracker_id, class_ids, confidences):
            tid = int(tid)
            trk = self.tracks.get(tid)
            if trk is None:
                trk = {"last_t": self._t}
                method.init(trk, box)
                self.tracks[tid] = trk
            else:
                steps = max(1, self._t - trk["last_t"])
                method.update(trk, box, steps)
                trk["last_t"] = self._t
            seen.add(tid)

            path, end_box = method.forecast(trk, n)
            trajectories[tid] = path
            xyxy_list.append(end_box)
            id_list.append(tid)
            conf_list.append(float(conf))
            cls_list.append(int(cid))

        self.trajectories = trajectories
        self._age_tracks(seen)

        detections = sv.Detections(
            xyxy=np.array(xyxy_list, dtype=np.float32),
            confidence=np.array(conf_list, dtype=np.float32),
            class_id=np.array(cls_list, dtype=int),
            tracker_id=np.array(id_list, dtype=int),
        )
        names = class_names or {}
        labels = [
            f"ID {tid} {names.get(cid, cid)} +{n}kl"
            for tid, cid in zip(detections.tracker_id, detections.class_id)
        ]
        return detections, labels

    def _age_tracks(self, seen):
        for tid in list(self.tracks):
            if tid not in seen and self._t - self.tracks[tid]["last_t"] > self.max_missed:
                del self.tracks[tid]