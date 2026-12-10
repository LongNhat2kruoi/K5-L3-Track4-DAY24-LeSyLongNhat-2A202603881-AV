"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    dt = float(dt)
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    dt = float(dt)
    q = float(sigma_a) ** 2
    q4 = 0.25 * q * (dt ** 4)
    q3 = 0.5 * q * (dt ** 3)
    q2 = q * (dt ** 2)
    return np.array(
        [
            [q4, 0.0, q3, 0.0],
            [0.0, q4, 0.0, q3],
            [q3, 0.0, q2, 0.0],
            [0.0, q3, 0.0, q2],
        ],
        dtype=float,
    )
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x, y, vx, vy = (float(v) for v in np.asarray(x4, dtype=float))
    ex, ey, eyaw, evx, evy = (float(v) for v in ego)
    dx = x - ex
    dy = y - ey
    r = math.hypot(dx, dy)
    b = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    rr = ((vx - evx) * dx + (vy - evy) * dy) / max(r, 1e-6)
    return np.array([r, b, rr][:m], dtype=float)
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x, y, vx, vy = (float(v) for v in np.asarray(x4, dtype=float))
    ex, ey, _, evx, evy = (float(v) for v in ego)
    dx = x - ex
    dy = y - ey
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    r3 = r * r2
    rvx = vx - evx
    rvy = vy - evy
    J = np.zeros((m, 4), dtype=float)
    J[0, 0] = dx / r
    J[0, 1] = dy / r
    if m >= 2:
        J[1, 0] = -dy / r2
        J[1, 1] = dx / r2
    if m >= 3:
        cross = rvx * dy - rvy * dx
        J[2, 0] = dy * cross / r3
        J[2, 1] = -dx * cross / r3
        J[2, 2] = dx / r
        J[2, 3] = dy / r
    return J
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)
    nu = z - z_hat
    if angle_index is not None:
        nu[angle_index] = float(wrap_angle(nu[angle_index]))
    S = H @ P @ H.T + R
    K = np.linalg.solve(S.T, H @ P.T).T
    x_new = x + K @ nu
    I_KH = np.eye(len(x), dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    arr = np.asarray(nis, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    lo = float(chi2_ppf(alpha / 2.0, dof))
    hi = float(chi2_ppf(1.0 - alpha / 2.0, dof))
    if n == 0:
        return {
            "mean": float("nan"),
            "mean_per_dof": float("nan"),
            "lo": lo,
            "hi": hi,
            "frac_inside": float("nan"),
            "n": 0,
        }
    mean = float(np.mean(arr))
    frac_inside = float(np.mean((arr >= lo) & (arr <= hi)))
    return {
        "mean": mean,
        "mean_per_dof": mean / float(dof),
        "lo": lo,
        "hi": hi,
        "frac_inside": frac_inside,
        "n": n,
    }
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    arr = np.asarray(nu, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        rho = np.zeros(max_lag, dtype=float)
        return {"rho": rho, "bound": float("nan"), "n_outside": 0, "white": True}
    e = arr - float(np.mean(arr))
    denom = float(np.dot(e, e))
    rho = np.zeros(max_lag, dtype=float)
    if denom > 0.0:
        for k in range(1, max_lag + 1):
            if k < n:
                rho[k - 1] = float(np.dot(e[:-k], e[k:])) / denom
    bound = 1.96 / math.sqrt(n)
    n_outside = int(np.sum(np.abs(rho) > bound))
    white = bool(n_outside < math.ceil(0.2 * max_lag))
    return {"rho": rho, "bound": float(bound), "n_outside": n_outside, "white": white}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    c = np.asarray(cost, dtype=float)
    nt, nm = c.shape
    if nt == 0 or nm == 0:
        return [], list(range(nt)), list(range(nm))
    valid = np.isfinite(c) & (c <= float(gate))
    if not np.any(valid):
        return [], list(range(nt)), list(range(nm))
    big = (float(np.max(c[valid])) + 1.0) * (min(nt, nm) + 1) + 1e6
    c_gated = np.where(valid, c, big)
    rows, cols = hungarian_numpy(c_gated)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]
    matched_t = {i for i, _ in pairs}
    matched_m = {j for _, j in pairs}
    unmatched_tracks = [i for i in range(nt) if i not in matched_t]
    unmatched_meas = [j for j in range(nm) if j not in matched_m]
    return pairs, unmatched_tracks, unmatched_meas
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus_arr = np.linspace(0.0, 0.6, 13) if taus is None else np.asarray(taus, dtype=float)
    scores = np.empty(len(taus_arr), dtype=float)
    for idx, tau in enumerate(taus_arr):
        vals = np.asarray(run(float(tau)), dtype=float)
        vals = vals[np.isfinite(vals)]
        scores[idx] = float(np.mean(vals)) if len(vals) else float("inf")
    k = int(np.argmin(scores))
    tau_hat = float(taus_arr[k])
    if 0 < k < len(taus_arr) - 1 and np.all(np.isfinite(scores[k - 1 : k + 2])):
        a, b, _ = np.polyfit(taus_arr[k - 1 : k + 2], scores[k - 1 : k + 2], 2)
        if a > 1e-12:
            tau_hat = float(np.clip(-b / (2.0 * a), taus_arr[k - 1], taus_arr[k + 1]))
    return {"tau": tau_hat, "taus": taus_arr, "score": scores}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x, y, vx, vy = (float(v) for v in np.asarray(x4, dtype=float))
    ts = np.asarray(times, dtype=float)
    return np.stack([x + vx * ts, y + vy * ts], axis=1)
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    vh = np.asarray(vel_hist, dtype=float)
    steps = int(round(float(window) / float(dt)))
    if steps <= 0 or len(vh) <= steps:
        return 0.0
    v0 = vh[-1 - steps]
    v1 = vh[-1]
    if math.hypot(float(v0[0]), float(v0[1])) < 1.0 or math.hypot(float(v1[0]), float(v1[1])) < 1.0:
        return 0.0
    ang0 = math.atan2(float(v0[1]), float(v0[0]))
    ang1 = math.atan2(float(v1[1]), float(v1[0]))
    d_ang = float(wrap_angle(ang1 - ang0))
    return d_ang / (steps * float(dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    ts = np.asarray(times, dtype=float)
    x0, y0, vx, vy = (float(v) for v in np.asarray(x4, dtype=float))
    v = math.hypot(vx, vy)
    omega = float(omega)
    if abs(omega) < 1e-12 or v < 1e-12:
        return predict_cv(x4, ts)
    yaw0 = math.atan2(vy, vx)
    tau = float(tau)
    inf_tau = math.isinf(tau)

    def yaw_at(t: float) -> float:
        if inf_tau:
            return yaw0 + omega * t
        return yaw0 + omega * tau * (1.0 - math.exp(-t / tau))

    order = np.argsort(ts)
    out = np.zeros((len(ts), 2), dtype=float)
    px, py = x0, y0
    t_cur = 0.0
    max_step = 0.05
    for idx in order:
        t_target = float(ts[idx])
        if t_target > t_cur:
            n_sub = max(1, int(math.ceil((t_target - t_cur) / max_step)))
            dt_sub = (t_target - t_cur) / n_sub
            for step in range(n_sub):
                t_mid = t_cur + (step + 0.5) * dt_sub
                ym = yaw_at(t_mid)
                px += v * math.cos(ym) * dt_sub
                py += v * math.sin(ym) * dt_sub
            t_cur = t_target
        out[idx] = (px, py)
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x, y, vx, vy = (float(v) for v in np.asarray(x4, dtype=float))
    ts = np.asarray(times, dtype=float)
    s0, d0, ryaw = road.project(x, y)
    s0, d0, ryaw = float(s0), float(d0), float(ryaw)
    c_r, s_r = math.cos(ryaw), math.sin(ryaw)
    vs = c_r * vx + s_r * vy
    vd = -s_r * vx + c_r * vy
    lane = int(road.lane_index(d0))
    s_traj = s0 + vs * ts

    def smooth_lane(target_lane: int, duration: float) -> np.ndarray:
        d_target = float(road.lane_d(target_lane))
        u = np.clip(ts / float(duration), 0.0, 1.0)
        blend = (u ** 3) * (10.0 - 15.0 * u + 6.0 * (u ** 2))
        d_traj = d0 + (d_target - d0) * blend
        wx, wy, _ = road.to_xy(s_traj, d_traj)
        return np.stack([wx, wy], axis=1)

    keep_xy = smooth_lane(lane, 2.0)
    modes = np.zeros((3, len(ts), 2), dtype=float)
    modes[0] = keep_xy
    valid = [True, lane + 1 < road.lanes, lane - 1 >= 0]
    modes[1] = smooth_lane(lane + 1, t_change) if valid[1] else keep_xy.copy()
    modes[2] = smooth_lane(lane - 1, t_change) if valid[2] else keep_xy.copy()

    mus = (0.0, float(v_lat), -float(v_lat))
    weights = np.zeros(3, dtype=float)
    for m_idx in range(3):
        if valid[m_idx]:
            z = (vd - mus[m_idx]) / float(sigma_vd)
            weights[m_idx] = float(prior[m_idx]) * math.exp(-0.5 * z * z)
    total = float(np.sum(weights))
    if total <= 0.0:
        prob = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        prob = weights / total
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes_arr = np.asarray(modes, dtype=float)
    prob_arr = np.asarray(prob, dtype=float)
    gt_arr = np.asarray(gt, dtype=float)
    fdes = np.linalg.norm(modes_arr[:, -1, :] - gt_arr[-1, :][None, :], axis=1)
    best = int(np.argmin(fdes))
    min_fde = float(fdes[best])
    brier = min_fde + (1.0 - float(prob_arr[best])) ** 2
    return {"min_fde": min_fde, "best": best, "brier_min_fde": float(brier)}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    sensor_names = ("lidar", "radar", "camera")
    candidates = []

    t_meas = np.asarray(meas.get("t", []), dtype=float)
    s_meas = np.asarray(meas.get("sensor", []), dtype=int)
    for code, name in enumerate(sensor_names):
        ts = np.sort(np.unique(t_meas[s_meas == code]))
        if len(ts) >= 2:
            gaps = np.diff(ts)
            bad = np.nonzero(gaps > 1.0)[0]
            if len(bad):
                first = int(bad[0])
                score = float(np.sum(gaps[bad]))
                candidates.append(
                    {
                        "sensor": name,
                        "type": "dropout",
                        "onset": float(ts[first]),
                        "score": score,
                        "code": code,
                        "estimate": None,
                    }
                )

    min_n = 15
    for code, name in enumerate(sensor_names):
        row = rows.get(code)
        if not row:
            continue
        tt = np.asarray(row["t"], dtype=float)
        nu = np.asarray(row["nu"], dtype=float)
        sd = np.maximum(np.asarray(row["sd"], dtype=float), 1e-6)
        g = np.asarray(row["g"], dtype=float)
        z_hat = np.asarray(row["z_hat"], dtype=float)
        n = len(tt)
        if n < min_n:
            continue
        m = nu.shape[1]
        nn = nu / sd
        gn = g / sd

        # Tổng tích luỹ ngược từ chỉ số i đến cuối chuỗi (n - 1).
        rev_nn = np.cumsum(nn[::-1], axis=0)[::-1]
        cnt = np.arange(n, 0, -1, dtype=float)
        valid_i = cnt >= min_n

        # 1. Thống kê GLR cho bias.
        glr_b = np.sum(rev_nn ** 2, axis=1) / cnt
        glr_b = np.where(valid_i, glr_b, 0.0)
        thr_b = 25.0 + 5.0 * m
        i_b = int(np.argmax(glr_b))
        score_b = float(glr_b[i_b] / thr_b)
        if score_b > 1.0:
            if code == 2:
                z_r = z_hat[i_b:, 0] + nu[i_b:, 0]
                zh_r = z_hat[i_b:, 0]
                scale = float(np.sum(z_r * zh_r) / max(float(np.sum(zh_r ** 2)), 1e-6))
                bias = np.array([0.0, float(np.mean(nu[i_b:, 1])), 0.0], dtype=float)
            else:
                bias = np.zeros(3, dtype=float)
                bias[:m] = np.mean(nu[i_b:], axis=0)
                scale = 1.0
            candidates.append(
                {
                    "sensor": name,
                    "type": "bias",
                    "onset": float(tt[i_b]),
                    "score": score_b,
                    "code": code,
                    "estimate": {"bias": bias, "scale": scale},
                }
            )

        # 2. Thống kê GLR cho latency.
        rev_gn_nn = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
        rev_gn2 = np.cumsum(np.sum(gn ** 2, axis=1)[::-1])[::-1]
        safe_gn2 = np.maximum(rev_gn2, 1e-12)
        tau_arr = rev_gn_nn / safe_gn2
        valid_l = valid_i & (rev_gn2 > 1e-6) & (tau_arr > 0.1) & (tau_arr < 1.0)
        glr_l = np.where(valid_l, (rev_gn_nn ** 2) / safe_gn2, 0.0)
        thr_l = 25.0
        i_l = int(np.argmax(glr_l))
        score_l = float(glr_l[i_l] / thr_l)
        if score_l > 1.0:
            candidates.append(
                {
                    "sensor": name,
                    "type": "latency",
                    "onset": float(tt[i_l]),
                    "score": score_l,
                    "code": code,
                    "estimate": float(tau_arr[i_l]),
                }
            )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    if not candidates:
        return {
            "sensor": None,
            "type": None,
            "onset": None,
            "score": 0.0,
            "code": None,
            "estimate": None,
            "candidates": [],
        }
    return {**candidates[0], "candidates": candidates}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa = np.asarray(xa, dtype=float)
    xb = np.asarray(xb, dtype=float)
    Ia = np.linalg.inv(np.asarray(Pa, dtype=float))
    Ib = np.linalg.inv(np.asarray(Pb, dtype=float))
    ws = np.linspace(0.0, 1.0, int(n_grid))
    best_tr = float("inf")
    best_w = 0.5
    best_P = None
    for w in ws:
        P_inv = w * Ia + (1.0 - w) * Ib
        P_cand = np.linalg.inv(P_inv)
        tr = float(np.trace(P_cand))
        if tr < best_tr:
            best_tr = tr
            best_w = float(w)
            best_P = P_cand
    best_P = 0.5 * (best_P + best_P.T)
    x = best_P @ (best_w * (Ia @ xa) + (1.0 - best_w) * (Ib @ xb))
    return x, best_P, best_w
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    if not history:
        raise ValueError("history rỗng, không thể chạy lại OOSM")
    t_new, sensor_new, z_new, ego_new = scan
    if t_new < history[0][0] or t_new >= history[-1][0]:
        raise ValueError("scan không nằm trong khoảng thời gian có snapshot trong history")
    idx = next(i for i, item in enumerate(history) if item[0] > t_new)
    trk = copy.deepcopy(history[idx][4])
    new_history = list(history[:idx])
    replay_items = [(t_new, sensor_new, z_new, ego_new)] + [
        (item[0], item[1], item[2], item[3]) for item in history[idx:]
    ]
    for t_cur, s_cur, z_cur, ego_cur in replay_items:
        new_history.append((t_cur, s_cur, z_cur, ego_cur, copy.deepcopy(trk)))
        trk.predict(t_cur)
        trk.update(s_cur, t_cur, z_cur, ego_cur)
    return trk, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    arr = np.asarray(s, dtype=float)
    g = np.zeros(len(arr), dtype=float)
    cur = 0.0
    alarm_index = None
    for k, val in enumerate(arr):
        cur = max(0.0, cur + float(val) - float(nu))
        g[k] = cur
        if alarm_index is None and cur > float(h):
            alarm_index = k
    return g, alarm_index
    # END BONUS
