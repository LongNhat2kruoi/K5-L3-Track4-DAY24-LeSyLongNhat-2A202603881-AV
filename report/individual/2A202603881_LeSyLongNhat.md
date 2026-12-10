# Báo cáo Day 24 · AV · Hợp nhất cảm biến và dự đoán chuyển động

- **Họ tên:** Lê Sỹ Long Nhật
- **MSSV:** `2A202603881`
- **Phiên bản Python & thư viện:** Python `3.14.10`, NumPy `2.5.5`, pytest `9.2.0` (chạy trong `src/av/.venv`)
- **Commit chạy thí nghiệm A–C & `diagnose`:** `4a4051f` (hash `solution.py`: `78664fda4bd5`)
- **Commit chẩn đoán trước `reveal`:** `3b7259f` (`3b7259fbbd4ad50c7c705bc0c18223d85a1e6639`)
- **Đường dẫn tệp kết quả:**
  - [results.json](../../src/av/results.json)
  - [A.csv](../../src/av/results/A.csv) · [B.csv](../../src/av/results/B.csv) · [C.csv](../../src/av/results/C.csv) · [runs.csv](../../src/av/results/runs.csv)
- **Tổng hợp verifier:** `python verify.py --mssv 2A202603881 --rerun` — **60/60 mục PASS** (0 `FAIL`, 0 `WARN`; `pytest` `30 passed, 1 skipped in 48.94s`; chạy lại TN A, TN B, TN C và `diagnose` đều `[PASS]` trong dung sai `0,0001`).
- **Sử dụng AI:** Có sử dụng trợ lý AI để hỗ trợ viết thân các hàm TODO 1–8, BONUS B1–B3 theo đúng đặc tả docstring, chạy quy trình thí nghiệm và tổng hợp bảng số liệu báo cáo; toàn bộ mã nguồn, công thức toán và kết quả mô phỏng đã được kiểm tra chéo với `pytest`, `run_lab.py` và `verify.py`.

---

## A · Lag và độ tươi

### Dự đoán ban đầu (trước khi chạy TN A)
- **Thời điểm ghi:** `2026-12-10T11:41:08.576634+07:00` (`prediction_sha`: `8fea18e91b47`)
- **Nội dung:** *"Dùng time stamp với bộ đệm lag >= 0.10 s (tối đa trễ danh định: LiDAR 0.10 s, camera 0.08 s, radar 0.05 s) sẽ giảm mạnh RMSE vị trí, tăng HOTA và giữ n_late = 0 so với arrival hoặc lag < 0.05 s; với lag = 0 hoặc 0.05 s, các số đo LiDAR/camera đến trễ hơn radar sẽ bị loại (n_late > 0), còn arrival làm mục tiêu bị dịch lùi v*Δt theo trễ cảm biến."*
- **Cơ chế & điều kiện:** Bộ đệm sắp xếp lại giữ số đo đến khi `tk - t_stamp >= lag` rồi phát theo thứ tự `t_stamp` trong [runner.py](../../src/av/avsim/runner.py#L91-L101). Trên tập `tuning` (4 seed sạch, không lỗi cảm biến), chênh lệch trễ danh định giữa radar (0,05 s), camera (0,08 s) và LiDAR (0,10 s) quyết định độ trễ tối thiểu để xếp đúng thứ tự thời gian; còn khi dùng `time_source='arrival'`, tracker gán nhầm thời điểm nhận `t_arrive` thay cho `t_stamp`.

### Kết quả cấu hình × split × metric (trung bình trên 4 seed mỗi split)

| `split` | `time_source` | `lag` (s) | `rmse_pos` (m) | `rmse_vel` (m/s) | `mota` | `HOTA` | `nis_in_band` | `nees_in_band` | `n_late` (số đo) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | `stamp` | 0,00 | 0,5775 | 0,4201 | 0,8608 | 0,7454 | 0,9624 | 0,7940 | 0,0 |
| `tuning` | `stamp` | 0,05 | 0,5825 | 0,4205 | 0,8563 | 0,7390 | 0,9619 | 0,7955 | 0,0 |
| `tuning` | `stamp` | **0,10** | **0,5723** | **0,4028** | 0,8535 | 0,7422 | 0,9588 | 0,7890 | 0,0 |
| `tuning` | `stamp` | 0,15 | 0,5861 | 0,4109 | 0,8528 | 0,7349 | 0,9588 | 0,7749 | 0,0 |
| `tuning` | `stamp` | 0,25 | 0,6092 | 0,4235 | 0,8419 | 0,7208 | 0,9588 | 0,7554 | 0,0 |
| `tuning` | `stamp` | 0,40 | 0,6476 | 0,5008 | 0,8336 | 0,6990 | 0,9589 | 0,7446 | 0,0 |
| `tuning` | `arrival` | 0,15 | 0,6284 | 0,5122 | 0,8325 | 0,6951 | 0,9613 | 0,5798 | 0,0 |
| `eval` | `stamp` | **0,10** | **0,6173** | **0,5586** | **0,7882** | **0,6622** | **0,9573** | **0,6632** | **0,0** |

*(Lưu ý: trên `eval`, trung vị `rmse_pos` của cấu hình đã chọn là 0,5917 m; `eval` chạy có lỗi ẩn của kịch bản nên `rmse_vel` và `nees_in_band` giảm nhẹ so với `tuning` sạch).*

### Tiêu chí chọn trên tuning và giải thích cơ chế
1. **Tiêu chí chọn:** `choose(tuning, ('time_source', 'lag'), 'rmse_pos')` cực tiểu hóa trung bình `rmse_pos` trên 4 seed `tuning` và chọn **`time_source = 'stamp'`, `lag = 0,10` s** (`rmse_pos = 0,5723` m — thấp nhất trong 7 cấu hình thử nghiệm, đồng thời tốt nhất về `rmse_vel = 0,4028` m/s). Mốc `lag = 0,10` s là điểm gãy: từ 0,10 s tăng lên 0,15 / 0,25 / 0,40 s, `rmse_pos` tăng đều (`0,5723 → 0,5861 → 0,6092 → 0,6476` m), `HOTA` giảm đều (`0,7422 → 0,7349 → 0,7208 → 0,6990`) và `nees_in_band` giảm từ `0,7890` xuống `0,7446`. Nguyên nhân là `tracker.tracks(tk)` phải dự đoán mở vòng (open-loop) qua khoảng trễ `lag` giây để xuất ước lượng tại `tk`, khiến sai số vận tốc và chuyển động đổi làn/lắc lái tích luỹ theo thời gian trễ.
2. **Phép tính $v \cdot \Delta t$ ở $v = 11\text{ m/s}$ và liên hệ với `n_late`:**
   - Khi dùng `time_source = 'arrival'`, số đo chụp tại $t_{\text{stamp}}$ nhưng được gán nhãn thời gian $t_{\text{arrive}} = t_{\text{stamp}} + \Delta t$. Giả sử mục tiêu và ego chuyển động dọc đường với tốc độ cỡ $v = 11\text{ m/s}$ (xe cắt làn $12\text{ m/s}$, xe vượt $18{,}5\text{ m/s}$), độ dịch vị trí do trễ danh định bằng:
     $$\Delta s = v \cdot \Delta t \implies \begin{cases} \text{Radar } (\Delta t = 0{,}05\text{ s}): & 11 \times 0{,}05 = 0{,}55\text{ m} \\ \text{Camera } (\Delta t = 0{,}08\text{ s}): & 11 \times 0{,}08 = 0{,}88\text{ m} \\ \text{LiDAR } (\Delta t = 0{,}10\text{ s}): & 11 \times 0{,}10 = 1{,}10\text{ m} \end{cases}$$
   - Trong `run_tracker`, `ego_pose_at(ego, t_arrive)` lấy tư thế ego ở tương lai lệch $\Delta t$, làm vị trí thế giới tái tạo từ cảm biến lệch $v_{\text{target}}\cdot\Delta t$ (khoảng $1{,}0\text{–}1{,}85\text{ m}$ tùy tốc độ mục tiêu) và lệch pha giữa ba cảm biến ($0{,}55\text{ m}$ vs $1{,}10\text{ m}$). Hệ quả trên `tuning`: so với `stamp` `lag = 0,10` s, cấu hình `arrival` tăng `rmse_pos` từ `0,5723` m lên `0,6284` m, `rmse_vel` từ `0,4028` lên `0,5122` m/s, giảm `HOTA` từ `0,7422` xuống `0,6951` và làm `nees_in_band` tụt mạnh từ `0,7890` xuống `0,5798`.
   - **Liên hệ với `n_late`:** Trên cả 7 cấu hình `tuning` và trên `eval`, `n_late = 0,0`. Lý do là trong [fusion_night.py](../../src/av/avsim/scenarios/fusion_night.py#L197-L204) và [runner.py](../../src/av/avsim/runner.py#L75-L101): vòng lặp mô phỏng chạy rời rạc theo bước $dt = 0{,}05\text{ s}$ (20 Hz); LiDAR phát ở bước chẵn ($t = 0{,}00, 0{,}10,\dots \implies t_{\text{arrive}} = 0{,}10, 0{,}20,\dots$), camera ở bước lẻ ($t = 0{,}05, 0{,}15,\dots \implies t_{\text{arrive}} = 0{,}13, 0{,}23,\dots$), radar ở mọi bước ($t_{\text{arrive}} = t + 0{,}05$). Tại bước $t_k = 0{,}10\text{ s}$ với `lag = 0`, cả `lidar(0.00)` và `radar(0.05)` cùng đến ở `0.10 s`, được gom vào `ready` và `sorted(scans.items())` sắp xếp theo `(ts, s)` nên `lidar(0.00)` luôn chạy trước `radar(0.05)`. Tại $t_k = 0{,}15\text{ s}$, `camera(0.05)` ($t_{\text{arrive}} = 0{,}13\text{ s}$) và `radar(0.10)` cùng được xả và `camera(0.05)` có $t_{\text{stamp}} = 0{,}05 = \text{tracker.t}$, không bị coi là muộn. Tuy nhiên, nếu cảm biến có trễ phát sinh thêm hoặc dữ liệu đến bất đồng bộ ngoài lưới 20 Hz, `lag < max_latency_diff` sẽ lập tức làm tăng `n_late`.
3. **Đối chiếu dự đoán ban đầu:** Dự đoán đúng rằng `stamp` với `lag = 0,10 s` cho `rmse_pos` thấp nhất và vượt trội `arrival` cả về `rmse_pos`, `HOTA`, `nees_in_band`; dự đoán chưa lường hết việc lượng tử hóa 20 Hz kết hợp `sorted(scans.items())` trong `run_tracker` đã giúp `n_late = 0` ngay cả ở `lag = 0,00` và `0,05` s trên tập sạch.

---

## B · Quỹ đạo và quyết định

### Dự đoán ban đầu (trước khi chạy TN B)
- **Thời điểm ghi:** `2026-12-10T11:42:48.771486+07:00` (`prediction_sha`: `13e514395c2b`)
- **Nội dung:** *"Mô hình đa mode (bám làn và đổi làn) sẽ giảm FDE@6s, miss_rate và brier_min_fde6 so với CV và CTRV khi xe cắt làn (~10 s) hoặc đổi làn, vì CV ngoại suy thẳng còn CTRV quay quá mức nếu thiếu dẫn hướng làn. Trên luật phanh (cảnh báo khi p >= p*, cắt làn trong 3 s, TTC < 3 s), p* quá nhỏ (0.05) gây nhiều báo giả từ nhiễu vận tốc ngang, p* quá lớn (0.5) dễ bỏ sót xe cắt làn (chi phí 4*bỏ sót + báo giả tăng), nên p* tối ưu quanh 0.1–0.2 trên tuning."*

### So sánh ba mô hình quỹ đạo (dùng `lag = 0,10 s` từ TN A; trung bình 4 seed mỗi split)

| `split` | Mô hình | `ade` (m) | `fde1` (m) | `fde3` (m) | `fde6` (m) | `miss_rate` | `min_fde6` (m) | `brier_min_fde6` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tuning` | `cv` | 1,2392 | 0,5963 | 1,1418 | 2,0869 | 0,3261 | 2,0869 | 2,0869 |
| `tuning` | `ctrv` | 2,4049 | 0,6815 | 2,0024 | 4,9406 | 0,5798 | 4,9406 | 4,9406 |
| `tuning` | **`multi`** | **0,7072** | **0,3684** | **0,6433** | **1,1749** | **0,1810** | **0,7964** | **0,9391** |
| `eval` | `cv` | 1,4242 | 0,6723 | 1,3094 | 2,4085 | 0,3276 | 2,4085 | 2,4085 |
| `eval` | `ctrv` | 2,6573 | 0,7647 | 2,2160 | 5,4357 | 0,5871 | 5,4357 | 5,4357 |
| `eval` | **`multi`** | **0,8237** | **0,4324** | **0,7632** | **1,3420** | **0,1902** | **0,9350** | **1,0920** |

*(Các chỉ số ở cột `ade`, `fde1`, `fde3`, `fde6`, `miss_rate` lấy theo mode xác suất cao nhất; ngưỡng miss là `FDE@6 s > 2 m`; lưới dự báo 0,5–6,0 s mỗi 0,5 s).*

### Bảng chi phí cảnh báo phanh của mô hình đa mode theo `p*`

Trên `tuning` (4 seed sạch, `lag = 0,10 s`, chi phí $\text{cost} = 4 \times \text{bỏ sót} + \text{báo giả}$, cửa sổ đúng $[t_{\text{int}} - 3{,}5\text{ s},\, t_{\text{int}}]$):

| Ngưỡng $p^*$ | `warned` (số seed/4) | `false_alarms` (tổng / TB) | `fa_per_min` TB (lần/phút) | `lead` TB khi đúng (s) | `cost` TB |
|---:|---:|---:|---:|---:|---:|
| 0,05 | 4 / 4 | 32 / 8,00 | 13,33 | 2,31 | 8,00 |
| 0,10 | 4 / 4 | 8 / 2,00 | 3,33 | 0,44 | 2,00 |
| **0,20 (chọn)** | **4 / 4** | **4 / 1,00** | **1,67** | **0,31** | **1,00** |
| 0,30 | 2 / 4 | 3 / 0,75 | 1,25 | 0,20 | 2,75 |
| 0,50 | 1 / 4 | 1 / 0,25 | 0,42 | 0,15 | 3,25 |

Trên `eval` tại $p^* = 0{,}20$ (4 seed có lỗi ẩn, `lag = 0,10 s`):

| `seed` (`eval`) | `t_intrusion` (s) | `warned` | `lead` (s) | `false_alarms` | `fa_per_min` (lần/phút) | `cost` |
|---|---:|:---:|---:|---:|---:|---:|
| `7930412957765739381` | 11,50 | `True` | 0,00 | 5 | 8,33 | 5,00 |
| `4649646558981381772` | 11,30 | `False` | — | 1 | 1,67 | 5,00 |
| `9207322399785016822` | 10,65 | `True` | 0,15 | 3 | 5,00 | 3,00 |
| `2195440461162312251` | 10,55 | `True` | 0,05 | 0 | 0,00 | 0,00 |
| **Trung bình `eval`** | — | **3 / 4** | **0,07** | **2,25** | **3,75** | **3,25** |

### Phân tích và đối chiếu dự đoán
1. **ADE/FDE, `miss_rate`, `minFDE` và `brier-minFDE`:** Mô hình đa mode giảm `ade` trên `tuning` từ `1,2392` m (`cv`) và `2,4049` m (`ctrv`) xuống còn `0,7072` m; giảm `fde6` từ `2,0869` m (`cv`) và `4,9406` m (`ctrv`) xuống `1,1749` m; và giảm `miss_rate` từ `32,61%` (`cv`) và `57,98%` (`ctrv`) xuống `18,10%`. Trên `eval`, xu hướng giữ nguyên (`fde6` của `multi` là `1,3420` m — trung vị `1,3071` m ≤ ngưỡng 1,775 m — so với `2,4085` m của `cv` và `5,4357` m của `ctrv`). Lý do `ctrv` kém nhất dù có suy giảm $\tau = 3\text{ s}$ là ước lượng $\omega$ từ cửa sổ $1{,}0\text{ s}$ vận tốc bị nhiễu khi xe chỉ lắc nhẹ hoặc đang bắt đầu/kết thúc chuyển làn: ngoại suy cung tròn không có ràng buộc tâm làn khiến xe bị kéo chệch khỏi đường ở $t = 6\text{ s}$. Ngược lại, `multi` chiếu lên hệ Frenet và dùng smoothstep bậc 5 đưa xe về tâm làn đích.
2. **Độ hiệu chỉnh xác suất và so $p^*$ chọn trên tuning với 0,2:**
   - Trên `tuning`, `min_fde6` của `multi` đạt `0,7964` m trong khi `brier_min_fde6` là `0,9391` (chênh lệch $(1 - p_{\text{best}})^2 \approx 0{,}1427 \implies p_{\text{best}}$ trung bình quanh $0{,}62$). Trên `eval`, khoảng cách này là $1{,}0920 - 0{,}9350 = 0{,}1570$. Điều này cho thấy trọng số viết tay (`prior=(0.8, 0.1, 0.1)`, `v_lat=0.6`, `sigma_vd=0.4`) hiệu chỉnh ở mức vừa phải: thiên mạnh về mode giữ làn (`0,8`) nên khi xe thực sự đổi làn, xác suất của mode đổi làn chỉ vượt `0,2` ở sát thời điểm xâm nhập (`lead` trung bình ở $p^* = 0{,}2$ chỉ đạt `0,31` s trên `tuning` và `0,07` s trên `eval`).
   - Tiêu chí trên `tuning` chọn $p^* = 0{,}20$, trùng đúng mốc `0,2`: tại $p^* = 0{,}20$, chi phí phanh trung bình trên `tuning` đạt cực tiểu `1,00` (`4/4` seed cảnh báo kịp, chỉ 1 báo giả/seed), thấp hơn hẳn $p^* = 0{,}10$ (`cost = 2,00`, 2 báo giả/seed) và $p^* = 0{,}30$ (`cost = 2,75`, bỏ sót 2/4 seed).
   - **ADE so với chi phí quyết định phanh:** `ADE` đo sai số hình học trung bình trên toàn bộ mọi track (kể cả xe chạy thẳng nền), phần lớn bị chi phối bởi mode xác suất cao nhất (`giữ làn`), trong khi quyết định phanh phụ thuộc vào phần đuôi phân bố — tức xác suất đặt lên mode *cắt làn* thiểu số và `lead time` trước $t_{\text{int}}$. Khi gặp lỗi cảm biến ẩn ở `eval` (đặc biệt `radar latency` trên seed `4649646558981381772`), vận tốc ngang ước lượng bị trễ làm `multi` không kịp đẩy xác suất mode đổi làn qua $0{,}20$ trước $t_{\text{int}}$, dẫn đến bỏ sót (`cost = 5,0`).
3. **Đối chiếu dự đoán ban đầu:** Hoàn toàn khớp trên cả ba mô hình (`multi < cv < ctrv` theo `ADE`, `FDE@6s`, `miss_rate`, `brier_min_fde6`) và đường cong chi phí chữ U theo $p^*$ với đáy đúng tại $p^* = 0{,}2$.

---

## C · Chẩn đoán

### Dự đoán ban đầu (trước khi chạy TN C)
- **Thời điểm ghi:** `2026-12-10T11:43:27.115785+07:00` (`prediction_sha`: `d708fd54ea36`)
- **Nội dung:** *"Với lỗi bias (radar/camera) và latency (camera), tín hiệu sớm xuất hiện qua innovation leave-one-out: NIS tăng vọt và mất tính trắng do cùng dấu kéo dài sau onset, giúp GLR bias (|Σ nn|²/n) và GLR latency ((Σ gn·nn)²/Σ|gn|²) vượt ngưỡng; với dropout (LiDAR), khoảng trống timestamp > 1 s xuất hiện ngay khi mất quét. Bù tinh chỉnh τ̂ (refine_tau=True) sẽ giảm RMSE vị trí trên lỗi latency so với False, đưa nis_mean về dải ổn định và tăng MOTA sau sửa, trong khi dropout không bù được bằng phép hiệu chỉnh đo và vẫn phụ thuộc giới hạn coast/gating của tracker."*

### Dấu vết trước `reveal` và bảng đối chiếu trên `eval`
- **Commit chẩn đoán trước reveal:** `3b7259f`
- **Thời điểm `diagnose`:** `2026-12-10T11:55:20.659345+07:00` (`lag = 0,10 s`)
- **Thời điểm `reveal`:** `2026-12-10T11:57:22.826710+07:00`
- **Cấu hình chọn trên `tuning`:** `refine_tau = True` (trên 4 seed `tuning`: `rmse_pos` trung bình giảm từ `0,6481` m khi `False` xuống `0,6406` m khi `True`, riêng seed `camera latency` giảm `rmse_pos` từ `0,6640` m xuống `0,6340` m và tăng `mota` từ `0,7521` lên `0,8199`; cả 4/4 seed `tuning` đều `correct = True`).

Dưới đây là toàn bộ 4 hàng `eval` lọc từ [C.csv](../../src/av/results/C.csv) (`split = 'eval'`, `lag = 0,10 s`, `refine_tau = True`):

| `seed` (`eval`) | Ground truth (`reveal`) | `diagnosis` (trước reveal) | `applied` | `correct` | `onset_error` (s) | `tau_hat` (s) | `pre_rmse_pos` → `rmse_pos` (m) | `pre_nis_mean` → `nis_mean` | `pre_mota` → `mota` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `7930412957765739381` | `camera bias` (`9,85 s`) | `camera latency` (`25,35 s`, `score=34,31`) | `camera bias` | `False` | — | — | 0,5846 → 0,5834 | 1,0284 → 1,0309 | 0,8883 → 0,8751 |
| `4649646558981381772` | `radar latency` (`8,56 s`, `τ=0,40 s`) | `radar latency` (`8,60 s`, `score=114,52`) | `radar latency` | `True` | 0,04 | 0,3843 | 0,7726 → **0,7166** | 1,0779 → 1,0531 | 0,6889 → **0,7087** |
| `9207322399785016822` | `camera dropout` (`9,04 s`) | `camera dropout` (`8,95 s`, `score=8,40`) | `camera dropout` | `True` | 0,09 | — | 0,5129 → 0,5129 | 1,0089 → 1,0089 | 0,8436 → 0,8436 |
| `2195440461162312251` | `radar dropout` (`11,54 s`) | `radar dropout` (`11,50 s`, `score=7,80`) | `lidar bias` | `True` | 0,04 | — | 0,5989 → 0,5996 | 0,9567 → 0,9561 | 0,7321 → **0,7394** |

### Phân tích kết quả TN C và đối chiếu code
1. **So sánh trước và sau bù lỗi (`pre_*` vs sau sửa):**
   - Độ đúng chẩn đoán trên `eval` đạt **3/4 = 0,75** (đạt ngưỡng verifier $\ge 0{,}75$); với 3 seed đúng, `onset_error` rất sát thực tế (chỉ `0,04–0,09` s).
   - Ở lỗi `radar latency` (`4649646558981381772`), tinh chỉnh `tau_hat = 0,3843 s` (sát giá trị ẩn `0,40 s`) giúp `rmse_pos` giảm từ `0,7726` m xuống `0,7166` m, `rmse_vel` giảm từ `0,5144` xuống `0,4563` m/s, `mota` tăng từ `0,6889` lên `0,7087`, `HOTA` tăng từ `0,6254` lên `0,6297` và `nis_mean` dịch về gần 1 (`1,0779 → 1,0531`).
   - Ở lỗi `camera dropout` (`9207322399785016822`), không có phép bù bias/latency nào áp dụng nên các chỉ số trước/sau giữ nguyên (`mota = 0,8436`, `nis_mean = 1,0089`). Ở `radar dropout` (`2195440461162312251`), chẩn đoán top-1 đúng `radar dropout` (`onset_error = 0,04 s`), nhưng vì `run_fixed` chỉ thử các giả thuyết `bias`/`latency` trong `candidates` nên ứng viên phụ `lidar bias` (nhiễu ngẫu nhiên vượt nhẹ ngưỡng `score > 1`) được thử và giữ nguyên `rmse_pos ≈ 0,599` m (`mota` tăng nhẹ `0,7321 → 0,7394`).
   - **Giải thích 1 trường hợp đoán sai loại lỗi (`7930412957765739381`):** Ground truth là `camera bias` (`onset = 9,85 s`, `range_scale = 1,12`, `d_bearing = 0,08 rad`). Trong `diagnose`, camera có $m = 2$ nên ngưỡng bias là $\text{thr}_b = 25 + 5 \times 2 = 35$, cao hơn ngưỡng latency $\text{thr}_l = 25$. Ở đoạn cuối quỹ đạo ($t \ge 25{,}35\text{ s}$), thành phần đạo hàm thời gian `g` của camera tương quan với `nu`, đẩy `score_l = 34,31` nhỉnh hơn `score_b` của bias, dẫn tới `diagnose` chọn `camera latency` (`correct = False`). Đáng chú ý là khi `run_fixed` chạy thử tối đa 3 giả thuyết đầu bằng `fit_score`, giả thuyết `camera bias` đứng kế tiếp cho `fit_score` tốt hơn nên `applied` lại áp đúng `camera bias`. Vì đã commit trước `reveal`, tôi giữ nguyên code `diagnose` theo đúng quy tắc bài.
2. **Tín hiệu và vị trí code liên quan:**
   - **Leave-one-out NIS:** Trong [scaffold.py](../../src/av/av_lab/scaffold.py#L321-L340), `loo_innovations` chạy 3 tracker `Tracker(passive=(code,))` (với `monitor_gate = 60.0` ở [scaffold.py](../../src/av/av_lab/scaffold.py#L80)) để hai cảm biến lành dẫn track còn cảm biến bị giữ ở chế độ thụ động chỉ ghi `nu`, `sd`, `nis` và đạo hàm `g = (z_hat(t-h) - z_hat(t))/h` (`time_derivative`).
   - **Quét offset & nhất quán / độ trắng:** Trong [solution.py](../../src/av/av_lab/solution.py), `nis_statistic` tính $d^2 = \nu^\top S^{-1} \nu$, `nis_consistency` kiểm tra tỷ lệ trong dải $\chi^2$, `innovation_whiteness` đo tự tương quan $\rho[k]$ để phát hiện innovation không trắng, `estimate_time_offset` (kết hợp `nis_scan_runner` trong [scaffold.py](../../src/av/av_lab/scaffold.py#L342-L353)) quét lưới $\tau$ tối thiểu hóa trung bình NIS/dof và nội suy parabol, còn `diagnose` dùng tổng tích luỹ ngược chuẩn hóa `nn = nu/sd`, `gn = g/sd` để tính GLR cho `bias` và `latency`, kết hợp kiểm tra khoảng trống `gaps > 1.0 s` cho `dropout`.
   - **Vì sao `nis_mean` trên cả hai split thường hơi sát 1 hoặc hơi thấp sau gating (nhưng ở đây `nis_mean ≈ 1,02`):** Các phép đo nằm ngoài cổng $\chi^2$ (với $p = 0{,}99$, tức 1% đuôi trên phân phối $\chi^2$) bị `gate_and_associate` cắt bỏ khỏi chuỗi NIS của track hợp nhất; việc cắt cụt phân phối $\chi^2$ làm giá trị trung bình NIS thực nghiệm có xu hướng lệch thấp hơn bậc tự do lý thuyết nếu nhiễu thực khớp mô hình `NOISE_TUNED`, đồng thời khi có lỗi nhẹ hoặc nhiễu lân cận cổng thì phần còn lại kéo trung bình quanh `0,95–1,08`.
3. **Giới hạn của `coast` và `gating` với `dropout`:**
   - Khi cảm biến mất quét (`dropout` kéo dài `2,2–3,0 s` mỗi cửa sổ trong `FusionNight`), track trong `Tracker.prune` ([scaffold.py](../../src/av/av_lab/scaffold.py#L223)) chỉ được phép chạy `coast` tối đa `max_coast = 1,5 s` (hoặc đến khi phương sai vị trí $P_{0,0} > 100\text{ m}^2$). Do thời gian mất radar vượt `1,5 s` (và camera/LiDAR ở góc hẹp hoặc bị che khuất không bù kịp cho xe ở xa > 60–70 m), track bị xóa sớm rồi khởi tạo lại với ID mới khi cảm biến hồi phục — giải thích trực tiếp vì sao seed `2195440461162312251` (`radar dropout`) có tới `id_switches = 7` và `IDF1 = 0,5346` trong khi `camera dropout` vẫn còn LiDAR/radar tầm xa giữ track (`id_switches = 0`, `IDF1 = 0,9233`).
   - Về `gating`: khi `coast` lâu, hiệp phương sai dự đoán $P$ phình to kéo theo $S = H P H^\top + R$ lớn, làm cổng Mahalanobis rộng ra và dễ ghép nhầm clutter/xe lân cận; ngược lại, nếu lỗi chưa phát hiện khiến $x$ lệch xa số đo thật vượt cổng $\chi^2$, số đo đúng bị từ chối và làm mất track hoàn toàn (đó cũng là lý do `loo_innovations` phải dùng `monitor_gate = 60.0` riêng).
4. **Đối chiếu dự đoán ban đầu:** Dự đoán đúng cơ chế phát hiện sớm từ LOO GLR (`radar latency` `score = 114,52`, `onset_error = 0,04 s`) và gap `> 1 s` (`camera/radar dropout` `onset_error = 0,04–0,09 s`), đúng tác dụng của `refine_tau=True` trên lỗi `latency`, và đúng việc `dropout` không bù được bằng hiệu chỉnh đo mà bị chi phối bởi `max_coast = 1,5 s` và `gating`. Điểm dự đoán chưa lường hết là sự cạnh tranh giữa GLR `latency` và `bias` ở camera khi $\text{thr}_l < \text{thr}_b$.

---

## Giới hạn và tái lập

### Ba giới hạn và điều kiện áp dụng kết luận
1. **Nhiễu radar mô phỏng so với thực tế (sim-to-real gap):** Trong [fusion_night.py](../../src/av/avsim/scenarios/fusion_night.py#L228-L236), radar giả lập phát tối đa 1 detection/actor với nhiễu Gaussian độc lập theo tầm (`0,25 + 0,004 r` m ở range, `0,025*(1+0.1*rain)` rad ở góc, `0,12` m/s ở range-rate), clutter Poisson rời rạc và xác suất phát hiện cố định (`0,95` hoặc `0,5` khi bị che). Trên radar thực tế (ví dụ Continental ARS408-21 ở phụ lục [READING.md](../../docs/READING.md)), đo đạc chịu đa tia (multipath) dưới gầm xe/rào chắn, phản xạ giả (ghost targets) có tương quan không gian, đa điểm phản xạ trên cùng thân xe tải dài, phân bố nhiễu đuôi nặng (heavy-tailed) và hiện tượng gập vận tốc Doppler (aliasing). Do đó, kết luận rằng cổng $\chi^2$ Gaussian và `NOISE_TUNED` giữ `nis_in_band ≈ 0,96` chỉ đúng trong điều kiện lỗi đo xấp xỉ Gaussian và không có nhiều điểm phản xạ giả kết cụm gần mục tiêu thật.
2. **Giả định đường thẳng nhiều làn và mô hình động học CV trong tracker:** `Tracker` dùng mô hình CV 4 trạng thái `[x, y, vx, vy]` và `predict_multimodal` giả định 3 mode bám làn trên đường không có tương tác giữa các xe (không mô hình hóa xe phía trước cản đường khi chuyển làn) với `prior = (0.8, 0.1, 0.1)` cố định. Các con số `ADE/FDE` và ngưỡng $p^* = 0{,}2$ chỉ có hiệu lực trên kịch bản cao tốc ít khúc cua gắt và mật độ xe thưa kiểu `FusionNight`; ở ngã tư đô thị hoặc đường cong bán kính nhỏ, `CV` và 3 mode bám làn sẽ mất hiệu lực nếu không có bản đồ giao lộ và tương tác đa tác nhân.
3. **Giả định một lỗi đơn, bước nhảy cố định sau `onset`:** Thuật toán `diagnose` quét từ `onset` đến cuối chuỗi và giả định chỉ có một cảm biến bị một loại lỗi ổn định (bias hằng/tỉ lệ, trễ hằng, hoặc dropout rời rạc), đồng thời `run_fixed` chỉ bù được `bias` và `latency`. Khi cảm biến trôi dần theo thời gian (ramp drift — cần `cusum` ở phần bonus để phát hiện sớm), lỗi xảy ra đồng thời trên hai cảm biến, hoặc lỗi ở cuối đoạn kịch bản (ít mẫu sau `onset`), độ chính xác chẩn đoán và ước lượng $\tau$ sẽ giảm đáng kể.

### Lệnh chạy lại, kết quả verifier và bằng chứng BONUS
- **Lệnh chạy lại và kiểm chứng (từ `src/av/`):**
  ```powershell
  .\.venv\Scripts\python.exe -X utf8 -m pytest -q tests
  .\.venv\Scripts\python.exe -X utf8 run_lab.py check --mssv 2A202603881
  .\.venv\Scripts\python.exe -X utf8 verify.py --mssv 2A202603881 --rerun
  ```
- **Kết quả kiểm thử `pytest`:** `30 passed, 1 skipped` (chỉ bỏ qua `test_hota_matches_track4_original_at_every_alpha` do không đặt biến môi trường `TRACK4_SIM`).
- **Kết quả tổng hợp trên `eval` (từ `verify.py --mssv 2A202603881 --rerun`):**
  - `rmse_pos` (trung vị `eval` sau sửa TN C): `0,59147 m` (ngưỡng $\le 0{,}894$) — **PASS**
  - `mota`: `0,79149` (ngưỡng $\ge 0{,}677$) — **PASS**
  - `HOTA`: `0,67496` (ngưỡng $\ge 0{,}560$) — **PASS**
  - `IDF1`: `0,90037` (ngưỡng $\ge 0{,}703$) — **PASS**
  - `nis_in_band`: `0,95800` (ngưỡng $\ge 0{,}762$) — **PASS**
  - `NIS/dof` (`nis_mean`): `1,01987` (ngưỡng $[0{,}6;\, 1{,}6]$) — **PASS**
  - `nees_in_band`: `0,72842` (ngưỡng $\ge 0{,}540$) — **PASS**
  - `fde6` (TN B `multi`): `1,30710 m` (ngưỡng $\le 1{,}775$) — **PASS**
  - `diagnosis_accuracy`: `0,75000` (ngưỡng $\ge 0{,}75$) — **PASS**
- **Bằng chứng phần BONUS (đã cài đặt trong [solution.py](../../src/av/av_lab/solution.py#L620-L708) và qua 3/3 test trong [test_todos.py](../../src/av/tests/test_todos.py#L252-L292)):**
  - `ci_fuse` (B1 — Covariance Intersection): tìm $\omega \in [0, 1]$ trên lưới 101 điểm cực tiểu hóa $\operatorname{tr}(P)$ với $P^{-1} = \omega P_a^{-1} + (1 - \omega) P_b^{-1}$; đảm bảo $P \succeq P_{\text{KF}}$ khi tương quan chéo chưa biết (`test_bonus_covariance_intersection_is_consistent` PASS).
  - `oosm_reprocess` (B2 — Out-of-Sequence Measurement): dùng `copy.deepcopy` khôi phục snapshot ngay trước thời điểm $t_{\text{scan}}$, chèn phép đo đến muộn đúng thứ tự thời gian và chạy lại chuỗi `predict`/`update` (`test_bonus_oosm_reprocess_inserts_late_scan_in_order` PASS).
  - `cusum` (B3 — CUSUM một phía): tích luỹ $g_k = \max(0, g_{k-1} + s_k - \nu)$ với $\nu = 1{,}5$, báo động khi $g_k > h = 4{,}5$; phát hiện dịch mức chỉ sau 3 mẫu với `alarm_index = 53` và không báo giả khi chuỗi ổn định (`test_bonus_cusum_alarms_after_shift` PASS).
