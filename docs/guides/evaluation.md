# Hướng dẫn đánh giá SceneTIQ

Tài liệu này hướng dẫn đánh giá toàn bộ hệ thống, từ chuẩn bị dữ liệu, chạy trên GPU đến chấm điểm. Quy tắc kỹ thuật của bộ đánh giá nằm ở [docs/agents/evaluation.md](../agents/evaluation.md) và [docs/agents/evaluation-referit.md](../agents/evaluation-referit.md).

## 0. Tổng quan

Có hai bộ dữ liệu, mỗi bộ đóng gói thành một **bundle**. Mọi bundle đi qua cùng ba bước:

1. **Trên máy:** tạo bundle từ dữ liệu gốc, nén zip và upload lên Google Drive (hoặc Kaggle dataset).
2. **Trên GPU:** chạy `notebooks/gpu_server.ipynb` với `MODE = "evaluation"`.
3. **Trên máy:** tải kết quả về rồi chấm điểm bằng `score.py`.

| Bundle | Dữ liệu | Số Query | Đánh giá |
|---|---|---|---|
| `bundle.zip` | ScanNet++ val, 10 scene, 80 View mỗi scene | 638 Query tự sinh (nhóm A–D) | Reconstruction, Perception, Grounding |
| `bundle-scannet.zip` | ScanNet v2 val, 5 scene | 250 ScanRefer + 250 Nr3D | Grounding trên benchmark chuẩn |

Mỗi **run** cấp cho các tầng một loại đầu vào, để mỗi tầng được chấm mà không mang sai số của tầng trước:

| Run | Reconstruction | Perception | Dùng để chấm |
|---|---|---|---|
| `photos` | DA3 từ ảnh, đám mây điểm 1,5 cm | SAM2 + MaskClustering | Reconstruction, Perception đầu-cuối, cả hệ thống; ScanRefer chỉ từ ảnh |
| `gt-mesh` | mesh, depth và pose thật | SAM2 + MaskClustering | Perception theo giao thức Open3DIS; ScanRefer với proposal dự đoán |
| `gt-instances` | mesh, depth và pose thật | Instance thật | Grounding không bị lỗi phân đoạn; ScanRefer với proposal GT; Nr3D |
| `gt` (tuỳ chọn) | đám mây điểm từ depth và pose thật | SAM2 + MaskClustering | Perception khi depth và pose hoàn hảo |

## 1. Cần có

- `uv` trên máy (Windows PowerShell trong các lệnh bên dưới).
- Google Drive và một GPU runtime chạy được Jupyter với Python 3.13: Colab (A100 hoặc L4) hoặc Kaggle. GPU chỉ chạy DA3, GeoCalib và SAM2; Qwen3-VL và hai model nhúng chạy qua OpenRouter, nên cần secret `OPENROUTER_API_KEY`. Chưa đo lại mức bộ nhớ tối thiểu.
- Dữ liệu gốc:

| Dữ liệu | Ví dụ vị trí | Upload? |
|---|---|---|
| ScanNet++ val theo bố cục Open3DIS (`Scannetpp_2D_5interval`, `Scannetpp_3D`) | `D:\repos\dataset3d\Scannetpp` | không |
| ScanNet v2 (`scans/<scene>/`, `scannetv2-labels.combined.tsv`, `scannetv2_val.txt`) | `D:\repos\dataset3d\scannet-dataset\data` | không |
| `ScanRefer_filtered_val.json`, `nr3d.csv` | `D:\repos\dataset3d\scanrefer`, `D:\repos\dataset3d\nr3d` | không |

Với ScanNet, mỗi scene cần trong `scans/<scene>/`: `<scene>.sens`, `<scene>_vh_clean_2.ply`, `<scene>.aggregation.json`, `<scene>_vh_clean_2.0.010000.segs.json`, `<scene>.txt`. Nếu đã có frame giải nén ở `extracted/<scene>/{color,depth,pose,intrinsic}` thì không cần `.sens`. Chỉ cần tải 5 scene trong `datasets/scannet/scenes.txt`: các scene val `_00` có ít nhất 50 câu ScanRefer và 50 câu Nr3D, chọn rải đều.

## 2. Tạo bundle trên máy

**ScanNet++:**

```powershell
cd D:\repos\scenetiq
uv run --with torch python scripts/scannetpp_eval/prepare.py --dataset D:\repos\dataset3d\Scannetpp --out datasets/scannetpp/eval --views 80 --scenes 0d2ee665be 25f3b7a318 3db0a1c8f3 5748ce6f01 6115eddb86 9071e139d9 acd95847c5 c4c04e6d6c e7af285f7d fb5a96b1a2
Compress-Archive -Path datasets/scannetpp/eval/bundle -DestinationPath datasets/scannetpp/eval/bundle.zip
```

- Query được sinh tự động từ ground truth theo cùng một cách cho mọi scene, tối đa 3 Query cho mỗi loại trong mỗi scene.
- Depth trong bundle chỉ giữ các pixel khớp mesh ground truth (sai lệch ≤ 5%), để run `gt` không dựng các vùng nhìn xuyên qua cửa ra ngoài phòng.
- Chạy thử một scene: `--scenes 0d2ee665be`.

**ScanNet (ScanRefer + Nr3D):**

```powershell
$SCANNET = "D:\repos\dataset3d\scannet-dataset\data"
uv run python scripts/scannetpp_eval/prepare_referit.py --scannet $SCANNET --scanrefer D:\repos\dataset3d\scanrefer\ScanRefer_filtered_val.json --nr3d D:\repos\dataset3d\nr3d\nr3d.csv --val-list $SCANNET\scannetv2_val.txt --scenes (Get-Content datasets/scannet/scenes.txt) --max-per-scene 50 --out datasets/scannet/eval
Compress-Archive -Path datasets/scannet/eval/bundle -DestinationPath datasets/scannet/eval/bundle-scannet.zip
```

`--max-per-scene 50` lấy 50 câu ScanRefer và 50 câu Nr3D mỗi scene, tức 250 câu mỗi benchmark (bằng số mẫu VLM-Grounder dùng).

Mỗi lệnh tạo hai thư mục: `bundle/` (ảnh, depth, pose, mesh, Query) được nén và upload; `truth/` (ground truth) ở lại trên máy để chấm điểm. Upload file zip lên Drive, ví dụ `MyDrive/scenetiq/`.

## 3. Chạy trên GPU

1. Mở notebook: Colab → **File → Open notebook → GitHub**, nhập `luatducvo/scenetiq`, chọn `notebooks/gpu_server.ipynb` (hoặc dùng nút Kaggle trong `README.md`). Chọn runtime có GPU và Python 3.13.
2. Trong cell tham số, đổi:

   ```python
   MODE = "evaluation"
   BUNDLE = None
   RESULTS = None
   RUNS = ["photos", "gt-mesh", "gt-instances"]
   ```

   - `BUNDLE = None` tự tìm `bundle*.zip` hoặc thư mục có `manifest.json` trong `/kaggle/input`, Drive, `/content` và thư mục làm việc, sâu tối đa 4 cấp. Khi tìm thấy nhiều bundle, notebook dừng với lỗi `several bundles`; khi đó đặt đường dẫn, ví dụ `BUNDLE = "/content/drive/MyDrive/scenetiq/bundle-scannet.zip"`.
   - `RESULTS = None` ghi kết quả vào `MyDrive/scenetiq/<benchmark>-results` (`scannetpp-results` hoặc `scannet-results`) khi có Drive, ngược lại vào thư mục làm việc. Kết quả trên Drive còn lại khi runtime bị ngắt; chạy lại sẽ bỏ qua scene đã xong (đã có `timings.json`).
   - `RUNS`: các run chạy chung một process theo từng scene, nên model chỉ tải một lần và các run sau dùng lại kết quả parse của run đầu. Muốn nhanh thì chạy `["gt-instances"]` trước, vì đó là kết quả chính của Grounding Layer; các run cũng có thể chia ra nhiều runtime, mỗi runtime một `RUNS`.
3. **Runtime → Run all.** Ở chế độ này notebook tự tắt backend (hai việc không vừa bộ nhớ GPU cùng lúc) và mount Drive trên Colab. Mỗi bước in một dòng `... ok`, dòng `evaluating <bundle> into <results>` cho biết bundle và nơi ghi kết quả, mỗi scene in `<run>/<scene>: ok` hoặc `failed, see error.txt`. Xong, notebook nén thư mục kết quả thành zip.
4. Đánh giá xong, đổi lại `MODE = "backend"` và chạy lại mọi cell để bật backend; runtime, bản clone và phần cài đặt được dùng lại.

Thời gian tham khảo: khoảng 3–5 phút pipeline mỗi scene, cộng khoảng 1,5 giây mỗi Query.

Mỗi scene trong `<results>/<run>/<scene>/` gồm:

| File | Nội dung |
|---|---|
| `reconstruction/` | Reconstruction và Instance của SceneTIQ |
| `cameras.npz` | Pose camera ước lượng, dùng để căn với ground truth |
| `views.npz` | Depth và camera của từng View, dùng để chấm depth và cho `resegment.py` |
| `masks.npz` | Mask SAM2 đã ghi (không có ở `gt-instances`), dùng cho `resegment.py` |
| `answers.json` | Câu trả lời của mọi Query, có parser và không parser |
| `replay.json`, `replay_embeddings.npz` | Bản ghi parse, khớp nhãn và embedding, dùng cho `replay.py` |
| `query_embeddings.npz` | Embedding của nguyên câu Query |
| `timings.json` | Thời gian và bộ nhớ GPU từng Stage, thời gian từng Query |
| `error.txt` | Chỉ có khi scene lỗi |

## 4. Chấm điểm trên máy

Tải thư mục kết quả từ Drive về `datasets/<bộ dữ liệu>/eval/results`, sao cho mỗi run là một thư mục `results/<run>`. Bỏ những run chưa chạy khỏi `--results`.

**ScanNet++:**

```powershell
uv run --with sentence-transformers python scripts/scannetpp_eval/score.py --truth datasets/scannetpp/eval/truth --bundle datasets/scannetpp/eval/bundle --results photos=datasets/scannetpp/eval/results/photos gt-mesh=datasets/scannetpp/eval/results/gt-mesh gt-instances=datasets/scannetpp/eval/results/gt-instances --out datasets/scannetpp/eval/report
```

`report/report.md` có một phần cho mỗi tầng, cuối là thời gian chạy; `reconstruction.csv`, `perception.csv`, `grounding.csv` chứa số liệu theo scene và theo Query:

- **Reconstruction** (`photos`, `gt`): ATE, AbsRel và δ<1.25 của depth, Chamfer, F@5cm.
- **Perception** (mọi run trừ `gt-instances`): AP class-agnostic so với ISBNet, tỉ lệ vật tìm được ở IoU 0.25 và 0.5.
- **Grounding** (mọi run; con số của tầng là `gt-instances`): nhóm A–D, từng loại Query, từng họ Relation, vật vắng mặt, ablation không parser, AP gọi tên tự do theo OE-3DIS (thêm `--no-open-ended` để bỏ bảng này).

Chấm riêng một tầng: `eval_reconstruction.py` (cần `--bundle`), `eval_perception.py` hoặc `eval_grounding.py`, cùng tham số.

**ScanNet (ScanRefer + Nr3D):**

```powershell
uv run python scripts/scannetpp_eval/score.py --truth datasets/scannet/eval/truth --bundle datasets/scannet/eval/bundle --results photos=datasets/scannet/eval/results/photos gt-mesh=datasets/scannet/eval/results/gt-mesh gt-instances=datasets/scannet/eval/results/gt-instances --out datasets/scannet/eval/report
```

`report/report.md` có mục "Grounding benchmarks (ScanRefer, Nr3D)" đặt số của SceneTIQ cạnh các số zero-shot đã công bố:

- **ScanRefer** (Acc@0.25, Acc@0.5, chia Unique/Multiple): `photos` so với các phương pháp chỉ dùng ảnh, `gt-mesh` với các phương pháp dùng proposal dự đoán, `gt-instances` với proposal GT.
- **Nr3D** (Overall, Easy, Hard, View-Dependent, View-Independent): chỉ `gt-instances`.

## 5. Đo thay đổi không cần GPU

Phần lớn thay đổi đo lại được trên CPU từ kết quả đã ghi:

| Thay đổi | Cách đo |
|---|---|
| Xếp hạng Query: cổng nhãn, công thức điểm, tỉ lệ cắt, hàm điểm Relation, thuộc tính | `replay.py` rồi chấm bản sao |
| Kích thước voxel, tham số MaskClustering, số View được mask | `resegment.py` trên `views.npz` và `masks.npz` |
| Prompt parser, bộ khớp nhãn, encoder, Captioning, DA3, SAM2, bộ xếp hạng lại | phải chạy lại trên GPU |

```powershell
uv run python scripts/scannetpp_eval/replay.py --results datasets/scannetpp/eval/results/gt-instances --out datasets/scannetpp/eval/replayed/gt-instances
uv run python scripts/scannetpp_eval/eval_grounding.py --truth datasets/scannetpp/eval/truth --results gt-instances=datasets/scannetpp/eval/replayed/gt-instances --out datasets/scannetpp/eval/report-replayed

uv run python scripts/scannetpp_eval/resegment.py --results datasets/scannetpp/eval/results/photos --truth datasets/scannetpp/eval/truth --variant base: --variant views40:mask_views=40 --variant strict:mc_consensus=0.5
```

- `replay.py` dùng lại parse đã ghi. Nếu `replay_misses.json` của một scene có mục nào (code mới cần một chuỗi chưa được ghi), Query đó bị bỏ khỏi bản sao; muốn đủ thì chạy lại trên GPU.
- Mỗi `--variant` của `resegment.py` là `tên:khoá=giá trị,...` với khoá `voxel`, `mask_views` hoặc `mc_<trường của ClusterSettings>`; `base:` là cấu hình hiện tại. Kết quả `gt-mesh` cần thêm `--bundle`. Mỗi variant mất vài giây mỗi scene.

## 6. Cập nhật code trên runtime đang kết nối

Chạy lại mọi cell: cell khởi động reset bản clone về `origin/<BRANCH>` rồi chạy `runtime.py` mới, bước cài đặt bỏ qua khi `uv.lock` và `pyproject.toml` không đổi. Không cần ngắt runtime hay mở lại notebook. Chỉ khi notebook có thêm tham số mới mới phải mở lại từ GitHub; notebook báo rõ thiếu tham số nào.

## 7. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `no prepared bundle ...` | Chưa upload bundle, hoặc nó nằm sâu hơn 4 cấp thư mục; đặt `BUNDLE` |
| `several bundles ...; set BUNDLE` | Đặt `BUNDLE` là đường dẫn tới bundle cần chạy |
| `SceneTIQ needs Python 3.13` | Đổi runtime sang bản có Python 3.13 |
| `no NVIDIA GPU is visible` | Chọn runtime có GPU |
| CUDA out of memory | Dùng GPU lớn hơn (A100) |
| `<run>/<scene>: failed` | Xem `error.txt` của scene đó |
| `prepare.py` báo `manual query ... drops unkept targets` | Đáp án của một Query viết tay (`--manual`) không có đủ View nhìn thấy; tăng `--views` hoặc sửa Query |
