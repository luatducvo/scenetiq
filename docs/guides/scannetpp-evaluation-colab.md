# Chạy evaluation ScanNet++ trên Colab

Quy trình gồm ba phần: tạo bundle trên máy, chạy `notebooks/gpu_server.ipynb` ở chế độ `MODE = "evaluation"` trên Colab, rồi chấm điểm trên máy. Đây cũng là notebook chạy backend, nên một runtime dùng được cho cả hai việc. Chi tiết kỹ thuật của bộ đánh giá nằm ở [docs/agents/evaluation.md](../agents/evaluation.md).

## Cần có

- Dữ liệu ScanNet++ val theo bố cục Open3DIS (`Scannetpp_2D_5interval`, `Scannetpp_3D`), ví dụ ở `D:\repos\dataset3d\Scannetpp`.
- `uv` trên máy; tài khoản Google Drive và Colab có GPU lớn (A100 hoặc L4). Qwen3-VL 8B, SigLIP2 và Qwen3-Embedding cùng nằm trên GPU, nên T4 nhiều khả năng không đủ bộ nhớ.

## 1. Tạo bundle trên máy

```powershell
cd D:\repos\scenetiq
uv run --with torch python scripts/scannetpp_eval/prepare.py --dataset D:\repos\dataset3d\Scannetpp --out datasets/scannetpp/eval --views 80 --scenes 0d2ee665be 25f3b7a318 3db0a1c8f3 5748ce6f01 6115eddb86 9071e139d9 acd95847c5 c4c04e6d6c e7af285f7d fb5a96b1a2
Compress-Archive -Path datasets/scannetpp/eval/bundle -DestinationPath datasets/scannetpp/eval/bundle.zip
```

- 10 scene cho 638 Query, tất cả sinh tự động từ ground truth theo cùng một cách (mỗi loại tối đa 3 Query mỗi scene).
- Depth trong bundle chỉ giữ các pixel khớp mesh ground truth (sai lệch ≤ 5%), để chế độ `gt` không fuse vùng nhìn xuyên qua cửa ra ngoài phòng.
- Chỉ chạy thử một scene: `--scenes 0d2ee665be`.
- `datasets/scannetpp/eval/truth` ở lại trên máy để chấm điểm; chỉ `bundle.zip` được upload.

Upload `datasets/scannetpp/eval/bundle.zip` lên Google Drive, ví dụ `MyDrive/scenetiq/bundle.zip`. Notebook tự tìm file `bundle*.zip` (hoặc thư mục có `manifest.json`) trong Drive, `/content` và `/kaggle/input`, sâu tối đa 3 cấp thư mục, rồi tự giải nén.

## 2. Chạy notebook trên Colab

1. Colab: **File → Open notebook → GitHub**, nhập `luatducvo/scenetiq`, chọn `notebooks/gpu_server.ipynb`.
2. **Runtime → Change runtime type**: chọn GPU A100 hoặc L4. Notebook cần Python 3.13.
3. Notebook chỉ có hai cell code: cell tham số và cell khởi động (kéo code mới rồi chạy `notebooks/runtime.py`). Ở chế độ đánh giá, notebook tự mount Google Drive trên Colab (Colab sẽ hỏi quyền truy cập). Trong cell tham số chỉ cần đổi `MODE`:

   ```python
   MODE = "evaluation"
   BUNDLE = None
   RESULTS = None
   RUNS = ["photos", "gt-mesh", "gt-instances"]
   ```

   - `MODE = "evaluation"` tắt backend nếu đang chạy (hai việc không vừa bộ nhớ GPU cùng lúc) rồi chạy đánh giá. Xong thì đổi lại `MODE = "backend"` và chạy lại mọi cell để bật backend; không cần ngắt runtime, phần clone và cài đặt được dùng lại, tunnel vẫn giữ.

   - `BUNDLE = None` tự tìm bundle; đặt đường dẫn tới thư mục bundle hoặc file `.zip` nếu có nhiều bundle.
   - `RESULTS = None` ghi kết quả vào `MyDrive/scenetiq/<benchmark>-results` (với bundle ScanNet++ là `scannetpp-results`) khi có Drive (còn lại khi runtime bị ngắt; chạy lại sẽ bỏ qua scene đã xong, tức có `timings.json`), ngược lại vào thư mục làm việc.
   - Mỗi run cấp cho từng tầng một loại đầu vào, để chấm riêng từng tầng:
     - `photos`: toàn bộ hệ thống từ ảnh (DA3, đám mây điểm 1,5 cm, SAM2 + MaskClustering). Dùng để chấm Reconstruction, Perception đầu-cuối và cả hệ thống.
     - `gt-mesh`: dùng mesh, depth và pose thật của ScanNet++, rồi chạy Perception và Grounding. Dùng để chấm Perception theo đúng giao thức của Open3DIS.
     - `gt-instances`: dùng mesh và Instance thật, chỉ chạy Grounding. Dùng để chấm Grounding mà không bị lỗi phân đoạn kéo xuống.
     - `gt` (tuỳ chọn): đám mây điểm dựng từ depth và pose thật, rồi chạy Perception và Grounding. Dùng để đo Perception khi depth và pose hoàn hảo.
   - Các run chạy chung một process theo từng scene, nên model chỉ tải một lần và các run sau dùng lại kết quả parse của run đầu. Nếu muốn tiết kiệm thời gian, có thể chỉ để `["photos"]`.
   - Dòng `evaluating <bundle> into <results>` in ra đường dẫn bundle và kết quả đã chọn.

4. **Runtime → Run all**. Mỗi bước in một dòng `... ok`; mỗi scene in `<run>/<scene>: ok`, hoặc `failed, see error.txt` nếu lỗi. Trên RTX PRO 6000, một scene mất khoảng 4–5 phút cho pipeline cộng thời gian trả lời Query.

Mỗi scene trong `RESULTS/<run>/<scene>/` gồm:

| File | Nội dung |
|---|---|
| `reconstruction/` | Reconstruction và Instance của SceneTIQ |
| `cameras.npz` | Pose camera ước lượng, dùng để căn với ground truth |
| `views.npz` | Depth và camera của từng View (đầu ra của Reconstruction), dùng để chấm depth |
| `masks.npz` | Mask SAM2 đã ghi (không có ở `gt-instances`), dùng cho `resegment.py` |
| `answers.json` | Câu trả lời của mọi Query, có parser và không parser |
| `replay.json`, `replay_embeddings.npz` | Bản ghi parse, khớp nhãn và embedding, dùng cho replay |
| `query_embeddings.npz` | Embedding của nguyên câu Query |
| `timings.json` | Thời gian và bộ nhớ GPU từng Stage, thời gian từng Query |
| `error.txt` | Chỉ có khi scene lỗi |

## 3. Chấm điểm trên máy

Tải thư mục `scannetpp-results` từ Drive, đặt sao cho có `datasets/scannetpp/eval/results/<run>` cho mỗi run, rồi chạy:

```powershell
uv run --with sentence-transformers python scripts/scannetpp_eval/score.py --truth datasets/scannetpp/eval/truth --bundle datasets/scannetpp/eval/bundle --results photos=datasets/scannetpp/eval/results/photos gt-mesh=datasets/scannetpp/eval/results/gt-mesh gt-instances=datasets/scannetpp/eval/results/gt-instances --out datasets/scannetpp/eval/report
```

Bỏ những run chưa chạy. Muốn chấm riêng một tầng thì dùng `eval_reconstruction.py`, `eval_perception.py` hoặc `eval_grounding.py` với cùng tham số. Kết quả:

- `report/report.md` có một phần cho mỗi tầng:
  - **Reconstruction:** ATE, AbsRel và δ<1.25 của depth, Chamfer, F@5cm.
  - **Perception:** AP class-agnostic so với ISBNet, tỉ lệ vật tìm được ở IoU 0.25 và 0.5.
  - **Grounding:** bảng nhóm A–D, từng kind, từng họ Relation, vật vắng mặt, ablation không parser, và AP gọi tên tự do theo giao thức OE-3DIS (thêm `--no-open-ended` để bỏ qua bảng này).
  - Cuối báo cáo là thời gian chạy.
- `report/reconstruction.csv`, `perception.csv`, `grounding.csv`: số liệu theo scene và theo từng Query.

## 4. Chỉnh hằng số không cần GPU

Sau khi sửa phần xếp hạng Query (gate nhãn, công thức điểm, các tỉ lệ cắt), trả lời lại các Query đã ghi trên CPU rồi chấm bản sao:

```powershell
uv run python scripts/scannetpp_eval/replay.py --results datasets/scannetpp/eval/results/gt-instances --out datasets/scannetpp/eval/replayed/gt-instances
uv run python scripts/scannetpp_eval/eval_grounding.py --truth datasets/scannetpp/eval/truth --results gt-instances=datasets/scannetpp/eval/replayed/gt-instances --out datasets/scannetpp/eval/report-replayed
```

Phải chạy lại trên Colab khi:

- đổi prompt parser, bộ khớp nhãn hoặc encoder (replay dùng parse đã ghi);
- `replay_misses.json` của một scene có mục nào (code mới hỏi một chuỗi chưa được ghi);
- đổi DA3, hoặc đổi Masking của Perception. Đổi kích thước voxel hay tham số MaskClustering thì dùng `resegment.py` trên `masks.npz` đã ghi, không cần GPU.

## ScanRefer và Nr3D

Đánh giá Grounding Layer trên hai benchmark chuẩn, dùng lại đúng `run_gpu.py` và notebook ở trên. ScanRefer và Nr3D là hai bộ câu hỏi trên cùng các scene ScanNet v2, nên chúng nằm chung **một bundle ScanNet** (5 scene dùng chung). Tổng cộng chỉ có hai bundle: `bundle.zip` (ScanNet++) và `bundle-scannet.zip` (ScanRefer + Nr3D).

### Dữ liệu nằm ở đâu

| Dữ liệu | Vị trí | Upload? |
|---|---|---|
| ScanNet v2 gốc (`scans/<scene>/`, `scannetv2-labels.combined.tsv`) | trên máy, ví dụ `D:\repos\dataset3d\scannet-dataset\data` | không |
| `ScanRefer_filtered_val.json`, `nr3d.csv`, `scannetv2_val.txt` | trên máy, cùng thư mục trên | không |
| Bundle ScanNet (ảnh, depth, pose, mesh, Query) | `datasets/scannet/eval/bundle` | có, dạng zip |
| Ground truth để chấm | `datasets/scannet/eval/truth` | không, ở lại trên máy |
| Kết quả chạy GPU | Drive: `MyDrive/scenetiq/scannet-results` | notebook tự ghi |

Mỗi scene cần trong `scans/<scene>/`: `<scene>.sens`, `<scene>_vh_clean_2.ply`, `<scene>.aggregation.json`, `<scene>_vh_clean_2.0.010000.segs.json`, `<scene>.txt`. Nếu đã có frame giải nén ở `extracted/<scene>/{color,depth,pose,intrinsic}` thì `.sens` không cần. 5 scene dùng chung nằm trong `datasets/scannet/scenes.txt`: các scene val `_00` có ít nhất 50 mô tả ScanRefer và 50 câu Nr3D, chọn rải đều; chỉ tải ScanNet cho 5 scene đó. ScanRefer và Nr3D chỉ dùng bản quét `_00`, và đánh giá trên tập val nên scene train (ví dụ `scene0000_00`) không dùng được.

### 1. Tạo bundle trên máy

```powershell
$SCANNET = "D:\repos\dataset3d\scannet-dataset\data"
uv run python scripts/scannetpp_eval/prepare_referit.py --scannet $SCANNET --scanrefer D:\repos\dataset3d\scanrefer\ScanRefer_filtered_val.json --nr3d D:\repos\dataset3d\nr3d\nr3d.csv --val-list $SCANNET\scannetv2_val.txt --scenes (Get-Content datasets/scannet/scenes.txt) --max-per-scene 50 --out datasets/scannet/eval
Compress-Archive -Path datasets/scannet/eval/bundle -DestinationPath datasets/scannet/eval/bundle-scannet.zip
```

`--max-per-scene 50` lấy 50 câu ScanRefer và 50 câu Nr3D mỗi scene (250 câu mỗi benchmark, bằng số mẫu VLM-Grounder dùng).

### 2. Upload và chạy

1. Upload `bundle-scannet.zip` lên Drive, ví dụ `MyDrive/scenetiq/`.
2. Khi Drive có cả hai bundle, notebook dừng với lỗi `several bundles` thay vì tự đoán, nên đặt trong cell tham số `BUNDLE = "/content/drive/MyDrive/scenetiq/bundle-scannet.zip"` (bundle ScanNet++: `.../bundle.zip`), giữ `RUNS = ["photos", "gt-mesh", "gt-instances"]`.
3. **Runtime → Run all.** Kết quả vào `MyDrive/scenetiq/scannet-results/<run>/<scene>/`, tách khỏi `scannetpp-results`. Câu Nr3D chỉ được trả lời ở run `gt-instances`, vì Nr3D cho sẵn vật thể thật và chỉ chấm ở run đó.

### 3. Chấm điểm trên máy

Tải `scannet-results` từ Drive về `datasets/scannet/eval/results`, rồi:

```powershell
uv run python scripts/scannetpp_eval/score.py --truth datasets/scannet/eval/truth --bundle datasets/scannet/eval/bundle --results photos=datasets/scannet/eval/results/photos gt-mesh=datasets/scannet/eval/results/gt-mesh gt-instances=datasets/scannet/eval/results/gt-instances --out datasets/scannet/eval/report
```

`report/report.md` có mục "Grounding benchmarks (ScanRefer, Nr3D)": số của SceneTIQ cạnh các số zero-shot đã công bố. ScanRefer: `photos` so với các phương pháp chỉ dùng ảnh, `gt-mesh` với các phương pháp có proposal dự đoán, `gt-instances` với proposal GT. Nr3D: `gt-instances`.

Thời gian GPU ước tính (số đo cũ: 3–4,5 phút xử lý mỗi scene, khoảng 1,5 giây mỗi Query): khoảng 25–30 phút cho mỗi run (`gt-instances` có cả ScanRefer lẫn Nr3D). Chạy `gt-instances` trước, vì đó là kết quả chính của Grounding Layer; ba run có thể chạy cùng lúc trên ba runtime riêng, mỗi runtime một `RUNS`.

## Cập nhật code trên runtime đang kết nối

Chạy lại mọi cell: cell khởi động reset bản clone về `origin/main` rồi chạy `runtime.py` mới, bước cài đặt bỏ qua khi `uv.lock` và `pyproject.toml` không đổi. Không cần ngắt runtime, cũng không cần mở lại notebook, vì mọi logic nằm trong `runtime.py`. Chỉ khi notebook có thêm tham số mới thì mới phải mở lại từ GitHub; khi đó notebook báo rõ là thiếu tham số nào.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `no prepared bundle ...` | Chưa upload `bundle.zip`, hoặc nó nằm sâu hơn 3 cấp thư mục; đặt `BUNDLE` là đường dẫn tới file zip hoặc thư mục bundle |
| `SceneTIQ needs Python 3.13` | Đổi runtime sang bản có Python 3.13 |
| `no NVIDIA GPU is visible` | Chọn runtime có GPU |
| CUDA out of memory | Dùng GPU lớn hơn (A100) |
| `<scene>: failed` | Xem `error.txt` của scene đó |
| `prepare.py` báo `drops unkept targets` | Đáp án không đủ điểm nhìn thấy; tăng `--views` |
