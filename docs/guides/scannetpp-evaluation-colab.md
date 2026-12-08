# Chạy evaluation ScanNet++ trên Colab

Quy trình gồm ba phần: tạo bundle trên máy, chạy `notebooks/scannetpp_eval.ipynb` trên Colab, rồi chấm điểm trên máy. Chi tiết kỹ thuật của bộ đánh giá nằm ở [docs/agents/evaluation.md](../agents/evaluation.md).

## Cần có

- Dữ liệu ScanNet++ val theo bố cục Open3DIS (`Scannetpp_2D_5interval`, `Scannetpp_3D`), ví dụ ở `D:\repos\dataset3d\Scannetpp`.
- `uv` trên máy; tài khoản Google Drive và Colab có GPU lớn (A100 hoặc L4). Qwen3-VL 8B, SigLIP2 và Qwen3-Embedding cùng nằm trên GPU, nên T4 nhiều khả năng không đủ bộ nhớ.

## 1. Tạo bundle trên máy

```powershell
cd D:\repos\scenetiq
uv run --with torch python scripts/scannetpp_eval/prepare.py --dataset D:\repos\dataset3d\Scannetpp --out datasets/scannetpp/eval --views 80 --manual datasets/scannetpp/manual_queries.0d2ee665be.json --scenes 0d2ee665be 25f3b7a318 3db0a1c8f3 5748ce6f01 6115eddb86 9071e139d9 acd95847c5 c4c04e6d6c e7af285f7d fb5a96b1a2
Compress-Archive -Path datasets/scannetpp/eval/bundle -DestinationPath datasets/scannetpp/eval/bundle.zip
```

- 10 scene cho 2073 Query. Scene `0d2ee665be` có 342 Query, gồm 100 Query viết tay (A 25, B 20, C 35, D 20); các scene còn lại chỉ có Query sinh tự động từ ground truth.
- Depth trong bundle chỉ giữ các pixel khớp mesh ground truth (sai lệch ≤ 5%), để chế độ `gt` không fuse vùng nhìn xuyên qua cửa ra ngoài phòng.
- `--views 80` là mức tối thiểu để mọi đáp án của 100 Query viết tay được giữ lại.
- Chỉ chạy thử một scene: `--scenes 0d2ee665be`. File `--manual` chỉ áp dụng cho scene `0d2ee665be`.
- `datasets/scannetpp/eval/truth` ở lại trên máy để chấm điểm; chỉ `bundle.zip` được upload.

Upload `datasets/scannetpp/eval/bundle.zip` lên Google Drive, ví dụ `MyDrive/scenetiq/bundle.zip`. Notebook tự tìm file `bundle*.zip` (hoặc thư mục có `manifest.json`) trong Drive, `/content` và `/kaggle/input`, sâu tối đa 3 cấp thư mục, rồi tự giải nén.

## 2. Chạy notebook trên Colab

1. Colab: **File → Open notebook → GitHub**, nhập `luatducvo/scenetiq`, chọn `notebooks/scannetpp_eval.ipynb`.
2. **Runtime → Change runtime type**: chọn GPU A100 hoặc L4. Notebook cần Python 3.13, giống `notebooks/gpu_server.ipynb`.
3. Cell tham số (cell code đầu tiên) tự mount Google Drive trên Colab (Colab sẽ hỏi quyền truy cập) và mặc định không cần sửa gì:

   ```python
   BUNDLE = None
   RESULTS = None
   GEOMETRIES = ["da3", "gt"]
   ```

   - `BUNDLE = None` tự tìm bundle; đặt đường dẫn tới thư mục bundle hoặc file `.zip` nếu có nhiều bundle.
   - `RESULTS = None` ghi kết quả vào `MyDrive/scenetiq/scannetpp-results` khi có Drive (còn lại khi runtime bị ngắt; chạy lại sẽ bỏ qua scene đã xong, tức có `timings.json`), ngược lại vào thư mục làm việc.
   - `gt` chạy lại pipeline với depth và pose thật của ScanNet++, làm mốc cận trên. Hai geometry chạy chung một process theo từng scene, nên model chỉ tải một lần và `gt` dùng lại kết quả parse của `da3`. Chỉ để `["da3"]` nếu muốn tiết kiệm thời gian.
   - Dòng `parameters ok: ...` in ra đường dẫn bundle và kết quả đã chọn.

4. **Runtime → Run all**. Mỗi cell in một dòng `... ok`; mỗi scene in `<geometry>/<scene>: ok`, hoặc `failed, see error.txt` nếu lỗi. Trên RTX PRO 6000, một scene mất khoảng 4–5 phút cho pipeline cộng thời gian trả lời Query.

Mỗi scene trong `RESULTS/<da3|gt>/<scene>/` gồm:

| File | Nội dung |
|---|---|
| `reconstruction/` | Reconstruction và Instance của SceneTIQ |
| `cameras.npz` | Pose camera ước lượng, dùng để căn với ground truth |
| `answers.json` | Câu trả lời của mọi Query, có parser và không parser |
| `replay.json`, `replay_embeddings.npz` | Bản ghi parse, khớp nhãn và embedding, dùng cho replay |
| `query_embeddings.npz` | Embedding của nguyên câu Query |
| `timings.json` | Thời gian và bộ nhớ GPU từng Stage, thời gian từng Query |
| `error.txt` | Chỉ có khi scene lỗi |

## 3. Chấm điểm trên máy

Tải thư mục `scannetpp-results` từ Drive, đặt sao cho có `datasets/scannetpp/eval/results/da3` và `datasets/scannetpp/eval/results/gt`, rồi chạy:

```powershell
uv run python scripts/scannetpp_eval/score.py --truth datasets/scannetpp/eval/truth --results da3=datasets/scannetpp/eval/results/da3 gt=datasets/scannetpp/eval/results/gt --out datasets/scannetpp/eval/report
```

Bỏ `gt=...` nếu chỉ chạy `da3`. Kết quả:

- `report/report.md`: AP class-agnostic so với ISBNet, bảng nhóm A–D và từng kind, từng họ Relation, tỉ lệ trả rỗng đúng với vật vắng mặt, ablation không parser, chất lượng Reconstruction, thời gian chạy.
- `report/per_query.csv`: từng Query đúng hay sai, để tìm nguyên nhân.
- `report/per_scene.csv`: số liệu theo scene.

## 4. Chỉnh hằng số không cần GPU

Sau khi sửa phần xếp hạng Query (gate nhãn, công thức điểm, các tỉ lệ cắt), trả lời lại các Query đã ghi trên CPU rồi chấm bản sao:

```powershell
uv run python scripts/scannetpp_eval/replay.py --results datasets/scannetpp/eval/results/da3 --out datasets/scannetpp/eval/replayed/da3
uv run python scripts/scannetpp_eval/score.py --truth datasets/scannetpp/eval/truth --results da3=datasets/scannetpp/eval/replayed/da3 --out datasets/scannetpp/eval/report-replayed
```

Phải chạy lại trên Colab khi:

- đổi prompt parser, bộ khớp nhãn hoặc encoder (replay dùng parse đã ghi);
- `replay_misses.json` của một scene có mục nào (code mới hỏi một chuỗi chưa được ghi);
- đổi pipeline dựng Scene.

## Cập nhật code trên runtime đang kết nối

Chạy lại mọi cell: cell clone reset về `origin/main`, cell cài đặt bỏ qua khi `uv.lock` và `pyproject.toml` không đổi. Không cần ngắt runtime.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `no prepared bundle ...` | Chưa upload `bundle.zip`, hoặc nó nằm sâu hơn 3 cấp thư mục; đặt `BUNDLE` là đường dẫn tới file zip hoặc thư mục bundle |
| `SceneTIQ needs Python 3.13` | Đổi runtime sang bản có Python 3.13 |
| `no NVIDIA GPU is visible` | Chọn runtime có GPU |
| CUDA out of memory | Dùng GPU lớn hơn (A100) |
| `<scene>: failed` | Xem `error.txt` của scene đó |
| `prepare.py` báo `drops unkept targets` | Đáp án không đủ điểm nhìn thấy; tăng `--views` |
