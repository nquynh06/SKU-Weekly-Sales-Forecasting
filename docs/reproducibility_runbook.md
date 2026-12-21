# Quy trình tái lập kết quả pipeline

> Tài liệu này hướng dẫn tạo bằng chứng tái lập cho rubric của giảng viên. Kết quả của gói demo đóng băng là kết quả lịch sử để trình bày; nó không thay thế lần chạy đối chứng theo code hiện tại.

## Mục tiêu và cách kết luận

Tái lập trong đồ án nghĩa là một người khác có thể dùng cùng code, cấu hình, môi trường và snapshot raw để chạy lại quy trình; các khóa dữ liệu/chia tập/kết luận chọn model phải nhất quán, metric và dự báo phải bằng nhau hoặc nằm trong sai khác số nhỏ đã định trước.

Đợt kiểm tra gồm hai full run liên tiếp, ký hiệu **A** và **B**, trên cùng máy/môi trường. Run A của code đã chốt là mốc chuẩn mới; run B là lượt tái lập. Không dùng run `20261214T193839853759Z` làm mốc để kết luận code hiện tại tái lập lịch sử, vì hash các module pipeline cốt lõi của run đó khác code hiện tại.

## Chạy tự động toàn bộ audit

Mở PowerShell tại repo root. Nếu chưa có virtual environment, tạo và cài dependency đã khóa:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-workflow.lock.txt
```

Sau đó chạy:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\run_reproducibility_audit.ps1
```

Script ưu tiên `.venv\Scripts\python.exe`, kiểm tra đủ 27 CSV, lưu hash raw và thông tin môi trường, chạy full workflow hai lượt A/B (không dùng `--quick`), ghi lineage stage, xác minh riêng stability/refit, rồi chạy bộ so sánh. Kết quả đưa vào `artifacts/reproducibility/reports/`; log pipeline và lineage chi tiết nằm trong `artifacts/reproducibility/`. Mỗi lượt chạy full có thể mất nhiều thời gian vì gồm benchmark, stability selection và release.

Khi cần xác minh một lineage đã chạy riêng, chạy bước này trước khi bắt đầu lượt kế tiếp:

```powershell
.\.venv\Scripts\python.exe scripts/verify_stability_release.py `
  --stability-run <đường-dẫn-stability-run> `
  --champion-run <đường-dẫn-champion-refit-run> `
  --four-model-run <đường-dẫn-four-model-run>
```

Script kiểm tra manifest/hash cho 15 output stability, xác nhận sáu origin và không dùng Test để chọn; nạp lại stability model; kiểm tra hash `champion.joblib`, contract 190 đặc trưng và chạy smoke prediction 64 dòng sau khi nạp lại champion. Nó ghi `verification.json` vào hai run tương ứng. Các stage end-to-end/four-model/missing-weeks/completed-project có verification riêng do code tạo sẵn.

## 1. Chốt code, môi trường và raw

Thực hiện tại repo root bằng PowerShell. Tạo thư mục bằng chứng rồi ghi lại commit, working tree, Python và dependency thực tế:

```powershell
New-Item -ItemType Directory -Force artifacts/reproducibility | Out-Null
git rev-parse HEAD | Set-Content artifacts/reproducibility/commit.txt -Encoding ascii
git status --porcelain=v1 | Set-Content artifacts/reproducibility/git_status.txt -Encoding utf8
python --version | Set-Content artifacts/reproducibility/python_version.txt -Encoding utf8
python -m pip freeze | Set-Content artifacts/reproducibility/pip_freeze.txt -Encoding utf8
```

Run đã dùng để phát triển ghi Python `3.10.11`; cài dependency từ `requirements-workflow.lock.txt` và ghi phiên bản thực tế bằng lệnh trên. Hai lượt phải cùng commit, không có thay đổi chưa commit, cùng phiên bản Python/package và cùng thiết bị CPU. Nếu version khác, không gộp kết quả vào cùng một phép đối chiếu.

Kiểm tra có đúng 27 CSV và lưu SHA-256:

```powershell
$raw = Get-ChildItem data/raw -File -Filter '*.csv' | Sort-Object Name
if ($raw.Count -ne 27) { throw "Cần đúng 27 CSV; hiện có $($raw.Count)" }
$raw | Select-Object Name,Length,
  @{Name='SHA256';Expression={(Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLowerInvariant()}} |
  Export-Csv artifacts/reproducibility/raw_manifest.csv -NoTypeInformation -Encoding utf8
```

Giữ `raw_manifest.csv` cùng bằng chứng của cả A và B. Hai lần chạy phải dùng đúng các file có cùng tên, dung lượng và SHA-256. Khi dữ liệu được cấp qua Drive, người nhận tải ZIP/snapshot, giải nén vào `data/raw/`, rồi chạy kiểm tra 27 file và manifest trước khi chạy pipeline. Không sửa CSV giữa hai lượt.

## 2. Chạy full pipeline hai lần

Cài dependency nếu môi trường chưa cài:

```powershell
python -m pip install -r requirements-workflow.lock.txt
```

Chạy **A**:

```powershell
python -X utf8 -m src.workflow run
```

Đợi lệnh kết thúc thành công. Ghi lại các pointer hiện tại để gắn những giai đoạn của A với nhau:

```powershell
$a = [ordered]@{
  end_to_end = (Get-Content artifacts/end_to_end/latest.json -Raw | ConvertFrom-Json).run_dir
  four_models = (Get-Content artifacts/four_models/latest.json -Raw | ConvertFrom-Json).run_dir
  missing_weeks = (Get-Content artifacts/missing_weeks/latest.json -Raw | ConvertFrom-Json).run_dir
  stability = (Get-Content artifacts/model_stability_selection/latest.json -Raw | ConvertFrom-Json).run_dir
  champion_refit = (Get-Content artifacts/stability_champions/latest.json -Raw | ConvertFrom-Json).run_dir
  completed_project = (Get-Content artifacts/completed_project/latest.json -Raw | ConvertFrom-Json).run_dir
}
$a | ConvertTo-Json -Depth 5 | Set-Content artifacts/reproducibility/run_A.json -Encoding utf8
```

Chạy **B** trong cùng terminal/môi trường, không thay code/config/raw:

```powershell
python -X utf8 -m src.workflow run
```

Ghi các pointer của B ngay sau khi chạy xong:

```powershell
$b = [ordered]@{
  end_to_end = (Get-Content artifacts/end_to_end/latest.json -Raw | ConvertFrom-Json).run_dir
  four_models = (Get-Content artifacts/four_models/latest.json -Raw | ConvertFrom-Json).run_dir
  missing_weeks = (Get-Content artifacts/missing_weeks/latest.json -Raw | ConvertFrom-Json).run_dir
  stability = (Get-Content artifacts/model_stability_selection/latest.json -Raw | ConvertFrom-Json).run_dir
  champion_refit = (Get-Content artifacts/stability_champions/latest.json -Raw | ConvertFrom-Json).run_dir
  completed_project = (Get-Content artifacts/completed_project/latest.json -Raw | ConvertFrom-Json).run_dir
}
$b | ConvertTo-Json -Depth 5 | Set-Content artifacts/reproducibility/run_B.json -Encoding utf8
```

Hai JSON này là **lineage** của mỗi lượt: mỗi lượt có nhiều `run_id` vì ingest/baseline, benchmark bốn model, stability selection và release là các giai đoạn riêng. Khi báo cáo, gọi `completed_project` là release ID chính; liệt kê các ID còn lại là nguồn/cha của release đó. Không trình bày chúng như thể là cùng một ID.

## 3. Kiểm tra và đối chiếu A với B

Chạy bộ đối chiếu tự động sau khi đã ghi xong hai lineage JSON:

```powershell
python scripts/compare_reproducibility_runs.py `
  --reference artifacts/reproducibility/run_A.json `
  --repeat artifacts/reproducibility/run_B.json `
  --output-dir artifacts/reproducibility/reports
```

Lệnh trả mã thoát `0` khi tất cả kiểm tra đạt, `1` nếu có ít nhất một kiểm tra thất bại. Nó tạo `checks.csv`, `numeric_deltas.csv`, `summary.json` và `report.md`. Đưa bốn file này vào báo cáo/slide; giữ nguyên các run theo ID ở `artifacts/` để truy nguyên. Bộ so sánh kiểm tra:

| Kiểm tra | File A/B | Điều kiện đạt |
|---|---|---|
| Code, config, runtime | `end_to_end/manifest.json` | `code_hashes`, `config`, `python`, `sklearn`, `pandas`, `numpy` khớp. Cùng commit ghi trong thư mục reproducibility. |
| Mỗi stage đã tự xác minh | `verification.json` ở end-to-end, four-model, missing-weeks, stability và completed-project | Tất cả có `status: passed`. |
| Raw input | `end_to_end/reports/source_inventory.csv` | Tên bảng, SHA-256, số dòng, số cột và kích thước khớp. |
| Ground truth và chia tập | `end_to_end/splits/ground_truth.csv`, `train.csv`, `validation.csv`, `test.csv` | Khóa SKU–tuần, trạng thái nhãn, target và phân hoạch khớp chính xác. |
| Metric và dự báo baseline | `end_to_end/models/comparison.csv`, `predictions.csv` | Khóa và số đếm khớp chính xác; metric/dự báo lệch không quá `1e-6`. |
| Benchmark bốn mô hình | `four_models/comparison_all_cases.csv` | Case/model/split/cohort và số đếm khớp; metric lệch không quá `1e-6`. |
| Ổn định theo thời gian | `stability/family_stability_summary.csv`, `prequential_scores.csv` | Các origin và lựa chọn khớp; metric lệch không quá `1e-6`. |
| Release/BI | `completed_project/reports/model_selection.json`, `serve/next_week_forecast.csv` | Cùng họ champion; khóa forecast khớp; dự báo lệch không quá `1e-6`. |

Nếu cần đọc tay, các mục được kiểm tra là:

| Kiểm tra | File A/B | Điều kiện đạt |
|---|---|---|
| Code, config, runtime | `end_to_end/manifest.json` | `code_hashes`, `config`, `python`, `sklearn`, `pandas`, `numpy` khớp. Cùng commit ghi trong thư mục reproducibility. |
| Raw input | `end_to_end/reports/source_inventory.csv` và `raw_manifest.csv` | Tập tên bảng, SHA-256, số dòng và số cột khớp. |
| Ground truth và chia tập | `end_to_end/splits/ground_truth.csv`, `train.csv`, `validation.csv`, `test.csv` | Khóa SKU–tuần, trạng thái nhãn, target và phân hoạch khớp chính xác. Không được đổi cohort. |
| Kết quả các model baseline | `end_to_end/models/comparison.csv` | Khóa `model, split, cohort` và các số đếm khớp; MAE/RMSE/WAPE/bias/coverage so bằng sai số tuyệt đối không quá `1e-6`. |
| Dự báo baseline | `end_to_end/models/predictions.csv` | Khóa SKU–tuần, nhãn, split, eligibility và tên model khớp; prediction sai khác tuyệt đối không quá `1e-6`. |
| Benchmark chung | `four_models/comparison_all_cases.csv` | Case/model/split/cohort và số đếm khớp; metric sai khác tuyệt đối không quá `1e-6`. |
| Độ ổn định thời gian | `stability/family_stability_summary.csv`, `stability/prequential_scores.csv` | Origin/model/cohort khớp; metric sai khác tuyệt đối không quá `1e-6`; model được chọn vẫn là HGB. |
| Release/BI | `completed_project/reports/model_selection.json`, `completed_project/serve/next_week_forecast.csv` | `selected_family` khớp; khóa forecast khớp; forecast sai khác tuyệt đối không quá `1e-6`. |

Ngưỡng `1e-6` là tiêu chí kiểm tra nhất quán số cho hai lượt trên cùng môi trường CPU đã khóa, thấp hơn độ chính xác hiển thị của metric trong báo cáo. Đây không phải sai số nghiệp vụ được phép. Không tăng ngưỡng sau khi thấy kết quả; nếu không đạt, ghi nhận FAIL, tìm nguyên nhân (môi trường, seed, raw, code, thứ tự xử lý hoặc backend) rồi chạy lại sau khi sửa và chốt lại protocol.

Mặc định tolerance là `atol=1e-6`, `rtol=0`; có thể truyền ngưỡng khác vào lệnh nhưng phải chốt trước khi nhìn kết quả và giải thích trong báo cáo. Đây là tiêu chí tái lập số học trên cùng máy/môi trường, không phải sai số nghiệp vụ. Không tăng ngưỡng sau khi thấy kết quả. Nếu FAIL, ghi nguyên nhân và không tuyên bố tái lập thành công.

**Điều kiện kết luận đạt:** mọi kiểm tra code/config/runtime/raw/split/row-count/selected-family khớp chính xác; metric và dự báo nằm trong tolerance; cả hai run verification đều passed. Nếu bất cứ điều kiện nào không đạt, không ghi “kết quả chạy lại giống nhau”. Nêu phần sai khác và trạng thái chưa đạt.

## 4. File đầu ra cần giữ và trích cho báo cáo/slide

Giữ nguyên hai thư mục đầy đủ theo run ID dưới `artifacts/`; không ghi đè hoặc chỉ giữ pointer `latest.json`. Lưu thêm các file dưới `artifacts/reproducibility/`:

- `commit.txt`, `git_status.txt`, `python_version.txt`, `pip_freeze.txt`, `raw_manifest.csv`.
- `run_A.json`, `run_B.json` để chỉ rõ lineage từng lượt.
- `reports/checks.csv`, `reports/numeric_deltas.csv`, `reports/summary.json`, `reports/report.md` là bộ bằng chứng tóm tắt có thể đưa vào Git và trích cho slide.
- `artifacts/end_to_end/<run_id>/manifest.json`, `verification.json`, `reports/source_inventory.csv`, `reports/split_summary.csv`, `models/comparison.csv`, `models/predictions.csv`.
- `artifacts/four_models/<run_id>/comparison_all_cases.csv`.
- `artifacts/model_stability_selection/<run_id>/family_stability_summary.csv`, `prequential_scores.csv`, `REPORT.md`.
- `artifacts/completed_project/<run_id>/reports/model_selection.json`, `verification.json`, `serve/next_week_forecast.csv`.

Trong slide tái lập, ghi: release ID chính; A/B run IDs; commit; Python và phiên bản package khóa; seed 317; 27 file raw và xác nhận hash khớp; cách chia thời gian từ `configs/end_to_end.json`; trạng thái verification; bảng metric A/B và max delta; kết luận PASS/FAIL. Metric Test đã được xem trong phân tích trước, vì vậy dùng Test ở đây chỉ để kiểm tra tính nhất quán, không gọi đây là đánh giá holdout mù hay căn cứ chọn champion.

## 5. Phân biệt với demo đóng băng

`demo/results/flow2/` phục vụ demo không train lại và có hash để bảo toàn gói. Gói hiện hành được tạo từ các run lịch sử, trong đó code hash khác một số module hiện tại. Do đó, trước khi hoàn tất phép tái lập, slide cần ghi rõ đây là **demo kết quả lịch sử đóng băng**. Sau khi A/B đạt, cập nhật gói demo và slide theo release chuẩn mới nếu số liệu hoặc lineage thay đổi.
