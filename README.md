# Hệ thống Cảnh báo Sớm Sinh viên Bỏ học / Trượt môn (OULAD)

Dự án xây dựng pipeline khai phá dữ liệu và học máy nhằm dự đoán sớm sinh viên có nguy cơ **rớt môn / bỏ học (`at_risk`)** dựa trên bộ dữ liệu **Open University Learning Analytics Dataset (OULAD)** tại các mốc tuần **k = 2, 4, 6, 8, 10**, kèm giao diện minh họa tương tác bằng **Streamlit**.

---

## Tính năng chính

* **Tiền xử lý & trích xuất đặc trưng theo tuần:** Tổng hợp dữ liệu tương tác VLE (Virtual Learning Environment), bài kiểm tra và thông tin nhân khẩu học thành các bộ dữ liệu theo từng mốc tuần (`features_k2.parquet` → `features_k10.parquet`), đảm bảo không rò rỉ dữ liệu (tính ngưỡng chỉ trên tập train).
* **Khai phá hành vi học tập:**
  * **Phân cụm K-Means:** Xây dựng hồ sơ nhóm sinh viên theo mức độ tương tác (`cluster_profile.csv`).
  * **Khai phá chuỗi PrefixSpan:** Phát hiện các chuỗi hành vi cảnh báo sớm theo tuần dựa trên chỉ số *Lift* (`prefixspan_patterns.csv`).
* **Huấn luyện & đánh giá mô hình:**
  * So sánh các mô hình (Baseline, Random Forest, LightGBM) qua từng tuần và kiểm định Bootstrap (`lgbm_vs_rf_bootstrap.csv`).
  * Thử nghiệm loại bỏ đặc trưng (Ablation study A–E).
  * Đánh giá chi tiết theo từng môn học (`metrics_by_module_w6.csv`) và kiểm toán công bằng (`fairness_audit_w6.csv`).
* **Ứng dụng Demo Streamlit:** Giao diện trực quan gồm 4 tab giúp tra cứu sinh viên, theo dõi xác suất rủi ro theo tuần, xem báo cáo hiệu năng mô hình và kết quả khai phá hành vi.

---

## Cấu trúc thư mục

```text
OULAD-early-warning/
├── app/
│   ├── app.py                          # Giao diện Streamlit demo
│   ├── demo_config.json                # Cấu hình cho ứng dụng demo
│   ├── demo_metrics.csv                # Chỉ số mô hình hiển thị trên demo
│   └── demo_predictions.parquet        # Kết quả dự đoán mẫu cho demo
├── data/
│   ├── raw/                            # Dữ liệu thô OULAD (bị chặn bởi .gitignore, tự tải khi chạy)
│   └── processed/                      # Dữ liệu đặc trưng & bảng kết quả phân tích
│       ├── features_k2..k10.parquet
│       ├── results_baseline_A.csv
│       ├── results_by_week.csv
│       ├── ablation_ABCD.csv
│       ├── ablation_AE_bootstrap.csv
│       ├── lgbm_vs_rf_bootstrap.csv
│       ├── cluster_profile.csv
│       ├── prefixspan_patterns.csv
│       ├── metrics_by_module_w6.csv
│       └── fairness_audit_w6.csv
├── models/
│   └── early_warning_models.joblib     # Mô hình đã huấn luyện
├── notebooks/
│   └── OULAD_Early_Dropout_Prediction.ipynb
├── requirements.txt                    # Thư viện cơ bản & chạy giao diện
├── requirements-model.txt              # Thư viện huấn luyện mô hình
├── .gitignore
└── README.md