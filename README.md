# Dự đoán điểm cuối kỳ từ điểm giữa kỳ

Web demo Streamlit cho bài toán dự đoán điểm cuối kỳ dựa trên dataset `TRAIN2.xlsx`. Mô hình được xây dựng theo đúng tinh thần Computational Graph: forward pass, loss, backward pass và cập nhật tham số bằng Gradient Descent.

## 1. Cấu trúc thư mục

```text
final_score_streamlit/
├── app.py
├── requirements.txt
├── README.md
├── REPORT.md
├── data/
│   └── TRAIN2.xlsx
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── model.py
│   ├── metrics.py
│   ├── train.py
│   └── computational_graph.py
└── .streamlit/
    └── config.toml
```

## 2. Cài đặt và chạy

```bash
cd final_score_streamlit
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
streamlit run app.py
```

## 3. Dataset

File mặc định: `data/TRAIN2.xlsx`.

Dataset cần có 2 cột:

| Cột | Ý nghĩa |
|---|---|
| `midterm` | Điểm giữa kỳ |
| `final` | Điểm cuối kỳ thực tế |

Trong file gốc, dữ liệu có 515 mẫu hợp lệ, gồm 2 cột `final` và `midterm`.

## 4. Mô hình

Mô hình hồi quy tuyến tính một biến:

```text
ŷ = w*x + b
```

Trong đó:

- `x`: điểm giữa kỳ.
- `ŷ`: điểm cuối kỳ dự đoán.
- `w`: hệ số góc/weight.
- `b`: bias/intercept.

Hàm mất mát:

```text
L = 1/(2N) * Σ(ŷ_i - y_i)^2
```

Gradient:

```text
∂L/∂w = 1/N * Σ(ŷ_i - y_i)x_i
∂L/∂b = 1/N * Σ(ŷ_i - y_i)
```

Cập nhật tham số:

```text
w := w - α * ∂L/∂w
b := b - α * ∂L/∂b
```

Với learning rate theo đề bài:

```text
α = 0.01
```

## 5. Kết quả tham khảo trên TRAIN2.xlsx

Với `epochs = 5000`, `learning_rate = 0.01`, khởi tạo `w = 0`, `b = 0`, mô hình hội tụ gần:

```text
ŷ = 0.800040 × midterm + 2.001831
```

Metric tham khảo trên toàn bộ dataset:

```text
MSE  ≈ 0.000008
RMSE ≈ 0.002846
MAE  ≈ 0.002444
R²   ≈ 0.999999
```

## 6. Điểm đáng chú ý khi báo cáo

- Đây là bài toán hồi quy tuyến tính một biến, không phải phân loại.
- `midterm` là feature, `final` là label.
- Computational Graph giúp biểu diễn rõ quá trình tính toán từ input đến output, sau đó lan truyền ngược gradient để cập nhật `w`, `b`.
- Learning rate `0.01` quyết định kích thước bước cập nhật mỗi epoch.
- Loss giảm dần chứng minh quá trình tối ưu đang đi đúng hướng.
