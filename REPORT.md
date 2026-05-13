# THUYẾT MINH PHƯƠNG PHÁP DỰ BÁO ĐIỂM CUỐI KỲ

## 1. Xác định nhiệm vụ

Bài toán yêu cầu xây dựng chương trình dự đoán điểm cuối kỳ của sinh viên/học sinh dựa trên điểm giữa kỳ của cùng một môn học.

Dataset sử dụng là file `TRAIN2.xlsx`, gồm 2 cột chính:

| Cột | Vai trò | Ý nghĩa |
|---|---|---|
| `midterm` | Feature/Input | Điểm giữa kỳ |
| `final` | Label/Output thực tế | Điểm cuối kỳ |

Vì đầu vào chỉ có một biến số là điểm giữa kỳ và đầu ra là một giá trị liên tục là điểm cuối kỳ, mô hình phù hợp là hồi quy tuyến tính một biến.

---

## 2. Mô hình dự báo

Ta ký hiệu:

- $x_i$: điểm giữa kỳ của mẫu thứ $i$.
- $y_i$: điểm cuối kỳ thực tế của mẫu thứ $i$.
- $\hat{y}_i$: điểm cuối kỳ dự đoán.
- $w$: hệ số trọng số/weight.
- $b$: hệ số chệch/bias.
- $N$: số lượng mẫu dữ liệu.

Mô hình dự báo có dạng:

$$
\hat{y}_i = w x_i + b
$$

Sau khi huấn luyện trên `TRAIN2.xlsx` với learning rate $\alpha = 0{,}01$, khởi tạo $w=0$, $b=0$, số epoch mặc định 5000, mô hình hội tụ gần công thức:

$$
\hat{y} \approx 0{,}800040 \times \text{midterm} + 2{,}001831
$$

Ví dụ: nếu điểm giữa kỳ là 7,0 thì:

$$
\hat{y} \approx 0{,}800040 \times 7 + 2{,}001831 \approx 7{,}602
$$

---

## 3. Hàm mất mát

Để mô hình dự đoán gần với điểm cuối kỳ thực tế, ta cần tìm $w$ và $b$ sao cho sai số nhỏ nhất. Hàm mất mát được chọn là Mean Squared Error có hệ số $\frac{1}{2}$ để đạo hàm gọn hơn:

$$
L = \frac{1}{2N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

Trong đó:

- Nếu $L$ lớn, mô hình dự đoán lệch nhiều so với thực tế.
- Nếu $L$ nhỏ, giá trị dự đoán gần với giá trị thực tế.

---

## 4. Computational Graph của mô hình

Quá trình tính toán cho một mẫu dữ liệu có thể biểu diễn như sau:

```mermaid
flowchart LR
    X[x_i: điểm giữa kỳ] --> MUL[z_i = w*x_i]
    W[w: weight] --> MUL
    MUL --> ADD[ŷ_i = z_i + b]
    B[b: bias] --> ADD
    ADD --> ERR[e_i = ŷ_i - y_i]
    Y[y_i: điểm cuối kỳ thật] --> ERR
    ERR --> LOSS_SAMPLE[ℓ_i = 1/2*e_i^2]
    LOSS_SAMPLE --> LOSS[L = mean(ℓ_i)]
    LOSS --> GRAD[Backward pass: ∂L/∂w, ∂L/∂b]
    GRAD --> UPDATE[w,b := w,b - α*gradient]
    UPDATE -. epoch tiếp theo .-> W
    UPDATE -. epoch tiếp theo .-> B
```

Ý nghĩa các node:

| Node | Công thức | Vai trò |
|---|---|---|
| Input | $x_i$ | Điểm giữa kỳ |
| Weight | $w$ | Hệ số cần học |
| Bias | $b$ | Hệ số chệch cần học |
| Multiply | $z_i = wx_i$ | Nhân input với weight |
| Add | $\hat{y}_i = z_i + b$ | Tạo điểm dự đoán |
| Error | $e_i = \hat{y}_i-y_i$ | Tính sai số |
| Loss sample | $\ell_i=\frac{1}{2}e_i^2$ | Sai số bình phương của một mẫu |
| Mean loss | $L=mean(\ell_i)$ | Loss trung bình toàn dataset |
| Backward | $\frac{\partial L}{\partial w}, \frac{\partial L}{\partial b}$ | Tính gradient |
| Update | $w,b := w,b - \alpha gradient$ | Cập nhật tham số |

---

## 5. Forward Pass

Forward pass là quá trình tính toán từ input đến output dự đoán và loss.

Với mỗi mẫu dữ liệu:

$$
z_i = w x_i
$$

$$
\hat{y}_i = z_i + b = w x_i + b
$$

$$
e_i = \hat{y}_i-y_i
$$

$$
\ell_i = \frac{1}{2}e_i^2
$$

Với toàn bộ dataset:

$$
L = \frac{1}{N}\sum_{i=1}^{N}\ell_i
= \frac{1}{2N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

---

## 6. Backward Pass và Gradient Descent

Backward pass dùng đạo hàm để xác định cần thay đổi $w$ và $b$ theo hướng nào để loss giảm.

Từ:

$$
\hat{y}_i = w x_i + b
$$

$$
L = \frac{1}{2N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

Ta có:

$$
\frac{\partial L}{\partial w}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)x_i
$$

$$
\frac{\partial L}{\partial b}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)
$$

Sau đó cập nhật tham số:

$$
w := w - \alpha \frac{\partial L}{\partial w}
$$

$$
b := b - \alpha \frac{\partial L}{\partial b}
$$

Với:

$$
\alpha = 0{,}01
$$

---

## 7. Thuật toán tổng quát

1. Đọc dataset `TRAIN2.xlsx`.
2. Lấy cột `midterm` làm input $x$.
3. Lấy cột `final` làm label $y$.
4. Khởi tạo $w=0$, $b=0$.
5. Lặp qua nhiều epoch:
   - Tính $\hat{y}=wx+b$.
   - Tính sai số $e=\hat{y}-y$.
   - Tính loss $L$.
   - Tính gradient $\frac{\partial L}{\partial w}$ và $\frac{\partial L}{\partial b}$.
   - Cập nhật $w$ và $b$ bằng learning rate $0{,}01$.
6. Sau khi loss hội tụ, dùng công thức cuối cùng để dự đoán điểm cuối kỳ.

---

## 8. Kết quả mô hình tham khảo

Với cấu hình mặc định:

```text
learning_rate = 0.01
num_epochs = 5000
w_init = 0
b_init = 0
```

Kết quả gần đúng:

```text
w ≈ 0.800040
b ≈ 2.001831
```

Công thức dự đoán:

```text
final_predicted = 0.800040 * midterm + 2.001831
```

Metric trên toàn bộ dataset:

```text
MSE  ≈ 0.000008
RMSE ≈ 0.002846
MAE  ≈ 0.002444
R²   ≈ 0.999999
```

Kết quả này cho thấy dữ liệu có quan hệ tuyến tính rất mạnh giữa điểm giữa kỳ và điểm cuối kỳ.

---

## 9. Kết luận báo cáo

Bài toán dự đoán điểm cuối kỳ từ điểm giữa kỳ có thể được giải bằng hồi quy tuyến tính một biến. Computational Graph giúp biểu diễn rõ từng bước tính toán: từ input, weight, bias đến predicted value, error, loss và gradient. Việc tối ưu bằng Gradient Descent với learning rate 0,01 cho phép cập nhật dần các tham số $w$ và $b$ để giảm loss. Sau huấn luyện, mô hình thu được một công thức dự báo đơn giản, dễ giải thích và phù hợp để trình bày trong báo cáo.
