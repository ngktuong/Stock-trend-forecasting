# Dự đoán xu hướng tăng giảm cổ phiếu trên bộ dữ liệu từ năm 2015 đến đầu năm 2025 của Mercedes-Benz Group AG
So sánh mô hình phân loại: Logistic Regression (L1/L2) vs XGBoost trong dự đoán xu hướng giá cổ phiếu
Dự án học máy ứng dụng vào tài chính (fintech): xây dựng và so sánh các mô hình phân loại nhị phân để dự đoán **xu hướng tăng/giảm của giá đóng cửa cổ phiếu vào ngày giao dịch tiếp theo**, dựa trên các chỉ báo kỹ thuật (technical indicators) phổ biến trong phân tích tài chính.


## 1.Bài toán

Dự đoán biến `target` (nhị phân):
- `1` nếu log-return ngày tiếp theo > 0 (giá tăng)
- `0` nếu ngược lại (giá giảm)

Đây là bài toán phân loại nhị phân trên dữ liệu chuỗi thời gian tài chính — một bài toán khó vì tín hiệu (signal) thường yếu và nhiễu (noise) cao, đòi hỏi phải cẩn thận với các lỗi phổ biến như **rò rỉ dữ liệu (data leakage)** và **đánh giá sai bằng accuracy đơn thuần**.

## 2.Dữ liệu

- Nguồn: [`yfinance`](https://pypi.org/project/yfinance/) — dữ liệu giá lịch sử OHLCV.
- Mã cổ phiếu: `MBGAF`
- Khoảng thời gian: 2015-01-01 → 2025-01-01

## 3.Đặc trưng (Features)

- **Log-return** và các đặc trưng trễ (lag 1–5 ngày)
- **Trung bình động**: SMA (5/10/20), EMA (10)
- **Chỉ báo kỹ thuật**: RSI (14), MACD histogram, độ rộng dải Bollinger, ATR (14)
- **Độ biến động**: rolling std của log-return (5/20 ngày)
- **Khối lượng giao dịch**: % thay đổi volume
- **Đặc trưng lịch**: thứ trong tuần (`dow`)

## 4.Phương pháp

1. **EDA sơ bộ**: kiểm tra shape, missing values, trực quan hóa giá đóng cửa.
2. **Feature engineering** như trên, loại bỏ các dòng NaN phát sinh từ rolling window.
3. **Chia train/test theo thời gian** (mốc cố định `2023-07-01`) — **không** chia ngẫu nhiên, để tránh rò rỉ thông tin tương lai.
4. **Chuẩn hóa** bằng `StandardScaler`, fit trên train, transform trên test.
5. **Tinh chỉnh siêu tham số** bằng `GridSearchCV` (Logistic L1/L2) và `RandomizedSearchCV` (XGBoost), kết hợp `TimeSeriesSplit` thay vì k-fold thông thường để tôn trọng trật tự thời gian.
6. **Walk-forward validation**: mô hình được huấn luyện lại định kỳ khi có thêm dữ liệu mới, mô phỏng sát với cách mô hình được dùng trong thực tế giao dịch.
7. **Baseline naive**: luôn dự đoán "tăng" — dùng làm mốc so sánh.
8. **Đánh giá đa chỉ số**: Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, ROC Curve.
9. **Phân tích mô hình**: hệ số hồi quy (L1 vs L2, thể hiện hiệu ứng chọn lọc đặc trưng của L1) và feature importance của XGBoost.
10. **Backtest** chiến lược giao dịch đơn giản (chỉ giữ vị thế khi mô hình dự đoán tăng), so sánh lợi nhuận tích lũy với Buy & Hold.

## 5.Kết quả


| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|:------|---------:|----------:|-------:|---:|--------:|
| Naive (luôn dự đoán Tăng) | 0.4762 | 0.4762 | 1.0000 | 0.6452 | 0.5000 |
| Logistic Regression (L1) | 0.4788 | 0.4597 | 0.5389 | 0.4962 | 0.4619 |
| Logistic Regression (L2) | 0.4603 | 0.4434 | 0.5222 | 0.4796 | 0.4605 |
| XGBoost | 0.5106 | 0.4855 | 0.4667 | 0.4759 | 0.5218 |


## 6.Hạn chế

- Backtest chưa tính chi phí giao dịch, trượt giá (slippage) và thuế, nên lợi nhuận thực tế khi áp dụng sẽ thấp hơn.
- Chỉ thử nghiệm trên một mã cổ phiếu và một giai đoạn thời gian nhất định, chưa kiểm chứng khả năng tổng quát hóa trên nhiều mã/thị trường.
- Dự đoán xu hướng giá tài chính vốn có tỷ lệ nhiễu cao, nên hiệu suất mô hình cần được đánh giá thận trọng, tránh overfitting vào giai đoạn test cụ thể.



## 7.Công cụ sử dụng

`Python` · `pandas` · `numpy` · `yfinance` · `scikit-learn` · `XGBoost` · `matplotlib`
