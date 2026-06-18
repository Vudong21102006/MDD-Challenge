#  MDD-Challenge-2026

Phát hiện và chẩn đoán lỗi phát âm tiếng Việt từ file `.wav` sử dụng mô hình Wav2Vec2 kết hợp Cross-Attention.

Đầu vào là file audio giọng nói (`*.wav`) và chuỗi phoneme IPA chuẩn (canonical). Đầu ra là chuỗi phoneme thực tế người dùng đã nói.

---

##  Cấu trúc thư mục

```text
MDD-Challenge-2026/
├── config.yaml                 # File cấu hình duy nhất
├── main.py                     # Huấn luyện model
├── inference_and_score.py      # Suy diễn trên tập public
├── inference_private.py        # Suy diễn trên tập private
│
├── scripts/
│   ├── preprocess.py           # Tiền xử lý dữ liệu
│   └── smoke_test.py           # Kiểm tra data pipeline
│
├── src/
│   ├── data/
│   │   ├── dataset.py          # Dataset + Tokenizer
│   │   └── collator.py         # Ghép batch
│   ├── models/
│   │   └── builder.py          # Định nghĩa model
│   ├── training/
│   │   └── train.py            # Vòng lặp huấn luyện
│   ├── inference/
│   │   └── predict.py          # Suy diễn
│   └── utils/
│       ├── audio_utils.py      # Xử lý âm thanh
│       ├── file_utils.py       # Đọc ghi file
│       └── evaluate.py         # Tính metric (F1, PER, DER)
│
├── data/                       # (git-ignored) Dữ liệu
├── experiments/                # (git-ignored) Lưu mô hình
└── requirements.txt
```

---

##  Huấn luyện

Chạy lần đầu:

```bash
# 1. Tiền xử lý dữ liệu
python scripts/preprocess.py

# 2. Kiểm tra data pipeline
python scripts/smoke_test.py

# 3. Huấn luyện
python main.py
```

Kết quả được lưu ở `experiments/checkpoints/best_model.pt`.

Các tham số huấn luyện (learning rate, batch size, số epoch,...) được cấu hình trong `config.yaml`.

---

##  Suy diễn (Inference)

### Public test — `inference_and_score.py`

Chạy inference trên **public test set** (có ground truth) và tự động tính điểm F1, PER, DER:

```bash
python inference_and_score.py
```

Sau khi chạy, script tự động:
- Sinh file `predictions.csv` (cột: `id, predict`)
- Sinh file `ground_truth.csv` (cột: `canonical, transcript`)
- Tính và in ra **F1**, **PER**, **DER**

### Private test — `inference_private.py`

Chạy inference trên **private test set** để tạo file submit:

```bash
python inference_private.py
```

Kết quả là file `results.csv` (cột: `id, path, predict`) 

> **Lưu ý:** Cả 2 script đều tự động tìm checkpoint ở `experiments/checkpoints/best_model.pt` hoặc `checkpoints/best_model.pt`. Nếu không có, script sẽ báo lỗi.

---

##  Model

Kiến trúc gồm: **Wav2Vec2** (trích xuất đặc trưng âm thanh) → **PhoneticEncoder** (CNN + BiLSTM) → **Cross-Attention** với **LinguisticEncoder** (nhánh xử lý phoneme chuẩn) → **CTC head** (giải mã phoneme).

---

##  Yêu cầu

- Python 3.10+
- PyTorch, Transformers, soundfile, pandas
- Cài đặt: `pip install -r requirements.txt`
