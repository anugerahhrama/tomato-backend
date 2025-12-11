# **🍅 Tomato Maturity Classification API**

Backend REST API menggunakan **FastAPI (Python)** untuk mendeteksi tingkat kematangan tomat: **Ripe**, **Unripe**, dan **Half-Ripe** melalui *image processing* & *machine learning*.

---

## **📋 Fitur Utama**

* 🎨 **Feature Extraction (9 fitur citra):**

  * Mean R
  * Mean G
  * Mean B
  * Contrast
  * Dissimilarity
  * Homogeneity
  * Energy
  * Correlation
  * ASM
* 🤖 **Dua model klasifikasi:**

  * **SVM (Support Vector Machine)**
  * **KNN (K-Nearest Neighbors)**
* 🔧 **Preprocessing otomatis:** Resize gambar + StandardScaler
* 📘 **Swagger UI:** Testing langsung via browser

---

## **🛠️ Persiapan Sistem**

Pastikan sudah meng-install:

| **Kebutuhan** | **Minimal**             |
| ------------- | ----------------------- |
| Python        | 3.8+ (Disarankan 3.10+) |
| PIP           | Ya                      |
| Postman       | Opsional                |

---

## **🚀 Instalasi & Setup**

### **1. Buat Virtual Environment**

#### **macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

#### **Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

> Jika berhasil, akan muncul `(venv)` di awal baris terminal.

---

### **2. Install Dependencies**

```bash
pip install -r requirements.txt
```

---

### **3. Setup File Model (WAJIB)**

Buat folder:

```
ml_models/
```

Masukkan 3 file berikut hasil training:

* **scaler.pkl**
* **svm_model.pkl**
* **knn_model.pkl**

**Struktur akhir folder:**

```
tomato_backend/
├── main.py
├── requirements.txt
├── README.md
├── ml_models/
│   ├── scaler.pkl
│   ├── svm_model.pkl
│   └── knn_model.pkl
└── venv/
```

---

## **▶️ Menjalankan Server**

### **macOS / Linux**

```bash
python3 main.py
```

### **Windows**

```bash
python main.py
```

Jika berjalan, akan muncul:

```
INFO: Uvicorn running on http://0.0.0.0:8000
```

---

## **📡 Cara Menggunakan API**

### **Opsi 1 — Swagger UI (Browser)**

Buka:
👉 **[http://localhost:8000/docs](http://localhost:8000/docs)**

Gunakan tombol **Try it out** pada endpoint **/predict**.

---

### **Opsi 2 — Postman**

1. **Method:** POST
2. **URL:**

   ```
   http://localhost:8000/predict
   ```
3. **Query Params (opsional):**

   * `method = svm`
   * `method = knn`
4. **Body → form-data**
5. Field:

   * Key: **file**
   * Type: **File**
6. Upload gambar → **Send**

**Contoh Response:**

```json
{
  "filename": "tomat_sampel.jpg",
  "method_used": "SVM",
  "prediction": "ripe",
  "status": "success"
}
```

---

## **❓ Troubleshooting**

### **🔴 Error: `No such file or directory: 'ml_models/scaler.pkl'`**

Folder atau file model belum dibuat/ditambahkan.

---

### **🟡 Warning: `InconsistentVersionWarning`**

Aman diabaikan.
Hanya perbedaan versi Scikit-Learn.

---

### **🔴 Error: `ModuleNotFoundError`**

Virtual environment belum diaktifkan.

---

## **📘 Catatan**

Proyek ini dibuat untuk **Tugas Kelompok PBL – Deteksi Kematangan Tomat**.
