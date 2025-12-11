from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import pickle
import numpy as np
from PIL import Image
import io
import cv2
from skimage.feature import graycomatrix, graycoprops

# Inisialisasi Aplikasi
app = FastAPI(
    title="Tomato Maturity API",
    description="API Deteksi Kematangan Tomat (Fitur: RGB + GLCM)"
)

# --- 1. LOAD MODEL ---
models = {}

@app.on_event("startup")
def load_models_startup():
    try:
        # Load Scaler (Penting untuk normalisasi data)
        with open("ml_models/scaler.pkl", "rb") as f:
            models["scaler"] = pickle.load(f)
            
        # Load SVM
        with open("ml_models/svm_model.pkl", "rb") as f:
            models["svm"] = pickle.load(f)
            
        # Load KNN
        with open("ml_models/knn_model.pkl", "rb") as f:
            models["knn"] = pickle.load(f)
            
        print("✅ Semua model berhasil dimuat!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        print("Pastikan folder 'ml_models' berisi file .pkl yang benar")

# --- 2. FUNGSI EKSTRAKSI FITUR (Logika dari Notebook) ---
def extract_features_from_image(image_bytes):
    """
    Menerapkan logika ekstraksi fitur yang SAMA PERSIS dengan Google Colab.
    Urutan Fitur: [MeanR, MeanG, MeanB, Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM]
    """
    # A. Persiapan Gambar (Convert bytes ke format OpenCV)
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) # Membaca sebagai BGR (standar OpenCV)
    
    # Resize ke 224x224 (Sesuai notebook baris: img = cv2.resize(img, (224, 224)))
    img = cv2.resize(img, (224, 224))

    # B. Ekstraksi Fitur Warna (RGB)
    # OpenCV urutannya BGR. Di notebook Anda mengakses index untuk mendapatkan RGB.
    # mean_r = np.mean(img[:,:,2]) -> Channel Merah
    # mean_g = np.mean(img[:,:,1]) -> Channel Hijau
    # mean_b = np.mean(img[:,:,0]) -> Channel Biru
    mean_r = np.mean(img[:,:,2])
    mean_g = np.mean(img[:,:,1])
    mean_b = np.mean(img[:,:,0])

    # C. Ekstraksi Fitur Tekstur (GLCM)
    # Konversi ke Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Hitung GLCM (Gray Level Co-occurrence Matrix)
    # Parameter dari notebook: distances=[1], angles=[0], levels=256, symmetric=True, normed=True
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    
    # Hitung Properti GLCM
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    asm = graycoprops(glcm, 'ASM')[0, 0]

    # D. Gabungkan Semua Fitur (Total 9 Fitur)
    # Urutan kolom di notebook Anda:
    # ['MeanR', 'MeanG', 'MeanB', 'Contrast', 'Dissimilarity', 'Homogeneity', 'Energy', 'Correlation', 'ASM']
    feature_vector = [
        mean_r, mean_g, mean_b, 
        contrast, dissimilarity, homogeneity, energy, correlation, asm
    ]
    
    print(f"Extracted Features: {feature_vector}") # Untuk debug di terminal
    return np.array([feature_vector])

# --- 3. ENDPOINT API ---
@app.post("/predict")
async def predict_maturity(
    file: UploadFile = File(...), 
    method: str = "svm" # Default SVM
):
    if method not in ["svm", "knn"]:
        raise HTTPException(status_code=400, detail="Method harus 'svm' atau 'knn'")

    try:
        # 1. Baca file
        contents = await file.read()
        
        # 2. Ekstraksi Fitur (Menggunakan fungsi di atas)
        raw_features = extract_features_from_image(contents)
        
        # 3. Scaling (WAJIB: Agar angka sesuai rentang training)
        scaled_features = models["scaler"].transform(raw_features)
        
        # 4. Prediksi
        if method == "svm":
            prediction = models["svm"].predict(scaled_features)
        else:
            prediction = models["knn"].predict(scaled_features)
            
        return {
            "filename": file.filename,
            "method_used": method.upper(),
            "prediction": prediction[0], # 'ripe', 'unripe', atau 'half-ripe'
            "status": "success"
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)