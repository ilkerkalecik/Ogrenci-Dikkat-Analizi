import io
import os
from typing import Dict, Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image


app = FastAPI(
    title="Student Attention Analysis API",
    description="DAiSEE tabanlı model ile öğrencinin dikkat, sıkılma, anlamama ve zorlanma durumunu analiz eder.",
    version="1.0.0"
)

MODEL_PATH = "models/model.onnx"

LABELS = ["boredom", "confusion", "engagement", "frustration"]

TR_LABELS = {
    "boredom": "Sıkılma",
    "confusion": "Anlamama / Kafa Karışıklığı",
    "engagement": "Dikkat / Katılım",
    "frustration": "Zorlanma / Hayal Kırıklığı"
}


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model bulunamadı: {MODEL_PATH}. "
            f"Hugging Face üzerinden model.onnx indirip models/ klasörüne koymalısın."
        )
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(MODEL_PATH, providers=providers)
    return session


session = load_model()


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image).astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = (img_array - mean) / std

    img_array = np.transpose(img_array, (2, 0, 1))
    img_array = np.expand_dims(img_array, axis=0).astype(np.float32)

    return img_array


def score_to_level(score: float) -> str:
    if score < 0.75:
        return "Çok düşük"
    elif score < 1.5:
        return "Düşük"
    elif score < 2.25:
        return "Orta"
    else:
        return "Yüksek"


def analyze_result(scores: Dict[str, float]) -> Dict[str, Any]:
    boredom = scores["boredom"]
    confusion = scores["confusion"]
    engagement = scores["engagement"]
    frustration = scores["frustration"]

    if engagement >= 2.25 and boredom < 1.5 and confusion < 1.5:
        general_status = "Öğrenci dikkatli ve dersi takip ediyor görünüyor."
    elif boredom >= 2.25 and engagement < 1.5:
        general_status = "Öğrenci sıkılmış ve dersten kopmuş olabilir."
    elif confusion >= 2.25:
        general_status = "Öğrenci konuyu anlamakta zorlanıyor olabilir."
    elif frustration >= 2.25:
        general_status = "Öğrenci öğrenme sürecinde zorlanmış veya bunalmış olabilir."
    elif engagement < 1.5:
        general_status = "Öğrencinin dikkat seviyesi düşük olabilir."
    else:
        general_status = "Öğrencinin durumu orta seviyede görünüyor."

    suggestions = []

    if engagement < 1.5:
        suggestions.append("Dikkati artırmak için kısa soru, örnek veya etkileşimli aktivite eklenebilir.")
    if boredom >= 1.5:
        suggestions.append("Sıkılma belirtisi olduğu için anlatım kısa parçalara bölünebilir.")
    if confusion >= 1.5:
        suggestions.append("Kafa karışıklığı görüldüğü için konu daha basit örneklerle tekrar anlatılabilir.")
    if frustration >= 1.5:
        suggestions.append("Zorlanma belirtisi olduğu için tempo yavaşlatılabilir veya kısa mola verilebilir.")

    if not suggestions:
        suggestions.append("Öğrenci derse genel olarak uyumlu görünüyor.")

    return {
        "general_status": general_status,
        "suggestions": suggestions
    }


@app.get("/")
def home():
    return {
        "message": "Student Attention Analysis API çalışıyor.",
        "endpoint": "/analyze",
        "model": "Terorra/wakee-reloaded"
    }


@app.post("/analyze")
async def analyze_student(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Lütfen bir görüntü dosyası yükleyin.")

    image_bytes = await file.read()

    try:
        input_tensor = preprocess_image(image_bytes)

        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        outputs = session.run([output_name], {input_name: input_tensor})
        raw_scores = outputs[0][0]

        scores = {}
        for label, value in zip(LABELS, raw_scores):
            value = float(value)
            value = max(0.0, min(3.0, value))
            scores[label] = round(value, 3)

        readable_scores = {
            TR_LABELS[label]: {
                "score": scores[label],
                "level": score_to_level(scores[label])
            }
            for label in LABELS
        }

        analysis = analyze_result(scores)

        return {
            "success": True,
            "scores": readable_scores,
            "raw_scores": scores,
            "general_status": analysis["general_status"],
            "suggestions": analysis["suggestions"],
            "note": "Bu sonuçlar yüz ve görüntü belirtilerine dayalı tahmini analizdir; kesin psikolojik veya akademik değerlendirme değildir."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analiz sırasında hata oluştu: {str(e)}")
