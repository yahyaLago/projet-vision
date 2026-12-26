# Image unique : suivi de visages, OCR des tickets et interface web.
#
#   docker build -t projet-vision .
#   docker run -p 8501:8501 projet-vision          # interface web
#   docker run projet-vision python backend/face_tracking/main.py --source synthetic --no-display --save
#
# La webcam n'est pas accessible depuis un conteneur sous Windows/macOS :
# pour le suivi en direct, lancer l'application hors Docker.
FROM python:3.13-slim

# Tesseract (OCR) et Poppler (PDF) ne s'installent pas avec pip ;
# libgl1 et libglib2.0-0 sont requis par OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra poppler-utils \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /projet
COPY requirements.txt ./
COPY backend/face_tracking/requirements.txt backend/face_tracking/
COPY backend/ocr_extraction/requirements.txt backend/ocr_extraction/
COPY frontend/requirements.txt frontend/
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Modèles YuNet, SFace et SSD (~40 Mo), pour ne pas les télécharger au lancement.
RUN cd backend/face_tracking && python main.py --download-models

EXPOSE 8501
CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
