FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app.py .

EXPOSE 8501

# 容器內須綁 0.0.0.0；port 與 EXPOSE / compose ports 一致即可
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]