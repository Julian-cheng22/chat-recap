FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/data/hf_cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY chatrecap ./chatrecap
COPY scripts ./scripts
COPY app.py entrypoint.sh ./
RUN chmod +x entrypoint.sh
EXPOSE 8501
ENTRYPOINT ["./entrypoint.sh"]
