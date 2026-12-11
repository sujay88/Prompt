FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 app

COPY --chown=app:app config.py .
COPY --chown=app:app code/ ./code/
COPY --chown=app:app parQ/ ./parQ/
COPY --chown=app:app prompt/ ./prompt/

USER app

CMD ["python", "-m", "code.caller"]
