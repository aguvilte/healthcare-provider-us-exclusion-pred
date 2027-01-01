FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# XGBoost requires the OpenMP runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY Pipfile Pipfile.lock ./
RUN pip install pipenv \
    && pipenv install --system --deploy --ignore-pipfile

# predict.py reuses feature preparation from train.py.
COPY predict.py train.py model.bin ./

RUN useradd --create-home appuser
USER appuser

EXPOSE 9696

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:9696/health', timeout=4)" || exit 1

CMD ["gunicorn", "--bind", "0.0.0.0:9696", "--workers", "1", "--timeout", "120", "predict:app"]
