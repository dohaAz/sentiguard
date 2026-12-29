FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ api/
COPY src/ src/

# Commit de l'image, renvoyé par /health (permet de vérifier la version déployée)
ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION

RUN useradd -m -u 1000 user
USER user

# Render indique le port dans la variable PORT (10000 par défaut)
ENV PORT=10000
EXPOSE 10000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
