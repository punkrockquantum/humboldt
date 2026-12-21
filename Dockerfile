FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY humboldt ./humboldt
COPY bench ./bench
RUN pip install --no-cache-dir .
COPY config ./config
EXPOSE 8000
CMD ["humboldt-gateway", "--config", "/app/config/example.yaml", "--port", "8000"]
