# docker build -t humboldt . && docker run --rm -p 8000:8000 humboldt
# Runs the live demo by default. For your own servers:
#   docker run --rm -p 8000:8000 -v "$PWD:/work" humboldt serve --config /work/fleet.yaml
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY humboldt ./humboldt
COPY bench ./bench
RUN pip install --no-cache-dir . && useradd --create-home humboldt
USER humboldt
EXPOSE 8000
ENTRYPOINT ["humboldt"]
CMD ["demo", "--host", "0.0.0.0"]
