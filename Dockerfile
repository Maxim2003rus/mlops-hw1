FROM python:3.12-slim AS deps
RUN pip install --no-cache-dir --target=/deps uvicorn==0.35.0 click==8.2.1 h11==0.16.0

FROM python:3.12-slim
WORKDIR /app
COPY --from=deps /deps /app
COPY run.py server.py weights.json NOTICE ./
USER 65532:65532
EXPOSE 8080
CMD ["python","-B","run.py"]
