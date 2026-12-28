# The hosted web app. Fly.io builds this from the files on the computer that runs `fly deploy`.
FROM python:3.13-slim
WORKDIR /app
COPY requirements-host.txt .
RUN pip install --no-cache-dir -r requirements-host.txt
COPY transfer transfer
COPY midseason_draft midseason_draft
COPY webapp webapp
CMD ["python", "webapp/run.py"]
