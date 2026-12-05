# Study and dashboard on CPU from the committed tone scores; scoring the releases again needs the
# RoBERTa model from finsent-lora (mount it and pass --model-dir) and is much faster on a GPU.
#   docker build -t earntone .
#   docker run --rm -e SEC_USER_AGENT="your-project you@example.com" -v "$PWD/data:/app/data" earntone download
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" earntone study
#   docker run --rm -v "$PWD/reports:/app/reports" -v "$PWD/docs:/app/docs" earntone dashboard
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY earntone earntone
COPY tests tests
COPY data/events.csv data/tone.csv data/
COPY reports reports
RUN pip install --no-cache-dir -e ".[nlp,dev]"
ENTRYPOINT ["python", "-m", "earntone"]
CMD ["study"]
