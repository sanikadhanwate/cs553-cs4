FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0

# 1) System packages first: they almost never change, so this layer stays
#    cached. ffmpeg decodes uploaded audio; prometheus-node-exporter serves
#    container metrics on port 9100. Removing the apt lists keeps the layer small.
RUN apt-get update && \
    apt-get install -yq --no-install-recommends \
        ca-certificates ffmpeg prometheus-node-exporter && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/app

# 2) Python dependencies next: this slow layer only re-runs when
#    requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3) Application code last: editing app.py only rebuilds this tiny layer.
COPY app.py .

# 7860 = Gradio UI, 8000 = Python Prometheus metrics, 9100 = node-exporter
EXPOSE 7860 8000 9100

# Start node-exporter in the background, then replace the shell with Python so
# the app is PID 1 and receives `docker stop` signals correctly.
CMD ["bash", "-c", "prometheus-node-exporter --web.listen-address=':9100' & exec python /opt/app/app.py"]
