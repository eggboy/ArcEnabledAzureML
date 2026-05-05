FROM mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /uvx /usr/local/bin/

# Install Python dependencies via uv
COPY requirements.txt .
RUN uv pip install --system --no-cache-dir -r requirements.txt
