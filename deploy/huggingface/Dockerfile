# Container for the public SLT interface (Render). Builds from the public GitHub repo,
# so the hosted demo runs exactly the code and frozen models on main.
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV PATH=/home/user/.local/bin:$PATH PORT=7860
WORKDIR /home/user
# Rebuild whenever main gets a new commit
ADD --chown=user https://api.github.com/repos/EXSU-500-Team-2-Fall-2026/SLT/commits/main /tmp/slt-main.json
RUN git clone --depth 1 https://github.com/EXSU-500-Team-2-Fall-2026/SLT.git app
WORKDIR /home/user/app
# CPU-only PyTorch keeps the image small; then the rest of the pinned requirements
RUN pip install --no-cache-dir --user --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1 torchvision==0.29.1 \
    && pip install --no-cache-dir --user -r requirements.txt
EXPOSE 7860
CMD ["python", "-m", "src.interface"]
