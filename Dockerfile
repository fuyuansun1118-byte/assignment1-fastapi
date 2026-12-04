FROM python:3.12-slim-bookworm
WORKDIR /code
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt ./
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY app ./app
COPY helper_lib ./helper_lib
COPY rlqa ./rlqa
COPY prepare_llm.py ./prepare_llm.py
COPY models/mnist_gan.pt ./models/mnist_gan.pt
COPY models/cifar10_ebm.pt ./models/cifar10_ebm.pt
COPY models/cifar10_diffusion.pt ./models/cifar10_diffusion.pt
COPY models/cifar10_cnn.pt ./models/cifar10_cnn.pt
COPY models/llm_base_manifest.json ./models/llm_base_manifest.json
COPY models/llm_metadata.json ./models/llm_metadata.json
COPY models/llm_sft ./models/llm_sft
COPY models/llm_rl ./models/llm_rl
RUN python prepare_llm.py --base-dir models/gpt2_base
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1/health', timeout=4)"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
