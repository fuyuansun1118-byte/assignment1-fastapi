"""Run from the project root: uv run uvicorn app.main:app --port 8000."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from app.cnn import load_classifier
from app.gan_api import router as gan_router, load_generator
from app.cifar_generation_api import router as cifar_router, load_cifar_generator
import torch
from rlqa.service import LLMService
from app.llm_api import router as llm_router
from app.image_api import router
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from app.bigram_model import BigramModel
from app.embeddings import calculate_embedding, load_model

# Sample corpus supplied in the Module 3 class activity.
CORPUS = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    app.state.nlp = load_model()
    app.state.bigram_model = BigramModel(CORPUS)
    model_path = Path(os.environ.get('CNN_MODEL_PATH', 'models/cifar10_cnn.pt'))
    app.state.classifier = load_classifier(model_path) if model_path.exists() else None
    gan_path = Path(os.environ.get('GAN_MODEL_PATH', 'models/mnist_gan.pt'))
    app.state.gan, app.state.gan_epochs = load_generator(gan_path) if gan_path.exists() else (None, 0)
    for kind in ['ebm','diffusion']:
        path = Path(os.environ.get(f'{kind.upper()}_MODEL_PATH', f'models/cifar10_{kind}.pt'))
        setattr(app.state, kind, load_cifar_generator(path, kind) if path.exists() else None)
    llm_root = Path(os.environ.get('LLM_MODEL_DIR', 'models'))
    metadata = llm_root / 'llm_metadata.json'
    app.state.llm = LLMService(llm_root/'gpt2_base', llm_root/'llm_sft', llm_root/'llm_rl', metadata) if metadata.exists() else None
    yield
    del app.state.nlp


app = FastAPI(
    title="Assignments 1-5: Text, Images and RL QA",
    version="5.0.0",
    description="Bigram text generation, spaCy word embeddings and a trained CIFAR-10 CNN classifier, MNIST GAN, CIFAR-10 EBM and diffusion image generation.",
    lifespan=lifespan,
)

SingleWord = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=r"^\w+$")]


class TextGenerationRequest(BaseModel):
    start_word: SingleWord = Field(examples=["the"])
    length: int = Field(default=20, ge=1, le=200, strict=True)


class EmbeddingRequest(BaseModel):
    word: SingleWord = Field(examples=["apple"])


class EmbeddingResponse(BaseModel):
    word: str
    model: str
    dimensions: int
    embedding: list[float]


@app.get("/")
def read_root():
    return {"Hello": "World", "docs": "/docs"}


@app.get("/health")
def health():
    # Requests are served only after the lifespan model load succeeds.
    return {"status": "ok", "model": "en_core_web_lg",
            "classifier_ready": app.state.classifier is not None,
            "gan_ready": app.state.gan is not None,
            "ebm_ready": app.state.ebm is not None,
            "diffusion_ready": app.state.diffusion is not None,
            "llm_ready": app.state.llm is not None}


@app.post("/generate")
def generate_text(body: TextGenerationRequest, request: Request):
    text = request.app.state.bigram_model.generate_text(body.start_word, body.length)
    return {"generated_text": text}


@app.post("/embedding", response_model=EmbeddingResponse)
def embedding(body: EmbeddingRequest, request: Request):
    """Return the complete static vector; reject unknown or multi-token words."""
    try:
        return calculate_embedding(request.app.state.nlp, body.word)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

app.include_router(router)

app.include_router(gan_router)

app.include_router(cifar_router)

app.include_router(llm_router)
