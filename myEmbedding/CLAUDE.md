# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a local embedding service that exposes a FastAPI HTTP API for generating text embeddings using the BAAI/bge-large-zh-v1.5 model (a Chinese language embedding model). The service runs inference on CPU and is designed for local deployment.

## Architecture

- **[`embedding_service.py`](embedding_service.py)** - FastAPI application with a single `/embed` endpoint
  - Loads the BGE model from [`./models/bge-large-zh-v1.5`](models/bge-large-zh-v1.5) at startup (CPU-only)
  - Accepts POST requests with a JSON body containing a list of texts
  - Returns normalized embeddings as a 2D array

## Dependencies

The service requires:
- `fastapi` - Web framework
- `pydantic` - Request/response validation
- `sentence-transformers` - Embedding model inference
- `uvicorn` - ASGI server
- `torch` - PyTorch backend

## Running the Service

```bash
# Install dependencies
pip install fastapi pydantic sentence-transformers uvicorn torch

# Start the server
python embedding_service.py
```

The server starts on `http://0.0.0.0:8081` by default.

## API Usage

**Endpoint:** `POST /embed`

**Request body:**
```json
{
  "texts": ["文本1", "文本2"]
}
```

**Response:**
```json
{
  "embeddings": [[0.1, 0.2, ...], [0.3, 0.4, ...]]
}
```

## Model Details

- **Model:** BAAI/bge-large-zh-v1.5
- **Embedding dimension:** 1024
- **Language:** Chinese (optimized for Chinese text)
- **Location:** [`models/bge-large-zh-v1.5/`](models/bge-large-zh-v1.5/)
- **Device:** CPU (configured via `device='cpu'`)

For retrieval tasks, the model supports an optional query instruction: `"为这个句子生成表示以用于检索相关文章："`
