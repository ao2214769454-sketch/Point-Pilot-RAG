from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import List
import asyncio
from concurrent.futures import ThreadPoolExecutor
import time
import os

app = FastAPI()

# 配置
MODEL_PATH = './models/bge-large-zh-v1.5'
DEVICE = os.getenv('DEVICE', 'cpu')
MAX_WORKERS = int(os.getenv('MAX_WORKERS', '2'))
BATCH_SIZE = int(os.getenv('BATCH_SIZE', '100'))

# 全局模型和线程池
model = SentenceTransformer(MODEL_PATH, device=DEVICE)
executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)

# 统计信息
request_count = 0
total_inference_time = 0.0


class TextData(BaseModel):
    texts: List[str]


class EmbedResponse(BaseModel):
    embeddings: List[List[float]]
    inference_time_ms: float


@app.post("/embed", response_model=EmbedResponse)
async def get_embeddings(data: TextData):
    """
    生成文本嵌入向量

    - texts: 文本列表，每个文本会被编码为1024维向量
    - 返回归一化后的嵌入向量
    """
    global request_count, total_inference_time

    if not data.texts:
        raise HTTPException(status_code=400, detail="texts列表不能为空")

    if len(data.texts) > BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"批量大小超过限制{BATCH_SIZE}")

    start_time = time.time()

    # 在线程池中执行同步的模型推理，避免阻塞事件循环
    loop = asyncio.get_event_loop()
    try:
        vecs = await loop.run_in_executor(
            executor,
            lambda: model.encode(data.texts, normalize_embeddings=True)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"模型推理失败: {str(e)}")

    inference_time = (time.time() - start_time) * 1000
    request_count += 1
    total_inference_time += inference_time

    return {
        "embeddings": vecs.tolist(),
        "inference_time_ms": round(inference_time, 2)
    }


@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "model": MODEL_PATH,
        "device": DEVICE,
        "avg_inference_time_ms": round(total_inference_time / request_count, 2) if request_count > 0 else 0,
        "total_requests": request_count
    }


@app.get("/")
async def root():
    """服务信息"""
    return {
        "service": "Embedding Service",
        "model": "bge-large-zh-v1.5",
        "version": "1.0.0",
        "endpoints": {
            "embed": "POST /embed",
            "health": "GET /health"
        }
    }


if __name__ == "__main__":
    import uvicorn

    # 使用多进程 workers 提高并发能力
    uvicorn.run(
        "embedding_service:app",
        host="0.0.0.0",
        port=8081,
        workers=1,  # 可以设置为 os.cpu_count() 来利用多核
        access_log=True
    )
