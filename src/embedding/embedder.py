"""本地Embedding服务封装

调用本地Embedding服务（8081端口，/embed路由）。
"""

from typing import List, Optional
import httpx
import logging

from src.config import settings

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """本地Embedding服务封装

    通过HTTP请求调用本地Embedding服务。
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout: float = None,
        batch_size: int = None
    ):
        self.base_url = base_url or settings.embedding_base
        self.endpoint = endpoint or settings.embedding_endpoint
        self.timeout = timeout or settings.embedding_timeout or 120.0
        self.batch_size = batch_size or settings.embedding_batch_size or 100
        self._client = httpx.Client(timeout=self.timeout)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文档（自动分批）"""
        # 检查输入
        if not texts:
            logger.warning("发送的texts列表为空!")
            return []

        # 过滤空字符串
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            logger.warning(f"texts列表中所有元素都是空字符串! 原始列表长度: {len(texts)}")
            return []

        if len(valid_texts) != len(texts):
            logger.warning(f"过滤掉 {len(texts) - len(valid_texts)} 个空字符串")

        logger.info(f"正在嵌入 {len(valid_texts)} 个文档，批量大小: {self.batch_size}")

        # 分批处理
        all_embeddings = []
        total_batches = (len(valid_texts) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(valid_texts), self.batch_size):
            batch = valid_texts[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1
            logger.info(f"处理批次 {batch_num}/{total_batches}，包含 {len(batch)} 个文档")

            batch_embeddings = self._embed_batch(batch)
            all_embeddings.extend(batch_embeddings)

        logger.info(f"嵌入完成，共 {len(all_embeddings)} 个向量，维度: {len(all_embeddings[0]) if all_embeddings else 0}")
        return all_embeddings

    def _embed_batch(self, batch: List[str]) -> List[List[float]]:
        """嵌入单个批次"""
        logger.debug(f"请求URL: {self.base_url}{self.endpoint}")
        logger.debug(f"发送内容: texts列表长度={len(batch)}, 第一个文本长度={len(batch[0])}")

        try:
            url = f"{self.base_url}{self.endpoint}"
            response = self._client.post(
                url,
                json={"texts": batch}
            )

            # 打印响应详情用于调试
            logger.debug(f"响应状态码: {response.status_code}")
            if response.status_code != 200:
                logger.error(f"响应内容: {response.text[:500]}")

            response.raise_for_status()

            result = response.json()
            embeddings = result.get("embeddings", result.get("data", []))

            # 处理不同的响应格式
            if isinstance(embeddings, list):
                if embeddings and isinstance(embeddings[0], dict):
                    # OpenAI格式: {"data": [{"embedding": [...]}]}
                    return [e["embedding"] for e in embeddings]
                else:
                    # 直接返回向量列表
                    return embeddings

            return embeddings

        except httpx.HTTPError as e:
            logger.error(f"Embedding请求失败: {e}")
            raise

    def embed_query(self, text: str) -> List[float]:
        """嵌入单个查询"""
        if not text or not text.strip():
            logger.warning("查询文本为空!")
            return []

        embeddings = self._embed_batch([text.strip()])
        return embeddings[0] if embeddings else []

    def close(self):
        """关闭HTTP客户端"""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class LangChainEmbedderAdapter:
    """LangChain Embedding适配器

    将LocalEmbedder适配为LangChain兼容的Embeddings接口。
    """

    def __init__(self, embedder: LocalEmbedder):
        self.embedder = embedder

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """嵌入文档列表"""
        return self.embedder.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        """嵌入查询"""
        return self.embedder.embed_query(text)