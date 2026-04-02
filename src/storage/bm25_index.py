"""BM25关键字索引

使用BM25进行关键字精确匹配，支持持久化。
"""

from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
import re
import pickle
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class BM25Index:
    """BM25关键字索引

    用于专业术语的精确匹配，支持持久化存储。
    """

    def __init__(self, persist_path: str = None):
        self._index: Optional[BM25Okapi] = None
        self._documents: List[Dict[str, Any]] = []
        self._tokenized_corpus: List[List[str]] = []
        self._persist_path = persist_path or "data/vector_db/bm25_index.pkl"

    def build_index(self, documents: List[Dict[str, Any]]) -> None:
        """构建BM25索引"""
        self._documents = documents

        # 分词
        self._tokenized_corpus = [self._tokenize(doc["content"]) for doc in documents]

        # 构建索引
        self._index = BM25Okapi(self._tokenized_corpus)

        logger.info(f"BM25索引构建完成，共 {len(documents)} 个文档")

        # 持久化
        self._save()

    def _tokenize(self, text: str) -> List[str]:
        """分词"""
        tokens = []

        # 分割中文词（每个字作为token）
        chinese_chars = re.findall(r'[\u4e00-\u9fff]+', text)
        for chars in chinese_chars:
            tokens.extend(list(chars))

        # 分割英文词
        english_words = re.findall(r'[a-zA-Z]+', text)
        tokens.extend(english_words)

        # 分割数字
        numbers = re.findall(r'\d+', text)
        tokens.extend(numbers)

        return tokens

    def search(self, query: str, k: int = None) -> List[Dict[str, Any]]:
        """搜索"""
        if self._index is None:
            # 尝试加载
            if not self._load():
                logger.warning("BM25索引未构建")
                return []

        k = k or 5
        tokenized_query = self._tokenize(query)

        # 获取分数
        scores = self._index.get_scores(tokenized_query)

        # 排序并取Top-K
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                result = {
                    "content": self._documents[idx]["content"],
                    "metadata": self._documents[idx].get("metadata", {}),
                    "score": scores[idx]
                }
                results.append(result)

        return results

    def _save(self) -> None:
        """保存索引到磁盘"""
        try:
            persist_path = Path(self._persist_path)
            persist_path.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "documents": self._documents,
                "tokenized_corpus": self._tokenized_corpus
            }

            with open(persist_path, 'wb') as f:
                pickle.dump(data, f)

            logger.info(f"BM25索引已保存到 {persist_path}")
        except Exception as e:
            logger.warning(f"BM25索引保存失败: {e}")

    def _load(self) -> bool:
        """从磁盘加载索引"""
        try:
            persist_path = Path(self._persist_path)

            if not persist_path.exists():
                return False

            with open(persist_path, 'rb') as f:
                data = pickle.load(f)

            self._documents = data.get("documents", [])
            self._tokenized_corpus = data.get("tokenized_corpus", [])

            if self._tokenized_corpus:
                self._index = BM25Okapi(self._tokenized_corpus)
                logger.info(f"BM25索引已从 {persist_path} 加载，共 {len(self._documents)} 个文档")
                return True

            return False
        except Exception as e:
            logger.warning(f"BM25索引加载失败: {e}")
            return False

    def update_index(self, new_documents: List[Dict[str, Any]]) -> None:
        """更新索引（添加新文档）"""
        self._documents.extend(new_documents)
        new_tokenized = [self._tokenize(doc["content"]) for doc in new_documents]
        self._tokenized_corpus.extend(new_tokenized)
        self._index = BM25Okapi(self._tokenized_corpus)
        self._save()

    def clear(self) -> None:
        """清空索引"""
        self._index = None
        self._documents = []
        self._tokenized_corpus = []

        # 删除持久化文件
        try:
            persist_path = Path(self._persist_path)
            if persist_path.exists():
                persist_path.unlink()
        except Exception:
            pass

    def get_document_count(self) -> int:
        """获取文档数量"""
        if self._index is None:
            self._load()
        return len(self._documents)