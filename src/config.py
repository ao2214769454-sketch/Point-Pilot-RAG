"""配置管理模块

使用 pydantic-settings 管理所有配置项，支持环境变量和 .env 文件。
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    """系统配置"""

    # LLM配置
    api_key: str = Field(default="", description="LLM API密钥")
    api_base: str = Field(default="https://api.openai.com/v1", description="LLM API基础URL")
    llm_model: str = Field(default="gpt-4o-mini", description="LLM模型名称")
    llm_temperature: float = Field(default=0.3, description="LLM温度参数")

    # Embedding配置（本地服务）
    embedding_base: str = Field(default="http://localhost:8081", description="Embedding服务基础URL")
    embedding_endpoint: str = Field(default="/embed", description="Embedding服务路由")
    embedding_model: str = Field(default="local-model", description="Embedding模型名称")
    embedding_dim: int = Field(default=1024, description="Embedding向量维度")
    embedding_timeout: float = Field(default=120.0, description="Embedding请求超时时间(秒)")
    embedding_batch_size: int = Field(default=100, description="Embedding批量大小限制")

    # 路径配置
    pdf_dir: str = Field(default="data/pdfs", description="PDF文档目录")
    vector_db_path: str = Field(default="data/vector_db", description="向量数据库路径")

    # 分割配置
    child_chunk_size: int = Field(default=200, description="子块大小")
    parent_chunk_size: int = Field(default=1500, description="父块大小")
    child_chunk_overlap: float = Field(default=0.15, description="子块重叠比例")

    # 检索配置
    vector_top_k: int = Field(default=5, description="向量检索Top-K")
    bm25_top_k: int = Field(default=5, description="BM25检索Top-K")
    final_top_k: int = Field(default=10, description="最终返回Top-K")
    score_threshold: float = Field(default=0.7, description="相似度阈值")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# 全局配置实例
settings = Settings()