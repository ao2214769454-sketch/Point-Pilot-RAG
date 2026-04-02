"""Point-Pilot 主入口

操作系统考点查询系统 CLI。
"""

import logging
import sys

# 配置日志
logging.basicConfig(
    level=logging.INFO,  # 使用INFO级别，避免过多DEBUG日志
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

# 设置第三方库日志级别
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("chromadb").setLevel(logging.WARNING)

from src.cli.interface import main

if __name__ == "__main__":
    main()