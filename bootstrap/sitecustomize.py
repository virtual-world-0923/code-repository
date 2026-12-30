import builtins
import sys

# 仅在交互式终端中启用 rich 美化，避免污染管道输出（如 uv、subprocess 等）
if sys.stdout is not None and sys.stdout.isatty():
    try:
        from rich import print as rprint
        from rich.pretty import pprint as rpprint
        from rich.traceback import install

        builtins.print = rprint
        builtins.pprint = rpprint # type: ignore[attr-defined]
        install(show_locals=False)
    except ImportError:
        pass

# 查找读取.env环境变量文件
from dotenv import find_dotenv, load_dotenv

env_file = find_dotenv(usecwd=True)
if env_file:
    load_dotenv(env_file, override=True)

# 设置执行py代码产生的字节码缓存文件存放目录
import os

sys.pycache_prefix = os.environ.get("PYTHONPYCACHEPREFIX")