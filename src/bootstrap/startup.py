import builtins
import sys

# 仅在交互式终端中启用 rich 美化，避免污染管道输出（如 uv、subprocess 等）
if sys.stdout is not None and sys.stdout.isatty():
    try:
        from rich import print as rprint
        from rich.pretty import pprint as rpprint
        from rich.traceback import install

        builtins.print = rprint
        builtins.pprint = rpprint
        install(show_locals=False)
    except ImportError:
        pass

from dotenv import find_dotenv, load_dotenv

env_file = find_dotenv(usecwd=True)
if env_file:
    load_dotenv(env_file, override=True)
