"""CLI 入口。"""

import argparse
from pathlib import Path

from .bootstrap import build_app


def main():
    parser = argparse.ArgumentParser(description="Agent Memory Lab")  # 创建命令行参数解析器，并设置程序简介
    parser.add_argument("--demo", action="store_true", help="运行完整演示")  # 添加开关参数：命令行加上它时为 True，不加默认为 False
    parser.add_argument("--data-dir", default="data/runtime")  # 添加数据目录参数：不传时默认使用 "data/runtime"
    parser.add_argument("--fixtures-dir", default="fixtures")  # 添加测试素材目录参数：不传时默认使用 "fixtures"
    args = parser.parse_args()  # 解析终端传入的所有参数，并把结果存入 args 中

    app = build_app(Path(args.data_dir), Path(args.fixtures_dir))
    if args.demo:
        app.run_demo()
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
