import runpy
from pathlib import Path

boot = Path(__file__).resolve().parents[1] / "bootstrap" / "_startup.py"
if boot.exists():

    '''
        直接按文件路径执行一个外部 .py 脚本
        str(boot)：目标文件的完整路径字符串
        run_name：指定这个脚本在运行时，它的内部变量 __name__ 的值是什么。如果不传这个参数，__name__ 默认会变成 "<run_path>"
    '''
    runpy.run_path(str(boot), run_name="startup")
