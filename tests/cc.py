a = "aaa"
b = ("bbb","bbb","bbb","bbb","bbb","bbb")

print(type(a))
print(type(b))

import os
print("暗号检测:", os.environ.get("TEST_ENV_LOADED"))