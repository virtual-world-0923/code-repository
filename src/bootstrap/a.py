import sys
a = [1,2,3,4,5,6,7,8,9,0]
print(a)
print(sys.path)
import os
print("暗号检测:", os.environ.get("TEST_ENV_LOADED"))