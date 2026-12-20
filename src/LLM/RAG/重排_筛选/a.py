import numpy as np
import operator
import sys

print(-sys.maxsize)


def cc(par:tuple[str,str]):
    p = tuple(i for i in par)
    print(type(p))
    print(p)
cc(("abc",))
cc(("abc","23"))

def b():
    students = [("张三", 85), ("李四", 92), ("王五", 78)]
    # students.sort(key=lambda item: item[1])
    print(students)


    OPS = {
        "$eq": lambda a,b: a==b,
        "$ne": lambda a,b: a!=b,
        "$gt": lambda a,b: a>b,
        "$gte": lambda a,b: a>=b,
        "$lt": lambda a,b: a<b,
        "$lte": lambda a,b: a<=b,
        "$in": lambda a, b: a in b,
    }
    op = "$eqj"
    s = (op not in OPS) or (not OPS[op](10, 10))
    print(s)

def a():
    # x = np.random.randint(1, 10, size=(2, 3, 4))
    x = np.array(
            [
                [
                    [3,4,4,8],
                    [5,9,9,9],
                    [9,1,8,2],
                ],
                [
                    [6,1,6,7],
                    [2,9,8,2],
                    [1,8,6,6],
                ]
            ]
        )
    print(x,x.shape)
    ind = np.argsort(x, axis=2)
    print(ind)
