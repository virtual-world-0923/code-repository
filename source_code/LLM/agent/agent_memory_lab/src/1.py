def _normalize(text: str) -> str:
    return " ".join(text.lower().split())

a = _normalize("用户偏好使用 Python 3.11。")
print(a)