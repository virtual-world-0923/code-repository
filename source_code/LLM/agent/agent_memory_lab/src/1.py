import hashlib
text = "abc"
a = text.encode()
b = hashlib.sha256(a)
c = b.hexdigest()
print(a)
print(b)
print(c)