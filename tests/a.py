text = "123,45,678"
sep = ','
raw_parts = text.split(sep)
parts = []
for i, p in enumerate(raw_parts,1):
    if i < len(raw_parts):
        p = p + sep
    if p.strip():
        parts.append(p)

print(parts)
print(len(parts))