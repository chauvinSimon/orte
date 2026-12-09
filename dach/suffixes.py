SUFFIXES = {
    "a$": "...",
    "i$": "...",
    "o$": "...",
}

# order = [
# ]
# for k in order:
#     print(f'"{k}": "{SUFFIXES[k]}",')
#     print()

for k1 in SUFFIXES:
    for k2 in SUFFIXES:
        if k1 != k2:
            if k2.endswith(k1):
                print(f"WARNING: {k1} in {k2}")


print("python placemap.py " + " ".join([f'"{s}"' for s in SUFFIXES]))