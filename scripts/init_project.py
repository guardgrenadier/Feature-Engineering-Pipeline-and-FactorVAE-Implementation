import os

DIRS = [
    "config",
    "operators",
    "engines",
    "pipelines",
    "utils",
    "scripts",
    "data/L1_RAW_DATA/stock_daily",
    "data/L1_RAW_DATA/stock_minute",
    "data/L1_RAW_DATA/index_daily",
    "data/L1_RAW_DATA/info",
    "data/L2_FEATURE_POOL",
    "data/L2_INDEX_POOL",
]

files = {
    "config/__init__.py": "",
    "operators/__init__.py": "",
    "engines/__init__.py": "",
    "pipelines/__init__.py": "",
    "utils/__init__.py": "",
}

def init():
    for d in DIRS:
        os.makedirs(d, exist_ok=True)
        print(f"Created dir: {d}")
    
    for f, content in files.items():
        with open(f, 'w', encoding='utf-8') as fp:
            fp.write(content)
        print(f"Created file: {f}")

if __name__ == "__main__":
    init()