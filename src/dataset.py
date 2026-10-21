import json
import requests
from pathlib import Path
from pprint import pprint

def load_math_train(local_path="data/math_train.json", save_copy=True):
    local_path = Path(local_path)
    if not local_path.is_absolute():
        local_path = Path(__file__).resolve().parent.parent / local_path
    url = (
        "https://raw.githubusercontent.com/rasbt/"
        "math_full_minus_math500/refs/heads/main/"
        "math_full_minus_math500.json"
    )
    backup_url = (
        "https://f001.backblazeb2.com/file/reasoning-from-scratch/"
        "MATH/math_full_minus_math500.json"
    )

    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
        except requests.RequestException:
            print("Using backup URL")
            r = requests.get(backup_url, timeout=30)
            r.raise_for_status()

        data = r.json()
        if save_copy:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with local_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
    return data

if __name__ == "__main__":
    math_train = load_math_train()
    print("Dataset size:", len(math_train))
    pprint(math_train[4])
