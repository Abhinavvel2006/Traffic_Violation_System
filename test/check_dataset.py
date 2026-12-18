from pathlib import Path
from collections import Counter

DATASET = Path(
    r"D:\Abhinav\AI\AIML\Traffic Violation System\helmet_dataset"
)

splits = ["train", "valid", "test"]

for split in splits:
    label_dir = DATASET / split / "labels"

    counts = Counter()
    total_files = 0
    empty_files = 0
    missing_files = []

    for file in label_dir.glob("*.txt"):
        total_files += 1
        lines = file.read_text().strip().splitlines()

        if not lines:
            empty_files += 1
            continue

        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                counts[class_id] += 1

    print(f"\n--- {split.upper()} ---")
    print("Label files:", total_files)
    print("Empty labels:", empty_files)
    print("Helmet:", counts[0])
    print("No helmet:", counts[1])
    print("Total objects:", sum(counts.values()))
