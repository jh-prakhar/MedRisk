
from pathlib import Path

# Project root = folder containing this script
ROOT = Path(__file__).resolve().parent

def inspect_folder(folder, indent=""):
    items = sorted(
        folder.iterdir(),
        key=lambda x: (x.is_file(), x.name.lower())
    )

    for index, item in enumerate(items):
        is_last = index == len(items) - 1
        connector = "└── " if is_last else "├── "

        if item.is_dir():
            print(f"{indent}{connector}📁 {item.name}")
            inspect_folder(
                item,
                indent + ("    " if is_last else "│   ")
            )
        else:
            size_kb = item.stat().st_size / 1024
            print(
                f"{indent}{connector}📄 {item.name} "
                f"({size_kb:.2f} KB)"
            )

print(f"\nPROJECT STRUCTURE: {ROOT}\n")
print(ROOT.name + "/")
inspect_folder(ROOT)
