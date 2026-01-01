import os
import shutil
from pathlib import Path

# Original dataset
original_path = Path("data/EuroSAT")
# New simplified dataset
output_path = Path("data/EuroSAT_4Class")
output_path.mkdir(parents=True, exist_ok=True)

# Mapping: original → grouped class
class_map = {
    'Residential': 'Urban',
    'Industrial': 'Urban',
    'Highway': 'Urban',
    'Forest': 'Forest',
    'HerbaceousVegetation': 'Forest',
    'SeaLake': 'Water',
    'River': 'Water',
    'AnnualCrop': 'Other',
    'PermanentCrop': 'Other',
    'Pasture': 'Other',
}

# Create target folders
for label in set(class_map.values()):
    (output_path / label).mkdir(exist_ok=True)

# Copy images to new folders
for cls in class_map:
    src_folder = original_path / cls
    dst_folder = output_path / class_map[cls]
    
    for file in os.listdir(src_folder):
        shutil.copy(src_folder / file, dst_folder / file)

print("✅ Grouped dataset created in 'data/EuroSAT_4Class'")

