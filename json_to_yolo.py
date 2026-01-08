import json
import os
from PIL import Image

def convert(split):
    image_dir = f"seed_yolo/images/{split}"
    label_dir = f"seed_yolo/labels/{split}"

    os.makedirs(label_dir, exist_ok=True)

    for file in os.listdir(image_dir):
        if not file.endswith(".json"):
            continue

        json_path = os.path.join(image_dir, file)

        with open(json_path) as f:
            data = json.load(f)

        image_name = data["imagePath"]
        image_path = os.path.join(image_dir, image_name)

        if not os.path.exists(image_path):
            continue

        img = Image.open(image_path)
        w, h = img.size

        txt_path = os.path.join(label_dir, file.replace(".json", ".txt"))

        with open(txt_path, "w") as out:
            for shape in data["shapes"]:
                points = shape["points"]

                x = [p[0] for p in points]
                y = [p[1] for p in points]

                x_min, x_max = min(x), max(x)
                y_min, y_max = min(y), max(y)

                x_center = ((x_min + x_max) / 2) / w
                y_center = ((y_min + y_max) / 2) / h
                bw = (x_max - x_min) / w
                bh = (y_max - y_min) / h

                out.write(f"0 {x_center} {y_center} {bw} {bh}\n")

# convert train & val
convert("train")
convert("val")
