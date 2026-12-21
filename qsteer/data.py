"""Read fixed test splits and class names."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

from PIL import Image
import torch


# Canonical directory, accepted older directory names, image prefix, split file.
DATASETS = {
    "sun397": ("sun397", ("SUN397",), "SUN397", "SUN397", 397, 19850),
    "fgvc": ("fgvc_aircraft", (), "images", None, 100, 3333),
    "eurosat": ("eurosat", (), "2750", "EuroSAT", 10, 8100),
    "stanford_cars": ("stanford_cars", ("StanfordCars",), "", "StanfordCars", 196, 8041),
    "food101": ("food-101", ("Food101",), "images", "Food101", 101, 30300),
    "oxford_pets": ("oxford_pets", ("OxfordPets",), "images", "OxfordPets", 37, 3669),
    "oxford_flowers": ("oxford_flowers", ("Flower102",), "jpg", "OxfordFlowers", 102, 2463),
    "caltech101": ("caltech-101", ("Caltech101",), "101_ObjectCategories", "Caltech101", 100, 2465),
    "dtd": ("dtd", ("DTD",), "images", "DescribableTextures", 47, 1692),
    "ucf101": ("ucf101", ("UCF101",), "UCF-101-midframes", "UCF101", 101, 3783),
    "imagenet": ("imagenet", (), "val", None, 1000, 50000),
}
HINTED_DATASETS = {"fgvc", "eurosat", "food101", "oxford_pets", "oxford_flowers", "dtd", "ucf101"}
SPLIT_IDS = {
    "caltech101": "1hyarUivQE36mY6jSomru6Fjd-JzwcCzN",
    "oxford_pets": "1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs",
    "stanford_cars": "1ObCFbaAgVu0I-k_Au-gIUcefirdAuizT",
    "oxford_flowers": "1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT",
    "food101": "1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl",
    "sun397": "1y2RD81BYuiyvebdN-JymPfyWYcd8_MUq",
    "dtd": "1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x",
    "eurosat": "1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o",
    "ucf101": "1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y",
}


def dataset_dir(root, name):
    canonical, aliases, *_ = DATASETS[name]
    for folder in (canonical, *aliases):
        candidate = Path(root).expanduser() / folder
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Missing {Path(root) / canonical}. See the dataset section of README.md.")


@dataclass
class TestSplit:
    name: str
    directory: Path
    paths: list
    labels: torch.Tensor
    classnames: list
    sample_ids: list


def read_split(root, name, check_images=True):
    directory = dataset_dir(root, name)
    _, _, prefix, split_name, expected_classes, expected_samples = DATASETS[name]
    if name == "fgvc":
        classnames = (directory / "variants.txt").read_text().splitlines()
        classnames = [value.strip() for value in classnames if value.strip()]
        mapping = {value: index for index, value in enumerate(classnames)}
        entries = []
        for line in (directory / "images_variant_test.txt").read_text().splitlines():
            image, classname = line.strip().split(" ", 1)
            entries.append((f"{image}.jpg", mapping[classname], classname))
        image_root = directory / prefix
    elif name == "imagenet":
        image_root = directory / "val"
        if not image_root.is_dir():
            image_root = directory / "images" / "val"
        if not image_root.is_dir():
            raise FileNotFoundError(f"Missing {directory}/val/<synset>/*.JPEG")
        names = json.loads(Path(__file__).with_name("imagenet_classes.json").read_text())
        synsets = sorted(p.name for p in image_root.iterdir() if p.is_dir())
        if synsets != sorted(names):
            raise ValueError("ImageNet val must contain exactly the 1,000 ILSVRC2012 synset folders.")
        classnames = [names[synset] for synset in synsets]
        extensions = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp"}
        entries = [
            (str(path.relative_to(image_root)), label, classnames[label])
            for label, synset in enumerate(synsets)
            for path in sorted((image_root / synset).rglob("*"))
            if path.is_file() and path.suffix.lower() in extensions
        ]
    else:
        split_file = directory / f"split_zhou_{split_name}.json"
        if not split_file.is_file():
            raise FileNotFoundError(f"Missing {split_file}. Run download-splits; do not generate a new split.")
        payload = json.loads(split_file.read_text())
        entries = payload["test"]  # Keep the original list order: sampling uses these indices.
        mapping = {}
        for section in ("train", "val", "test"):
            for _, label, classname in payload[section]:
                label = int(label)
                if label in mapping and mapping[label] != classname:
                    raise ValueError(f"Conflicting class names for label {label}: {split_file}")
                mapping[label] = classname
        if sorted(mapping) != list(range(len(mapping))):
            raise ValueError(f"Labels must be contiguous and zero-based: {split_file}")
        classnames = [mapping[label] for label in range(len(mapping))]
        image_root = directory / prefix

    paths = []
    for relative, _, _ in entries:
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected an image path relative to its dataset: {relative}")
        paths.append(image_root / relative)
    labels = torch.tensor([int(entry[1]) for entry in entries], dtype=torch.long)
    if len(classnames) != expected_classes or len(paths) != expected_samples:
        raise ValueError(
            f"{name}: found {len(classnames)} classes/{len(paths)} test images; "
            f"paper requires {expected_classes}/{expected_samples}. Check the split and extraction layout."
        )
    if sorted(labels.unique().tolist()) != list(range(expected_classes)):
        raise ValueError(f"{name}: test labels do not cover the expected classes")
    for _, label, classname in entries:
        if classnames[int(label)] != classname:
            raise ValueError(f"{name}: class-name/label mismatch")
    # Resolve symlinks and use paths relative to the common image directory.
    resolved = [path.resolve() for path in paths]
    common_root = Path(os.path.commonpath([str(path) for path in resolved]))
    if common_root in resolved:
        common_root = common_root.parent
    sample_ids = [f"{name}/{path.relative_to(common_root).as_posix()}" for path in resolved]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f"{name}: duplicate test images")
    if check_images:
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)} missing test images; first: {missing[0]}")
    return TestSplit(name, directory, paths, labels, classnames, sample_ids)


class Images(torch.utils.data.Dataset):
    def __init__(self, split, transform):
        self.split, self.transform = split, transform

    def __len__(self):
        return len(self.split.paths)

    def __getitem__(self, index):
        with Image.open(self.split.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, self.split.labels[index]


def class_names(root, name):
    """Class vocabulary for text-only training/encoding; no image decoding."""
    if name == "imagenet":
        mapping = json.loads(Path(__file__).with_name("imagenet_classes.json").read_text())
        return [mapping[synset] for synset in sorted(mapping)]
    return read_split(root, name, check_images=False).classnames


def download_splits(root, datasets):
    import gdown

    for name in datasets:
        if name not in SPLIT_IDS:
            continue
        folder, aliases, _, split_name, *_ = DATASETS[name]
        existing = [Path(root) / item for item in (folder, *aliases) if (Path(root) / item).is_dir()]
        destination = (existing[0] if existing else Path(root) / folder) / f"split_zhou_{split_name}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            print(f"Keeping existing {destination}")
            continue
        temporary = destination.with_suffix(".download")
        try:
            downloaded = gdown.download(id=SPLIT_IDS[name], output=str(temporary), quiet=False)
            if downloaded is None:
                raise RuntimeError(f"Split download failed for {name}; use the fixed-split link in README.md")
            payload = json.loads(temporary.read_text())
            if not all(key in payload for key in ("train", "val", "test")):
                raise ValueError(f"Not a fixed split JSON: {temporary}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

