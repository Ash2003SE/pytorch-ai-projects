"""
Brown Bear Image Classification using 3 Pre-trained PyTorch Models
ResNet-50, VGG-16, EfficientNet-B0 (ImageNet pretrained)
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import models

CORRECT_ID = 294  # brown_bear
BEAR_IDS = {294, 295, 296, 297}  # all bear species


def run_model(model, name, files, weights):
    preprocess = weights.transforms()
    idx_to_label = weights.meta["categories"]
    model.eval()
    results = []
    with torch.no_grad():
        for fname in files:
            img = Image.open(fname).convert("RGB")
            out = model(preprocess(img).unsqueeze(0))
            probs = torch.softmax(out[0], 0)
            top5p, top5i = torch.topk(probs, 5)
            t1 = top5i[0].item()
            results.append(
                {
                    "file": fname.name,
                    "top1_id": t1,
                    "top1_label": idx_to_label[t1],
                    "top1_conf": top5p[0].item() * 100,
                    "exact": t1 == CORRECT_ID,
                    "any_bear": t1 in BEAR_IDS,
                    "top5_has_bear": CORRECT_ID in top5i.tolist(),
                    "top5": [
                        (
                            top5i[i].item(),
                            idx_to_label[top5i[i].item()],
                            top5p[i].item() * 100,
                        )
                        for i in range(5)
                    ],
                }
            )
    n = len(results)
    exact = sum(r["exact"] for r in results)
    bear = sum(r["any_bear"] for r in results)
    top5 = sum(r["top5_has_bear"] for r in results)
    print(f"\n{'=' * 55}")
    print(f" {name}")
    print(f"{'=' * 55}")
    print(f" Exact brown_bear (top-1): {exact}/{n} = {exact / n * 100:.1f}%")
    print(f" Any bear species (top-1): {bear}/{n}  = {bear / n * 100:.1f}%")
    print(f" brown_bear in top-5:      {top5}/{n}  = {top5 / n * 100:.1f}%")
    misses = [r for r in results if not r["any_bear"]]
    if misses:
        print(f"\n Misclassified ({len(misses)} images):")
        for r in misses:
            t5 = ", ".join(f"{l}({c:.0f}%)" for _, l, c in r["top5"])
            print(f"  {r['file'][:45]}  -> {r['top1_label']}({r['top1_conf']:.0f}%)")
            print(f"    top5: {t5}")
    return {
        "model": name,
        "n": n,
        "exact": exact,
        "bear": bear,
        "top5": top5,
        "misses": misses,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a folder of known brown bear photos"
    )
    parser.add_argument("folder", type=Path)
    choices = {
        "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
        "vgg16": (models.vgg16, models.VGG16_Weights.IMAGENET1K_V1),
        "efficientnet_b0": (
            models.efficientnet_b0,
            models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        ),
    }
    parser.add_argument("--model", choices=choices)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("Provide an image directory")
    files = sorted(
        f
        for f in args.folder.iterdir()
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not files:
        parser.error("No JPEG or PNG images found")
    summaries = []
    for name, (make, w) in choices.items():
        if not args.model or args.model == name:
            summaries.append(run_model(make(weights=w), name, files, w))
    print(f"\n{'=' * 55}")
    print(" COMPARISON SUMMARY")
    print(f"{'=' * 55}")
    print(f"{'Model':<20} {'Exact%':>8} {'AnyBear%':>10} {'Top5%':>8}")
    print("-" * 50)
    for s in summaries:
        print(
            f"{s['model']:<20} {s['exact'] / s['n'] * 100:>7.1f}% {s['bear'] / s['n'] * 100:>9.1f}% {s['top5'] / s['n'] * 100:>7.1f}%"
        )


if __name__ == "__main__":
    main()
