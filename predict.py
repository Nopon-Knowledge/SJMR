"""Render SJMR detections in the coordinate system of the input image."""

import argparse

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms.functional import to_tensor
from ultralytics.utils.nms import non_max_suppression

from detector import RegionalDetector


def letterbox(image, size=640):
    width, height = image.size
    ratio = min(size / width, size / height)
    new_w, new_h = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(image.resize((new_w, new_h), Image.Resampling.BILINEAR), (left, top))
    return to_tensor(canvas), (left, top, new_w / width, new_h / height)


def original_boxes(boxes, transform, size):
    left, top, scale_x, scale_y = transform
    result = boxes.clone()
    result[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / scale_x).clamp(0, size[0])
    result[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / scale_y).clamp(0, size[1])
    return result[(result[:, 2] > result[:, 0]) & (result[:, 3] > result[:, 1])]


@torch.inference_mode()
def annotate(model, image, device="cpu"):
    tensor, transform = letterbox(image)
    prediction, actions = model(tensor[None].to(device))
    boxes = non_max_suppression(prediction[0], conf_thres=0.25, iou_thres=0.7)[0]
    boxes = original_boxes(boxes.cpu(), transform, image.size)
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for x1, y1, x2, y2, score, cls in boxes.tolist():
        draw.rectangle((x1, y1, x2, y2), outline="red", width=2)
        draw.text((x1, y1), f"{int(cls)} {score:.2f}", fill="red")
    return annotated, actions[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "weights", "pair", "output"):
        parser.add_argument(name)
    parser.add_argument("--base", default="yolo11n.yaml")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = RegionalDetector(args.base)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)
    )
    pair = torch.load(args.pair, map_location="cpu", weights_only=True)
    model.controller.pair.load_state_dict(pair["pair"])
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    annotated, actions = annotate(model.to(args.device).eval(), image, args.device)
    annotated.save(args.output)
    print("Restoration actions:", actions)


if __name__ == "__main__":
    main()
