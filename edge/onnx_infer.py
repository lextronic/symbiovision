import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort


def letterbox(im: np.ndarray, new_shape: int = 640, color: Tuple[int, int, int] = (114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    im_resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), color, dtype=np.uint8)
    top = (new_shape - nh) // 2
    left = (new_shape - nw) // 2
    canvas[top : top + nh, left : left + nw] = im_resized
    return canvas, r, left, top


def main() -> None:
    p = argparse.ArgumentParser(description="Minimal ONNXRuntime inference (YOLOv8 export)")
    p.add_argument("--model", required=True, help="Path to YOLOv8 ONNX model")
    p.add_argument("--image", required=True, help="Path to an input image")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(args.model)

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(args.image)

    img, r, pad_x, pad_y = letterbox(img_bgr, new_shape=args.imgsz)
    x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    x = np.expand_dims(x, 0)

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    y = sess.run(None, {inp_name: x})

    # NOTE: Post-processing (NMS) output format depends on your export settings.
    # This script verifies the model runs end-to-end; add NMS for production.
    print("Outputs:")
    for i, out in enumerate(y):
        print(f"- output[{i}]: shape={getattr(out, 'shape', None)} dtype={getattr(out, 'dtype', None)}")


if __name__ == "__main__":
    main()
