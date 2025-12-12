import argparse
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Export YOLOv8 for edge deployment")
    p.add_argument("--weights", required=True, help="Path to .pt weights")
    p.add_argument("--format", default="onnx", choices=["onnx", "tflite"], help="Export format")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--int8", action="store_true", help="INT8 quantization (TFLite export)")
    args = p.parse_args()

    model = YOLO(args.weights)

    export_kwargs = {"format": args.format, "imgsz": args.imgsz}
    if args.format == "tflite":
        export_kwargs["int8"] = bool(args.int8)

    model.export(**export_kwargs)


if __name__ == "__main__":
    main()
