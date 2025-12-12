import argparse
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Run YOLOv8 inference")
    p.add_argument("--weights", required=True, help="Path to .pt weights")
    p.add_argument("--source", required=True, help="Image/video/folder/webcam index")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None, help="e.g. 'cpu' or '0'")
    args = p.parse_args()

    model = YOLO(args.weights)
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
    )


if __name__ == "__main__":
    main()
