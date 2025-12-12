import argparse
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description="Train YOLOv8 for rice pest/disease detection")
    p.add_argument("--data", required=True, help="Path to YOLO dataset YAML")
    p.add_argument("--model", default="yolov8n.pt", help="Base model or checkpoint")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="rice-yolov8")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
