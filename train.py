from ultralytics import YOLO

def main():
    # Load lightweight pretrained YOLOv8 nano
    model = YOLO("yolov8n.pt")

    # Train model
    print("[INFO] Starting YOLOv8 training...")
    model.train(
        data="data.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        name="agri_leaf_model"
    )

    # Export to ONNX for fast inference
    print("[INFO] Exporting best model to ONNX format...")
    trained_model = YOLO("runs/detect/agri_leaf_model/weights/best.pt")
    trained_model.export(format="onnx")
    print("[SUCCESS] Training & Export complete! Weights saved at runs/detect/agri_leaf_model/weights/best.pt")

if __name__ == "__main__":
    main()