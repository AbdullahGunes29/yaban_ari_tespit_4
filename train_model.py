from ultralytics import YOLO

# Önceden eğitilmiş küçük model (CPU için ideal)
model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=120,        # Az veri → daha fazla epoch
    imgsz=640,
    batch=8,           # MacBook Air için güvenli
    patience=25,       # Overfitting olursa erken durur
    workers=4,
    device="cpu",
    name="wasp_honeybee"
)

