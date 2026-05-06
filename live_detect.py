from ultralytics import YOLO
import cv2

# Eğitilmiş model (doğru yol)
model = YOLO("/Users/abdullahgunes/Documents/yaban_ari_tespit_4/runs/detect/train/weights/best.pt")

# Kamerayı aç (0 = varsayılan kamera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Kamera açılamadı!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Görüntü alınamadı!")
        break

    # Tahmin yap
    results = model.predict(frame, conf=0.5, verbose=False)

    # Sonuçları frame üzerine çiz
    annotated_frame = results[0].plot()

    # Canlı görüntüyü göster
    cv2.imshow("Yaban Arısı ve Bal Arısı Tespiti", annotated_frame)

    # 'q' tuşu ile çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
