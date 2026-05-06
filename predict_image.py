from ultralytics import YOLO
import cv2
import os

# Model yolu
model = YOLO("/Users/abdullahgunes/Documents/yaban_ari_tespit_4/runs/detect/train/weights/best.pt")

# Giriş ve çıkış klasörleri
image_dir = "/Users/abdullahgunes/Documents/yaban_ari_tespit_4/deneme"
output_dir = "/Users/abdullahgunes/Documents/yaban_ari_tespit_4/predicted_images"

# Çıkış klasörü yoksa oluştur
os.makedirs(output_dir, exist_ok=True)

# Tahmin
results = model.predict(
    source=image_dir,
    conf=0.5,
    verbose=False
)

# Sonuçları işle
for i, r in enumerate(results):
    annotated = r.plot()

    # Orijinal dosya adını al
    image_name = os.path.basename(r.path)

    # Kaydedilecek yol
    save_path = os.path.join(output_dir, image_name)

    # Kaydet
    cv2.imwrite(save_path, annotated)

    # İstersen ekranda göster
    cv2.imshow("Tahmin Sonucu", annotated)
    cv2.waitKey(2000)  # 0.5 sn göster

cv2.destroyAllWindows()
