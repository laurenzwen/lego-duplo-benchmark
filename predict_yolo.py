from ultralytics import YOLO
import cv2

#Modell laden
model = YOLO(r"model\model_obj_4\weights\best.pt")

#Prediction
results = model(
    source=r"test_image\e5.jpg",
    conf=0.3 #Konfidenzschwelle
)

for result in results:
    boxes = result.boxes
    for box in boxes:
        class_id = int(box.cls[0]) #Klassen-ID extrahieren
        label = model.names[class_id] #Klassenname abrufen
        confidence = float(box.conf[0]) #Konfidenz extrahieren
        coords = box.xyxy[0].tolist() #Koordinaten extrahieren

        print(f"Objekt: {label} | Konfidenz: {confidence:.2f} | Koordinaten: {coords}")

annotated_img = results[0].plot() #Annotiertes Bild abrufen
cv2.imshow("YOLO Prediction", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
