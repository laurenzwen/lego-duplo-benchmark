from ultralytics import YOLO
import torch.multiprocessing as mp

def main():
    model = YOLO("yolo11s.pt") #Vortrainiertes YOLOv8s-Modell laden

    model.train(
        data="yolo/data.yaml",
        epochs=30, #Anzahl der Trainingsdurchläufe
        imgsz=640, #Bildgröße
        batch=16, #Batch-Größe
        
        #hsv_h=0.0,            #Farbe (Hue) ignorieren
        #hsv_s=0.0,            #Sättigung auf 0 -> Trainiert effektiv in Graustufen!
        #hsv_v=0.4,           #Helligkeits-Variationen (wie ColorJitter)
        #degrees=10.0,        #Rotation (wie transforms.RandomRotation)
        #translate=0.1,       #Verschieben
        #scale=0.2,           #Zoom (wie RandomResizedCrop)
        #shear=0.5,           #Verzerren (hilft bei Perspektive)
        #perspective=0.001,   #Leicht schräge Ansichten simulieren
        #multi_scale=True,      #Multiskalen-Training (hilft bei Objekten unterschiedlicher Größe)
        #flipud=0.5,          #Oben/Unten spiegeln (Steine können so liegen)
        #fliplr=0.5,          #Links/Rechts spiegeln
        #mosaic=1.0,          #Setzt Bilder zusammen (hilft enorm bei mehreren Objekten)
        
        device=0, #GPU verwenden  
        workers=2, #Anzahl der Datenladeprozesse
        patience=20, #Frühes Stoppen nach 20 Epochen ohne Verbesserung
        project="model",
        name="model_obj_synthetic",
    )

if __name__ == "__main__":
    mp.freeze_support()
    main()