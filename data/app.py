import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights
from PIL import Image, ImageTk
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO
import cv2
import numpy as np

#----------------1. Modelle & Labels laden----------------

#Klassifikations-Modelle (ResNet)
with open("labels.json", "r") as f:
    labels_class = json.load(f)

with open("labels_color.json", "r") as f:
    labels_color = json.load(f)

weights_resnet = ResNet50_Weights.IMAGENET1K_V1

#Modell für Steintyp
model_class = models.resnet50(weights=weights_resnet)
model_class.fc = nn.Linear(model_class.fc.in_features, len(labels_class))
model_class.load_state_dict(torch.load("model49_p.pth", map_location="cpu"))
model_class.eval()

#Modell für Farbe
model_color = models.resnet50(weights=weights_resnet)
model_color.fc = nn.Linear(model_color.fc.in_features, len(labels_color))
model_color.load_state_dict(torch.load("model25_c.pth", map_location="cpu"))
model_color.eval()

#Objekterkennungs-Modell (YOLO)
try:
    model_yolo = YOLO(r"model\model_obj_24s\weights\best.pt")
except Exception as e:
    print(f"YOLO Modell konnte nicht geladen werden: {e}")

#----------------2. Transformationen----------------

#Transformationen für ResNet50 Modelle für Typ
transform_class = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

#Transformationen für ResNet50 Modelle für Farbe
transform_color = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.GaussianBlur(kernel_size=15, sigma=(5.0, 10.0)),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

#----------------3.Funktionen----------------

def predict_resnet(image_path):
    """
    Führt Klassifikation für Typ und Farbe aus
    """
    
    img = Image.open(image_path).convert("RGB")
    
    # Klasse
    img_t_class = transform_class(img).unsqueeze(0)
    # Farbe
    img_t_color = transform_color(img).unsqueeze(0)

    with torch.no_grad():
        out_class = model_class(img_t_class)
        out_color = model_color(img_t_color)
        
        pred_class = labels_class[torch.max(out_class, 1)[1].item()]
        pred_color = labels_color[torch.max(out_color, 1)[1].item()]
        
    return pred_class, pred_color

def predict_yolo(image_path):
    """
    Führt Objekterkennung aus
    """
    
    conf_value = float(conf_slider.get())
    results = model_yolo(source=image_path, conf=conf_value)

    
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            label = model_yolo.names[class_id]
            conf = float(box.conf[0])
            result_label_class.config(text=f"Klasse: {label}")
            result_label_color.config(text=f"Confidence: {conf}")

    #Annotiertes Bild abrufen
    annotated_img = results[0].plot() #
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB) 
    return Image.fromarray(annotated_img_rgb)

#----------------4. GUI Funktionen----------------

def process_image():
    """ 
    Öffnet Datei, führt Vorhersage durch und zeigt Ergebnis an
    """
    
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg")]) #Bilddatei auswählen
    if not file_path:
        return

    #Modus auswählen
    mode = mode_selection.get()
    try:
        if mode == "Klassifikation (ResNet50)":
            #ResNet50
            res_class, res_color = predict_resnet(file_path)
            
            #Bild für Anzeige laden
            img = Image.open(file_path)
            img.thumbnail((500, 500))
            
            #Labels updaten
            result_label_class.config(text=f"Klasse: {res_class}")
            result_label_color.config(text=f"Farbe: {res_color}")
            
        else:
            #YOLOv8
            annotated_pil_img = predict_yolo(file_path)
            annotated_pil_img.thumbnail((700, 700))
            img = annotated_pil_img

        #Bild anzeigen
        photo = ImageTk.PhotoImage(img)
        image_label.config(image=photo, text="")
        image_label.image = photo

    except Exception as e:
        messagebox.showerror("Fehler", f"Fehler bei der Verarbeitung: {str(e)}")

#----------------5. GUI----------------

#Hauptfenster
root = tk.Tk()
root.title("Duplo Tool")
root.geometry("8000x1200")
root.resizable(True, True)

#Stil
style = ttk.Style()
style.theme_use("default")

#Titel
title = ttk.Label(root, text="Duplo-Tool", font=("Segoe UI", 18, "bold"))
title.pack(pady=15)

#Modus-Auswahl
selection_frame = ttk.Frame(root)
selection_frame.pack(pady=5)

#Modus-Auswahl
ttk.Label(selection_frame, text="Modus wählen: ").pack(side="left")
mode_selection = ttk.Combobox(selection_frame, values=["Klassifikation (ResNet50)", "Objekterkennung (YOLO)"], width=30)
mode_selection.set("Klassifikation (ResNet50)")
mode_selection.pack(side="left")

#Hauptbereich mit Bildanzeige und Vorhersage-Button
main_frame = ttk.Frame(root, padding=20)
main_frame.pack(fill="both", expand=True)

#Bildanzeige
image_label = ttk.Label(main_frame, text="Kein Bild ausgewählt", anchor="center", relief="solid", width=50)
image_label.pack(pady=10)

#Vorhersage-Button
btn = ttk.Button(main_frame, text="Bild auswählen", command=process_image)
btn.pack(pady=15)

#Einstellungsbereich
settings_frame = ttk.LabelFrame(root, text="Einstellungen", padding=10)
settings_frame.pack(pady=10, padx=20, fill="x")

#Confidence Slider im Einstellungsbereich
ttk.Label(settings_frame, text="YOLO Conf:").grid(row=1, column=0, padx=5, sticky="w")
conf_slider = tk.Scale(settings_frame, from_=0.1, to=1.0, resolution=0.1, orient="horizontal", length=200)
conf_slider.set(0.3) # Standardwert
conf_slider.grid(row=1, column=1, padx=5, pady=5)

#Vorhersahege
result_frame = ttk.Frame(main_frame)
result_frame.pack(pady=10)
result_label_class = ttk.Label(result_frame, text="", font=("Segoe UI", 12))
result_label_class.pack(pady=5)
result_label_color = ttk.Label(result_frame, text="", font=("Segoe UI", 12))
result_label_color.pack(pady=5)

root.mainloop()