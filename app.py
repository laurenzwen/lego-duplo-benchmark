import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from ultralytics import YOLO
import cv2
import numpy as np
import csv
import ctypes

#----------------1. Modelle & Konfiguration laden----------------

def load_resnet(path, num_classes):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

try:
    # YOLO
    model_yolo_sim = YOLO(r"model\model_obj_synthetic\weights\best.pt")
    model_yolo_real = YOLO(r"model\model_obj_realreal3\weights\best.pt")
    model_yolo_hybrid = YOLO(r"model\model_obj_real3\weights\best.pt")

    # ResNet
    with open("labels.json", "r") as f: labels_class = json.load(f)
    with open("labels_color.json", "r") as f: labels_color = json.load(f)
    model_res_class = load_resnet("model49_p.pth", len(labels_class))
    model_res_color = load_resnet("model25_c.pth", len(labels_color))
    print("Alle Modelle geladen.")
except Exception as e:
    print(f"Ladefehler: {e}")

#----------------2. Logik & Transformationen----------------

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

def predict_resnet(image_path):
    img = Image.open(image_path).convert("RGB")
    #Klasse
    img_t_class = transform_class(img).unsqueeze(0)
    #Farbe
    img_t_color = transform_color(img).unsqueeze(0)
    with torch.no_grad():
        out_c = model_res_class(img_t_class)
        out_col = model_res_color(img_t_color)
        p_class = labels_class[torch.max(out_c, 1)[1].item()]
        p_color = labels_color[torch.max(out_col, 1)[1].item()]
    return p_class, p_color

def get_yolo_prediction(model, image_path, conf):
    results = model(source=image_path, conf=conf, verbose=False)
    return Image.fromarray(cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB))

#----------------3. GUI Funktionen----------------

def update_ui_layout(event=None):
    """ Wechselt das Layout je nach Modus-Auswahl """
    if "YOLO" in mode_selection.get():
        resnet_container.pack_forget()
        yolo_container.pack(fill="both", expand=True, padx=10)
    else:
        yolo_container.pack_forget()
        resnet_container.pack(fill="both", expand=True, padx=10)

def process_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png *.jpg *.jpeg")])
    if not file_path: return

    mode = mode_selection.get()
    
    try:
        if "YOLO" in mode:
            conf_val = float(conf_slider.get())
            # 3 Bilder berechnen
            img_s = get_yolo_prediction(model_yolo_sim, file_path, conf_val)
            img_r = get_yolo_prediction(model_yolo_real, file_path, conf_val)
            img_h = get_yolo_prediction(model_yolo_hybrid, file_path, conf_val)
            
            # Anzeigen in den 3 Spalten
            show_img(label_img_sim, img_s, 700)
            show_img(label_img_real, img_r, 700)
            show_img(label_img_hybrid, img_h, 700)
        else:
            # ResNet Klassifikation
            p_class, p_color = predict_resnet(file_path)
            img = Image.open(file_path)
            show_img(resnet_img_label, img, 600)
            
            beschreibung = "Nicht gefunden"
            csv_pfad = "data/duplo_parts_export_nopattern.csv"

            with open(csv_pfad, mode='r', encoding='utf-8') as f:
                # skip_initial_space hilft, aber strip() ist sicherer
                reader = csv.reader(f, delimiter=',')
                
                for row in reader:
                    if len(row) >= 2:
                        # .strip() entfernt Leerzeichen am Anfang und Ende
                        csv_id = row[0].strip()
                        csv_name = row[1].strip()
                        
                        if csv_id == str(p_class).strip():
                            beschreibung = csv_name
                            break

            # --- Anzeige aktualisieren ---
            img = Image.open(file_path)
            show_img(resnet_img_label, img, 900)

            # Hier habe ich die 'beschreibung' in das Label integriert
            resnet_result_label.config(text=f"Klasse: {p_class} ({beschreibung})\n Farbe: {p_color}")

    except Exception as e:
        messagebox.showerror("Fehler", f"Verarbeitung fehlgeschlagen: {e}")

def show_img(widget, pil_img, size):
    pil_img.thumbnail((size, size))
    photo = ImageTk.PhotoImage(pil_img)
    widget.config(image=photo, text="")
    widget.image = photo

#----------------4. GUI Setup----------------
# Verhindert die automatische Skalierung und sorgt für scharfe Schriften/Grafiken
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    # Fallback für ältere Windows-Versionen
    ctypes.windll.user32.SetProcessDPIAware()

root = tk.Tk()
root.title("Duplo Analysis Tool")
root.geometry("1400x900")
root.configure(bg="#f5f5f5")

# Obere Bedienleiste
top_bar = ttk.Frame(root)
top_bar.pack(pady=20, fill="x")

ttk.Label(top_bar, text="Modus:").pack(side="left", padx=10)
mode_selection = ttk.Combobox(top_bar, values=["Objekterkennung (YOLO)", "Klassifikation (ResNet50)"], width=25)
mode_selection.set("Objekterkennung (YOLO)")
mode_selection.pack(side="left", padx=10)
mode_selection.bind("<<ComboboxSelected>>", update_ui_layout)

ttk.Button(top_bar, text="Bild laden", command=process_image).pack(side="left", padx=10)

conf_slider = tk.Scale(top_bar, from_=0.1, to=1.0, resolution=0.05, orient="horizontal", label="YOLO Conf")
conf_slider.set(0.3)
conf_slider.pack(side="left", padx=20)

# --- CONTAINER 1: YOLO (3 Spalten) ---
yolo_container = ttk.Frame(root)

def create_yolo_col(parent, title, color):
    col = ttk.Frame(parent, padding=5)
    col.pack(side="left", expand=True, fill="both")
    
    # Der Header-Balken bleibt farbig
    tk.Label(col, text=title, bg=color, fg="white", font=("Arial", 12, "bold")).pack(fill="x")
    
    # relief="flat" oder einfach weglassen entfernt den Rahmen ("Kasten")
    img_lab = ttk.Label(col, text="Warte...", anchor="center") 
    img_lab.pack(pady=10, expand=True, fill="both")
    
    return img_lab

label_img_sim = create_yolo_col(yolo_container, "Synthetisch Daten", "#e74c3c")
label_img_real = create_yolo_col(yolo_container, "Reale Daten", "#f39c12")
label_img_hybrid = create_yolo_col(yolo_container, "Synthetisch + Reale Daten", "#27ae60")

# --- CONTAINER 2: ResNet (Einzelansicht) ---
resnet_container = ttk.Frame(root)
resnet_header = tk.Label(resnet_container, text="Einzelbild-Klassifikation (ResNet50)", 
                         bg="#34495e", fg="white", font=("Arial", 14, "bold"))
resnet_header.pack(fill="x", pady=5)

# pady=(20, 0) -> 20px oben, 0px unten
# expand=False verhindert, dass das Bild den vertikalen Raum "aufbläht"
resnet_img_label = ttk.Label(resnet_container, text="", relief="solid", anchor="center")
resnet_img_label.pack(pady=(20, 0)) 

# pady=(5, 20) -> Nur 5px Abstand zum Bild oben, 20px Platz nach ganz unten
resnet_result_label = ttk.Label(resnet_container, text="-", font=("Arial", 16, "bold"))
resnet_result_label.pack(pady=(5, 20))

# Initiales Layout setzen
update_ui_layout()

root.mainloop()