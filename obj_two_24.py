import cv2
import pyvista as pv
import numpy as np
import random
import os

#----------------Einstellungen----------------
IMG_SIZE = 640
OUTPUT_IMG = "yolo/images/val"
OUTPUT_LBL = "yolo/labels/val"
#OUTPUT_IMG = "test_image"
#OUTPUT_LBL = "test_image"
os.makedirs(OUTPUT_IMG, exist_ok=True)
os.makedirs(OUTPUT_LBL, exist_ok=True)

CLASSES = {
    "3011": 0, "250": 1, "4066": 2, "4196": 3, "3437": 4,
    "4198": 5, "14721": 6, "4197": 7, "2291": 8, "70676": 9,
    "11344": 10, "2301": 11, "2302": 12, "98223": 13, "2300": 14,
    "2332": 15, "2214": 16, "4145": 17, "4199": 18, "6377": 19,
    "11198": 20, "27395": 21, "2312": 22, "2156": 23  
}

lego_colors = [
    (0.00, 0.33, 0.75),  # Blue
    (0.29, 0.62, 0.29),  # Bright Green
    (0.97, 0.73, 0.24),  # Bright Light Orange
    (0.35, 0.22, 0.15),  # Brown
    (0.04, 0.20, 0.39),  # Dark Blue
    (0.42, 0.43, 0.41),  # Dark Bluish Gray
    (0.66, 0.33, 0.00),  # Dark Orange
    (0.93, 0.33, 0.20),  # Dark Salmon
    (0.14, 0.47, 0.25),  # Green
    (0.98, 0.90, 0.59),  # Light Yellow
    (0.35, 0.58, 0.86),  # Medium Blue
    (1.00, 0.54, 0.09),  # Orange
    (0.79, 0.10, 0.04),  # Red
    (0.89, 0.80, 0.62),  # Tan
    (0.90, 0.89, 0.85),  # Very Light Gray
    (0.26, 0.33, 0.64),  # Violet
    (1.00, 1.00, 1.00),  # White
    (0.95, 0.80, 0.22),  # Yellow
    (0.73, 0.91, 0.04),  # Lime
    (0.02, 0.07, 0.11),  # Black
    (0.43, 0.43, 0.36),  # Dark Gray
    (0.21, 0.68, 0.75),  # Medium Azure
    (0.67, 0.49, 0.33),  # Medium Nougat
    (0.99, 0.59, 0.72),  # Pink
]

stl_files = {
    "3011": "part_duplo_stl/3011.stl",
    "250": "part_duplo_stl/250.stl",
    "4066": "part_duplo_stl/4066a.stl",
    "4196": "part_duplo_stl/4196.stl",
    "3437": "part_duplo_stl/3437.stl",
    "4198": "part_duplo_stl/4198.stl",
    "14721": "part_duplo_stl/14721.stl",
    "4197": "part_duplo_stl/4197.stl",
    "2291": "part_duplo_stl/2291.stl",
    "70676": "part_duplo_stl/70676.stl",
    "11344": "part_duplo_stl/11344.stl",
    "2301": "part_duplo_stl/2301b.stl",
    "2302": "part_duplo_stl/2302.stl",
    "98223": "part_duplo_stl/98223.stl",
    "2300": "part_duplo_stl/2300.stl",
    "2332": "part_duplo_stl/2332.stl",
    "2214": "part_duplo_stl/2214.stl",
    "4145": "part_duplo_stl/4145.stl",
    "4199": "part_duplo_stl/4199.stl",
    "6377": "part_duplo_stl/6377.stl",
    "11198": "part_duplo_stl/11198.stl",
    "27395": "part_duplo_stl/27395.stl",
    "2312": "part_duplo_stl/2312.stl",
    "2156": "part_duplo_stl/2156.stl"
}

BG_FOLDER = "background" 

# Liste aller Bilddateien im Ordner erstellen
bg_images = [os.path.join(BG_FOLDER, f) for f in os.listdir(BG_FOLDER) 
             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

#----------------FUNKTIONEN----------------

#Funktion, um 3D-Punkte auf 2D-Bildkoordinaten zu projizieren
def project_points_vectorized(plotter, points):
    """Projiziert alle Punkte gleichzeitig (viel schneller)."""
    renderer = plotter.renderer
    cam = renderer.GetActiveCamera()
    # Matrix berechnen
    mat = cam.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), 0, 1)
    mat = np.array([[mat.GetElement(i, j) for j in range(4)] for i in range(4)])

    # Punkte in homogene Koordinaten umwandeln (x, y, z, 1)
    pts_hom = np.hstack([points, np.ones((len(points), 1))])
    
    # Projektion
    pts_2d = pts_hom @ mat.T
    pts_2d /= pts_2d[:, 3][:, np.newaxis] # Division durch w-Komponente

    # Umrechnung in Pixelkoordinaten
    x = (pts_2d[:, 0] + 1) * 0.5 * IMG_SIZE
    y = (1 - (pts_2d[:, 1] + 1) * 0.5) * IMG_SIZE
    
    return np.stack([x, y], axis=1)

#Funktion, um die Bounding Box eines Meshes zu erhalten
def bbox_from_mesh(plotter, mesh):
    """Nutzt alle Vertices des Steins für eine perfekte Box."""
    pts = project_points_vectorized(plotter, mesh.points)
    
    # Nur Punkte nehmen, die innerhalb des Bildes liegen könnten (Clip)
    x_min, y_min = np.min(pts, axis=0)
    x_max, y_max = np.max(pts, axis=0)

    # YOLO Normalisierung
    xc = ((x_min + x_max) / 2) / IMG_SIZE
    yc = ((y_min + y_max) / 2) / IMG_SIZE
    w = (x_max - x_min) / IMG_SIZE
    h = (y_max - y_min) / IMG_SIZE

    return xc, yc, w, h

#----------------RENDER----------------
for i in range(2): #Anzahl der Bilder
    plotter = pv.Plotter(off_screen=True, window_size=[IMG_SIZE, IMG_SIZE])
    
    plotter.enable_shadows()
    
    if bg_images:
        # Zufälliges Bild aus der Liste wählen
        random_bg = random.choice(bg_images)
        
        # Als Hintergrundbild setzen
        # as_global=True sorgt dafür, dass das Bild fest im Hintergrund bleibt
        plotter.add_background_image(random_bg, as_global=True)
    else:
        # Fallback, falls der Ordner leer ist
        background_colors = ["white", "lightgray", "beige", "lavender"]
        plotter.set_background(np.random.choice(background_colors))
    
    meshes = []

    selected_parts = random.sample(list(CLASSES.keys()), 2) #2 verschiedene Stein-Arten auswählen
    
    """offsets = [
        (random.uniform(-0.12, -0.05), random.uniform(-0.05, 0.05), 0), #Erster Stein links
        (random.uniform(0.05, 0.12), random.uniform(-0.05, 0.05), 0), #Zweiter Stein rechts
    ]"""
    
    offsets = [
        # Linker Bereich: näher an 0 ran
        (random.uniform(-0.09, -0.03), random.uniform(-0.04, 0.04), 0), 
        # Rechter Bereich: näher an 0 ran
        (random.uniform(0.03, 0.09), random.uniform(-0.04, 0.04), 0),
    ]
    
    combined = pv.PolyData()
    
    part_list = [] #Liste der Teile für Radius-Anpassung der Kamera

    #Teile laden, rotieren, positionieren und dann hinzufügen
    for part, offset in zip(selected_parts, offsets):
        path = stl_files[part]
        mesh = pv.read(path)
        
        #Steine von unten
        #mesh.rotate_x(180, inplace=True)
        
        if part in ["2205", "2206", "2208", "2209", "3519", "4247", "4248", "4252"]:
            mesh.rotate_x(-90, inplace=True)
        elif part in ["10199", "2294", "3118", "4146", "4147", "4257"]:
            mesh.rotate_x(90, inplace=True)
        combined += mesh
        mesh.rotate_z(random.uniform(0, 360), inplace=True)
        if part in ["4268", "2296"]:
            mesh.translate((random.uniform(-0.12, -0.05), random.uniform(-0.05, 0.05), -0.2), inplace=True)
        else:
            mesh.translate(offset, inplace=True)
        plotter.add_mesh(mesh, color=random.choice(lego_colors), smooth_shading=True, split_sharp_edges=True, specular=0.5, specular_power=15, ambient=0.3, diffuse=0.7)
        meshes.append((part, mesh))
        part_list.append(part)
        
    plotter.remove_all_lights()

    #Key Light (Hauptlicht)
    key_light = pv.Light(
        position=(1.5, 1.5, 2.5),
        focal_point=(0, 0, 0),
        color=(1.0, 0.95, 0.8),
        intensity=random.uniform(0.4, 0.9)
    )

    #Fill Light (Schatten aufhellen)
    fill_light = pv.Light(
        position=(-1.5, -1.0, 2.0),
        focal_point=(0, 0, 0),
        color=(1.0, 1.0, 1.0),
        intensity=random.uniform(0.6, 1.2)
    )

    #Back Light (Kontur)
    back_light = pv.Light(
        position=(0.0, -2.0, 1.5),
        focal_point=(0, 0, 0),
        color=(1.0, 1.0, 1.0),
        intensity=random.uniform(0.20, 0.3)
)

    plotter.add_light(key_light)
    plotter.add_light(fill_light)
    plotter.add_light(back_light)

    #Kamera zufällig um das Objekt positionieren
    """radius = np.random.uniform(0.6, 0.8) #Abstand der Kamera zum Ursprung
    if "4268" in part_list or "2296" in part_list:
        radius = np.random.uniform(1.0, 1.2)
    theta = np.random.uniform(0, 2 * np.pi)
    phi = np.random.uniform(0.1, np.pi * 0.5) #Elevation der Kamera

    x = radius * np.cos(theta) * np.sin(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(phi)

    plotter.camera_position = [(x, y, z), (0, 0, 0), (0, 0, 1)] #Kamera auf Ursprung ausrichten"""

    # 1. Kamera auf eine schöne schräge Sicht einstellen
    plotter.view_isometric() 

    # 2. Kamera exakt auf die Objekte im Bild zurücksetzen 
    # (Ohne Parameter, das passt die Sicht perfekt an die Steine an)
    plotter.reset_camera()

    # 3. Den "Padding"-Effekt über den Zoom steuern
    # Ein Wert < 1.0 zoomt heraus (erzeugt Rand), > 1.0 zoomt hinein.
    # 0.8 oder 0.9 ist ideal für YOLO-Training.
    plotter.camera.zoom(1.0) #Hier kannst du mit 0.8 oder 0.9 experimentieren, um mehr Rand zu erzeugen

    # 4. (Optional) Zufällige Rotation für mehr Vielfalt im Training
    # Das dreht die Kamera leicht um das Objekt, nachdem sie zentriert wurde.
    plotter.camera.azimuth += random.uniform(-20, 20)
    plotter.camera.elevation += random.uniform(-10, 10)
    
    img_name = f"bild{i}.png" #Bildname
    lbl_name = f"bild{i}.txt" #Labelname

    plotter.show(auto_close=False)
    # 1. Bild nur in den Arbeitsspeicher holen (kein Pfad nötig)
    img_rgb = plotter.screenshot(filename=None, return_img=True)
    # 1. Konvertierung zu BGR für OpenCV (Standard)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # ---------------- PUNKT 2: FARBIGE REAL-DEGRADATION ----------------

    # A. Color Jitter (Helligkeit, Kontrast, Sättigung)
    # Wir wechseln kurz zu HSV, um die Sättigung und Farbe natürlich zu verändern
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= random.uniform(0.7, 1.3) # Sättigung variieren
    hsv[:, :, 2] *= random.uniform(0.8, 1.2) # Helligkeit variieren
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # B. Monochromes Rauschen (Kein "Farbrauschen/Blaustich")
    # Wir berechnen EINE Rausch-Matrix und addieren sie auf alle drei Kanäle.
    # Das verhindert, dass bunte Pixel entstehen (sieht viel realer aus).
    # 1. Rausch-Intensität festlegen
    noise_intensity = random.uniform(1, 7)
    noise_1ch = np.random.normal(0, noise_intensity, (IMG_SIZE, IMG_SIZE)).astype(np.int16)
    noise_3ch = cv2.merge([noise_1ch, noise_1ch, noise_1ch])
    img_bgr = cv2.add(img_bgr.astype(np.int16), noise_3ch)
    img_bgr = np.clip(img_bgr, 0, 255).astype(np.uint8)

    # C. Fokus & Unschärfe
    if random.random() > 0.7:
        k = random.choice([3, 5])
        img_bgr = cv2.GaussianBlur(img_bgr, (k, k), 0)

    # D. JPEG-Kompression (simuliert den Handy-Sensor-Look)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(70, 90)]
    _, encimg = cv2.imencode('.jpg', img_bgr, encode_param)
    img_final = cv2.imdecode(encimg, 1)

    # ------------------------------------------------------------------

    # Speichern
    cv2.imwrite(os.path.join(OUTPUT_IMG, img_name), img_final)

    # ----------------LABELS----------------
    with open(os.path.join(OUTPUT_LBL, lbl_name), "w") as f:
        for part, mesh in meshes:
            xc, yc, w, h = bbox_from_mesh(plotter, mesh)
            cls = CLASSES[part]
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
    
    """debug_img = gray_3.copy()
    for part, mesh in meshes:
        xc, yc, w, h = bbox_from_mesh(plotter, mesh)
        
        # Zurückrechnen auf Pixel
        x1 = int((xc - w/2) * IMG_SIZE)
        y1 = int((yc - h/2) * IMG_SIZE)
        x2 = int((xc + w/2) * IMG_SIZE)
        y2 = int((yc + h/2) * IMG_SIZE)
        
        # Grünes Rechteck zeichnen
        cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(debug_img, part, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Speichere das Testbild in einen extra Ordner
    os.makedirs("debug_boxes", exist_ok=True)
    cv2.imwrite(f"debug_boxes/check_{i}.png", debug_img)"""
    
    plotter.close()

print("Fertig!")
