import cv2
import pyvista as pv
import numpy as np
import random
import os

#----------------Einstellungen----------------
IMG_SIZE = 640
OUTPUT_IMG = "yolo/images/val"
OUTPUT_LBL = "yolo/labels/val"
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

for i in range(200):
    combined = pv.PolyData()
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

    part = random.choice(list(stl_files.keys())) #wähle genau einen Stein
    path = stl_files[part]
    mesh = pv.read(path)
    
    #Steine von unten
    mesh.rotate_x(180, inplace=True)
    
    if part in ["2205", "2206", "2208", "2209", "3519", "4247", "4248", "4252"]:
        mesh.rotate_x(-90, inplace=True)
    elif part in ["10199", "2294", "3118", "4146", "4147", "4257"]:
        mesh.rotate_x(90, inplace=True)
    combined += mesh
    plotter.add_mesh(mesh, color=random.choice(lego_colors), smooth_shading=True, split_sharp_edges=True, specular=0.5, specular_power=15, ambient=0.3, diffuse=0.7)
    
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

    radius_map = {
        "10199": (0.3, 0.35), #mesh.rotate_x(90, inplace=True)
        "11198": (0.15, 0.2),
        "2032": (0.23, 0.3),
        "2156": (0.23, 0.3), 
        "2205": (0.2, 0.25), #mesh.rotate_x(-90, inplace=True) 
        "2206": (0.15, 0.2), #mesh.rotate_x(-90, inplace=True)
        "2207": (0.35, 0.4), #phi = np.random.uniform(0.1, np.pi * 0.6)
        "2208": (0.2, 0.3), #mesh.rotate_x(-90, inplace=True) 
        "2209": (0.22, 0.25), #mesh.rotate_x(-90, inplace=True) 
        "2210": (0.35, 0.4), #phi = np.random.uniform(0.1, np.pi * 0.6) 
        "2214": (0.18, 0.25), 
        "2291": (0.31, 0.35), 
        "2294": (0.2, 0.25), #mesh.rotate_x(90, inplace=True)
        "2296": (0.85, 0.9), 
        "2297": (0.15, 0.2), 
        "2298": (0.1, 0.15), 
        "2300": (0.2, 0.25), 
        "2312": (0.23, 0.3), 
        "2332": (0.2, 0.24), #phi = np.random.uniform(0.1, np.pi * 0.6)
        "250": (0.22, 0.23), #phi = np.random.uniform(0.1, np.pi * 0.55)
        "27395": (0.22, 0.25), #phi = np.random.uniform(0.1, np.pi * 0.6)
        "2756": (0.1, 0.15), 
        "3011": (0.13, 0.16), 
        "31000": (0.15, 0.25), 
        "3118": (0.15, 0.2), #mesh.rotate_x(90, inplace=True)
        "3437": (0.1, 0.15), 
        "3519": (0.16, 0.25), #mesh.rotate_x(-90, inplace=True)
        "3664": (0.13, 0.16), 
        "3808": (0.14, 0.16), 
        "4121": (0.14, 0.16), 
        "4145": (0.15, 0.2), #phi = np.random.uniform(0.1, np.pi * 0.6)
        "4146": (0.1, 0.12), #mesh.rotate_x(90, inplace=True)
        "4147": (0.1, 0.11), #mesh.rotate_x(90, inplace=True)
        "4196": (0.41, 0.45), 
        "4197": (0.22, 0.23), 
        "4198": (0.22, 0.23), 
        "4199": (0.24, 0.26), 
        "4247": (0.12, 0.17), #mesh.rotate_x(-90, inplace=True)
        "4248": (0.12, 0.17), #mesh.rotate_x(-90, inplace=True)
        "4252": (0.13, 0.17), #mesh.rotate_x(-90, inplace=True)
        "4253": (0.2, 0.24), #phi = np.random.uniform(0.1, np.pi * 0.6)
        "4257": (0.1, 0.15), #mesh.rotate_x(90, inplace=True)
        "4258": (0.22, 0.23), 
        "4268": (0.93, 1.0), 
        "4375": (0.13, 0.16), 
        "4537": (0.22, 0.23), 
        "4538": (0.15, 0.17), 
        "6377": (0.3, 0.35), 
        "92094": (0.22, 0.25), #phi = np.random.uniform(0.1, np.pi * 0.6)
        "40666": (0.15, 0.2),
        "4066": (0.15, 0.2),
        "14721": (0.2, 0.25),
        "44524": (0.35, 0.45),
        "70676": (0.15, 0.2),
        "11344": (0.15, 0.2),
        "2301": (0.15, 0.2),
        "2302": (0.13, 0.18),
        "98223": (0.13, 0.18),
    }

    if part in radius_map:
        #1. Wähle basierend auf 50% Wahrscheinlichkeit einen der beiden Startwerte
        low_start = radius_map[part][0] if np.random.rand() < 0.5 else radius_map[part][1]
                
        #2. Erzeuge den Radius
        radius = np.random.uniform(low_start, low_start + 0.1)
        
    #Kamera zufällig um das Objekt positionieren
    theta = np.random.uniform(0, 2 * np.pi)
    #phi = np.random.uniform(np.pi * 0.25, np.pi * 0.75)
    phi = np.random.uniform(0.1, np.pi * 0.55)

    x = radius * np.cos(theta) * np.sin(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(phi)

    center = plotter.mesh.center #Kamera immer auf den Stein gerichtet, Stein im Mittelpunkt
    plotter.camera_position = [(x, y, z), center, (0, 0, 1)]

    img_name = f"scene_so_{i}.png" #Bildname
    lbl_name = f"scene_so_{i}.txt" #Labelname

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
    
    # ---------------- LABELS ----------------
    with open(os.path.join(OUTPUT_LBL, lbl_name), "w") as f:
        xc, yc, w, h = bbox_from_mesh(plotter, mesh)
        cls = CLASSES[part]
        f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    plotter.close()

print("Fertig!")