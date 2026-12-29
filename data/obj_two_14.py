import cv2
import pyvista as pv
import numpy as np
import random
import os

#----------------Einstellungen----------------
IMG_SIZE = 640
#OUTPUT_IMG = "yolo/images/train"
#OUTPUT_LBL = "yolo/labels/train"
OUTPUT_IMG = "test_image"
OUTPUT_LBL = "test_image"
os.makedirs(OUTPUT_IMG, exist_ok=True)
os.makedirs(OUTPUT_LBL, exist_ok=True)

CLASSES = {
    "3011": 0, "40666": 1, "4066a": 2, "4196": 3, "3437": 4,
    "4198": 5, "14721": 6, "44524": 7, "2291": 8, "70676": 9,
    "11344": 10, "2301b": 11, "2302": 12, "98223": 13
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
    "40666": "part_duplo_stl/40666.stl",
    "4066a": "part_duplo_stl/4066a.stl",
    "4196": "part_duplo_stl/4196.stl",
    "3437": "part_duplo_stl/3437.stl",
    "4198": "part_duplo_stl/4198.stl",
    "14721": "part_duplo_stl/14721.stl",
    "44524": "part_duplo_stl/44524.stl",
    "2291": "part_duplo_stl/2291.stl",
    "70676": "part_duplo_stl/70676.stl",
    "11344": "part_duplo_stl/11344.stl",
    "2301b": "part_duplo_stl/2301b.stl",
    "2302": "part_duplo_stl/2302.stl",
    "98223": "part_duplo_stl/98223.stl"
}

#----------------FUNKTIONEN----------------

#Funktion, um 3D-Punkte auf 2D-Bildkoordinaten zu projizieren
def project_points(plotter, points):
    renderer = plotter.renderer
    cam = renderer.GetActiveCamera()
    mat = cam.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), 0, 1) 
    mat = np.array([[mat.GetElement(i, j) for j in range(4)] for i in range(4)]) 

    pts_2d = []
    for p in points:
        v = np.array([*p, 1.0])
        c = mat @ v
        c /= c[3]
        x = (c[0] + 1) * 0.5 * IMG_SIZE
        y = (1 - (c[1] + 1) * 0.5) * IMG_SIZE
        pts_2d.append([x, y])
    return np.array(pts_2d)

#Funktion, um die Bounding Box eines Meshes zu erhalten
def bbox_from_mesh(plotter, mesh):
    bounds = mesh.bounds
    corners = [
        (bounds[0], bounds[2], bounds[4]),
        (bounds[1], bounds[2], bounds[4]),
        (bounds[0], bounds[3], bounds[4]),
        (bounds[1], bounds[3], bounds[4]),
        (bounds[0], bounds[2], bounds[5]),
        (bounds[1], bounds[2], bounds[5]),
        (bounds[0], bounds[3], bounds[5]),
        (bounds[1], bounds[3], bounds[5]),
    ]
    pts = project_points(plotter, corners)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)

    xc = ((x_min + x_max) / 2) / IMG_SIZE
    yc = ((y_min + y_max) / 2) / IMG_SIZE
    w = (x_max - x_min) / IMG_SIZE
    h = (y_max - y_min) / IMG_SIZE

    return xc, yc, w, h

#----------------RENDER----------------
for i in range(1):
    plotter = pv.Plotter(off_screen=True, window_size=[IMG_SIZE, IMG_SIZE])
    background_colors = ["white", "lightgray", "beige", "lavender"]
    plotter.set_background(np.random.choice(background_colors))
    
    meshes = []

    selected_parts = random.sample(list(CLASSES.keys()), 2) #2 verschiedene Stein-Arten auswählen
    
    offsets = [
        (random.uniform(-0.12, -0.05), random.uniform(-0.05, 0.05), 0), #Erster Stein links
        (random.uniform(0.05, 0.12), random.uniform(-0.05, 0.05), 0), #Zweiter Stein rechts
    ]
    
    combined = pv.PolyData()
    
    part_list = [] #Liste der Teile für Radius-Anpassung der Kamera

    #Teile laden, rotieren, positionieren und dann hinzufügen
    for part, offset in zip(selected_parts, offsets):
        path = stl_files[part]
        mesh = pv.read(path)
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
        plotter.add_mesh(mesh, color=random.choice(lego_colors), smooth_shading=True, split_sharp_edges=True)
        meshes.append((part, mesh))
        part_list.append(part)
        
    plotter.remove_all_lights()

    #Key Light (Hauptlicht)
    key_light = pv.Light(
        position=(1.5, 1.5, 2.5),
        focal_point=(0, 0, 0),
        color=(1.0, 1.0, 1.0),
        intensity=0.7
    )

    #Fill Light (Schatten aufhellen)
    fill_light = pv.Light(
        position=(-1.5, -1.0, 2.0),
        focal_point=(0, 0, 0),
        color=(1.0, 1.0, 1.0),
        intensity=0.9
    )

    #Back Light (Kontur)
    back_light = pv.Light(
        position=(0.0, -2.0, 1.5),
        focal_point=(0, 0, 0),
        color=(1.0, 1.0, 1.0),
        intensity=0.25
)

    plotter.add_light(key_light)
    plotter.add_light(fill_light)
    plotter.add_light(back_light)

    #Kamera zufällig um das Objekt positionieren
    radius = np.random.uniform(0.6, 0.8) #Abstand der Kamera zum Ursprung
    if "4268" in part_list or "2296" in part_list:
        radius = np.random.uniform(1.0, 1.2)
    theta = np.random.uniform(0, 2 * np.pi)
    phi = np.random.uniform(0.1, np.pi * 0.5) #Elevation der Kamera

    x = radius * np.cos(theta) * np.sin(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(phi)

    plotter.camera_position = [(x, y, z), (0, 0, 0), (0, 0, 1)] #Kamera auf Ursprung ausrichten

    img_name = f"scene_bw_{i}.png" #Bildname
    lbl_name = f"scene_bw_{i}.txt" #Labelname

    plotter.show(auto_close=False)
    # 1. Bild nur in den Arbeitsspeicher holen (kein Pfad nötig)
    img_rgb = plotter.screenshot(filename=None, return_img=True)

    # 2. Umwandlung (Grau -> 3-Kanal)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray_3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 3. Jetzt erst brauchen wir den Pfad zum Speichern
    cv2.imwrite(os.path.join(OUTPUT_IMG, img_name), gray_3)

    # ----------------LABELS----------------
    with open(os.path.join(OUTPUT_LBL, lbl_name), "w") as f:
        for part, mesh in meshes:
            xc, yc, w, h = bbox_from_mesh(plotter, mesh)
            cls = CLASSES[part]
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    debug_img = gray_3.copy()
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
    cv2.imwrite(f"debug_boxes/check_{i}.png", debug_img)

    plotter.close()

print("Fertig!")
