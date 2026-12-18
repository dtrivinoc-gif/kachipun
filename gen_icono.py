import sys, os
from PIL import Image

logo, res = sys.argv[1], sys.argv[2]
img = Image.open(logo).convert("RGBA")
w, h = img.size
l = min(w, h)
x0, y0 = (w - l) // 2, (h - l) // 2
img = img.crop((x0, y0, x0 + l, y0 + l))

tamanos = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
for carpeta, px in tamanos.items():
    d = os.path.join(res, "mipmap-" + carpeta)
    os.makedirs(d, exist_ok=True)
    img.resize((px, px), Image.LANCZOS).save(os.path.join(d, "ic_launcher.png"))
print("Iconos generados")
