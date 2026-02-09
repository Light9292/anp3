import os, base64, webbrowser
from pathlib import Path
DEBUG_DIR = Path(r"C:\Users\scugl\Desktop\anpr_system (1)\risultati\debug_preprocess")
OUTPUT_HTML = DEBUG_DIR / "debug_report_improved.html"
def img_to_base64(img_path):
    try:
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except:
        return None
images_dict = {}
for f in DEBUG_DIR.glob("*.jpg"):
    parts = f.stem.split("_plate")
    if len(parts) == 2:
        base_name = parts[0]
        rest = parts[1].split("_", 1)
        plate_num = rest[0]
        step = rest[1] if len(rest) > 1 else "unknown"
        key = f"{base_name}_plate{plate_num}"
        if key not in images_dict:
            images_dict[key] = {}
        images_dict[key][step] = f
print(f"Trovate {len(images_dict)} targhe")
html = """<!DOCTYPE html><html><head><meta charset="UTF-8"><title>Debug Preprocessing IMPROVED</title><style>body{font-family:Arial;background:#1e1e1e;color:#d4d4d4;padding:20px}.plate{background:#2d2d30;padding:20px;margin-bottom:20px;border-radius:8px;border-left:4px solid #4ec9b0}.title{font-size:18px;color:#4ec9b0;margin-bottom:15px;font-weight:bold}.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:15px}.step{background:#3e3e42;padding:10px;border-radius:6px}.step-label{font-size:12px;color:#9cdcfe;margin-bottom:5px}.step img{width:100%;border-radius:4px}.final{border:2px solid #f48771}</style></head><body><h1> Debug Preprocessing Report - IMPROVED</h1><p style="color:#4ec9b0">Con preprocessing potenziato: CLAHE 5.0, Gamma 0.70, Upscale 8x, Sharpening doppio</p>"""
for plate_key in sorted(images_dict.keys()):
    steps = images_dict[plate_key]
    html += f'<div class="plate"><div class="title">{plate_key}</div><div class="steps">'
    for step_name in sorted(steps.keys()):
        img_path = steps[step_name]
        img_b64 = img_to_base64(img_path)
        if img_b64:
            label = step_name.replace("_", " ").upper()
            extra = " final" if "99" in step_name else ""
            html += f'<div class="step{extra}"><div class="step-label">{label}</div><img src="data:image/jpeg;base64,{img_b64}"></div>'
    html += "</div></div>"
html += "</body></html>"
with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Report salvato: {OUTPUT_HTML}")
webbrowser.open(str(OUTPUT_HTML))
