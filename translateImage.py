import cv2
import pytesseract
from googletrans import Translator

pytesseract.pytesseract.tesseract_cmd = '/opt/homebrew/bin/tesseract'

# ------------------------------
# Configuration
# ------------------------------
# Path to Tesseract executable (if needed)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

input_image_path = "input.jpg"
output_image_path = "translated_output.jpg"

source_lang = "spa"  # Spanish
source_lang2 = "es"
target_lang = "eng"  # English
target_lang2 = "en"

# ------------------------------
# Load and preprocess image
# ------------------------------
img = cv2.imread(input_image_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.medianBlur(gray, 3)

# ------------------------------
# OCR with Tesseract (line-level)
# ------------------------------

data = pytesseract.image_to_data(gray, lang=source_lang, output_type=pytesseract.Output.DICT)
translator = Translator()

lines = {}
# Group words by line number
for i in range(len(data['text'])):
    text = data['text'][i].strip()
    if text == "":
        continue
    line_num = data['line_num'][i]
    if line_num not in lines:
        lines[line_num] = {"words": [], "coords": []}
    lines[line_num]["words"].append(text)
    lines[line_num]["coords"].append((data['left'][i], data['top'][i], data['width'][i], data['height'][i]))

# Translate and overlay each line
for line in lines.values():
    line_text = " ".join(line["words"])
    translated_text = translator.translate(line_text, src=source_lang2, dest=target_lang2).text

    # Get bounding box for the whole line
    x_vals = [c[0] for c in line["coords"]]
    y_vals = [c[1] for c in line["coords"]]
    w_vals = [c[2] for c in line["coords"]]
    h_vals = [c[3] for c in line["coords"]]

    x = min(x_vals)
    y = min(y_vals)
    w = max(x_vals[i] + w_vals[i] for i in range(len(w_vals))) - x
    h = max(y_vals[i] + h_vals[i] for i in range(len(h_vals))) - y

    # Optional: draw white background rectangle for readability
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), -1)

    # Overlay translated text
    font_scale = h / 30
    thickness = max(1, int(font_scale * 2))
    cv2.putText(img, translated_text, (x, y + h - 5), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

# ------------------------------
# Save and display result
# ------------------------------
cv2.imwrite(output_image_path, img)
