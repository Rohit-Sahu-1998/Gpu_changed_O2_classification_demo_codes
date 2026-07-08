"""
classify_and_highlight.py
=========================
Main entry point for the Keyword Classification & Highlighting pipeline.

Usage:
    python classify_and_highlight.py --input <pdf_or_image_or_folder> [options]

Examples:
    # Process a single PDF with default keywords.txt
    python classify_and_highlight.py --input "report.pdf"

    # Process all PDFs in current directory
    python classify_and_highlight.py --input .

    # Use a custom keyword file and output folder
    python classify_and_highlight.py --input "scan.pdf" --keywords my_keywords.txt --output results/

    # Process a standalone image
    python classify_and_highlight.py --input "page.png"

    # Skip PDF highlighting (Excel only)
    python classify_and_highlight.py --input "report.pdf" --no-highlight
"""

import os
import sys
import glob
import argparse
import logging
import shutil
import tempfile

# Set up proper UTF-8 encoding for Windows console
if sys.platform.startswith('win'):
    import io
    # Reconfigure stdout to handle UTF-8
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass

def safe_print(text, encoding='utf-8', errors='replace'):
    """
    Safely print text with Unicode characters on Windows terminals.
    Falls back to replacing problematic characters if encoding fails.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        # Handle encoding issues by converting to safe representation
        if isinstance(text, str):
            # Replace problematic Unicode characters with safe alternatives
            safe_text = text.encode('ascii', errors='replace').decode('ascii')
            try:
                print(safe_text)
            except UnicodeEncodeError:
                # Final fallback: write directly to stdout buffer
                try:
                    sys.stdout.buffer.write((safe_text + '\n').encode('utf-8'))
                    sys.stdout.buffer.flush()
                except:
                    # Last resort: strip all non-ASCII characters
                    ascii_only = ''.join(c if ord(c) < 128 else '?' for c in text)
                    print(ascii_only)
        else:
            print(str(text))
import cv2
import numpy as np
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any

# Suppress noisy PaddleOCR logs
logging.getLogger("ppocr").setLevel(logging.ERROR)

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None
    print("[WARN] PaddleOCR not available. OCR/classification features will be unavailable.")

# ──────────────────────────────────────────────────────────────────────────────
# Tesseract Configuration
# ──────────────────────────────────────────────────────────────────────────────
import pytesseract
from PIL import Image, ImageOps

# Configure Tesseract from env var first, then common absolute paths, then PATH lookup.
def _resolve_tesseract_cmd() -> str:
    candidates = []

    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        candidates.append(env_cmd)

    env_home = os.environ.get("TESSERACT_HOME")
    if env_home:
        candidates.extend([
            os.path.join(env_home, "tesseract"),
            os.path.join(env_home, "tesseract.exe"),
        ])

    # GPU/server path shared by user
    candidates.extend([
        "/home/rohit.sahu/Qwen_model/cpt_codes/O2_classification/O2_classification/Tesseract-OCR/tesseract",
        "/home/rohit.sahu/Qwen_model/cpt_codes/O2_classification/O2_classification/Tesseract-OCR/tesseract.exe",
        "C:\\Program Files\\Tesseract-OCR\\tesseract.exe",
    ])

    on_path = shutil.which("tesseract")
    if on_path:
        candidates.append(on_path)

    for c in candidates:
        if not c:
            continue

        # If user passed a directory, resolve to binary inside it.
        if os.path.isdir(c):
            dir_candidates = [os.path.join(c, "tesseract"), os.path.join(c, "tesseract.exe")]
            for dc in dir_candidates:
                if os.path.isfile(dc):
                    return dc
            continue

        if os.path.isfile(c):
            return c

    return ""


_tesseract_cmd = _resolve_tesseract_cmd()
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
    print(f"[INFO] Using Tesseract: {_tesseract_cmd}")
else:
    print("[WARN] Tesseract executable not found. OSD orientation step may be skipped.")
# ──────────────────────────────────────────────────────────────────────────────
# Supported extensions
# ──────────────────────────────────────────────────────────────────────────────
PDF_EXTS   = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


# ──────────────────────────────────────────────────────────────────────────────
# OCR helper
# ──────────────────────────────────────────────────────────────────────────────
def _get_paddle_rotation_vote(image_path: str) -> int:
    """
    Uses PaddleOCR's angle classifier to vote on image orientation.
    Returns 0, 90, 180, or 270.
    """
    try:
        if PaddleOCR is None:
            return 0
        # Initialize a lightweight OCR solely for angle classification
        # We use det=True, rec=False, cls=True to get boxes and their angles.
        angle_detector = PaddleOCR(use_angle_cls=True, show_log=False, rec=False)
        result = angle_detector.ocr(image_path, cls=True)
        
        if not result or not result[0]:
            return 0
            
        angles = []
        for line in result[0]:
            # result structure: [ [ [bbox], [cls_label, cls_conf] ] ]
            # cls_label is '0' or '180'
            bbox, (cls_label, cls_conf) = line
            if cls_conf > 0.6:
                angles.append(int(cls_label))
                
        if not angles:
            # Check for orientation based on bbox aspect ratio
            # This is a heuristic: if most words are vertical, it might be 90/270
            return 0
            
        # Common angle (0 or 180)
        most_common_angle = Counter(angles).most_common(1)[0][0]
        return most_common_angle
    except Exception as e:
        print(f"    [PADDLE-VOTE] Failed: {e}")
        return 0

def _get_hough_rotation_hint(image_path: str) -> int:
    """
    Uses Hough Lines to detect if an image is likely landscape but stored as portrait (90 deg).
    Very useful for tables/forms with lines but little text.
    Returns 0 or 90.
    """
    try:
        img = cv2.imread(image_path)
        if img is None: return 0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
        
        if lines is None: return 0
        
        h_lines = 0
        v_lines = 0
        for line in lines:
            coords = line[0] if np.ndim(line) > 1 else line
            if len(coords) < 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in coords[:4]]
            if abs(x1 - x2) > abs(y1 - y2) * 5: # horizontal-ish
                h_lines += 1
            elif abs(y1 - y2) > abs(x1 - x2) * 5: # vertical-ish
                v_lines += 1
        
        h, w = gray.shape
        # If image is portrait but contains mostly horizontal lines, it's likely correct.
        # If image is portrait but contains mostly vertical lines, it might be rotated 90 deg.
        if h > w and v_lines > h_lines * 2:
            return 90
        return 0
    except Exception as e:
        print(f"    [HOUGH] Failed: {e}")
        return 0


def _get_best_rotation_by_ocr_confidence(image_path: str) -> Dict[str, Any]:
    """
    Try 0/90/180/270 and score each orientation by OCR readability.
    Returns a dictionary with best angle and score diagnostics.
    """
    try:
        if PaddleOCR is None:
            return {
                "best_angle": 0,
                "best_score": 0.0,
                "base_score": 0.0,
                "scores": {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0},
                "counts": {0: 0, 90: 0, 180: 0, 270: 0},
            }
        img = Image.open(image_path).convert("RGB")
        trial_ocr = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            ocr_version="PP-OCRv4",
            use_gpu=True,
            show_log=False,
            det_db_thresh=0.2,
            det_db_box_thresh=0.4,
            det_db_unclip_ratio=2.0,
        )

        best_angle = 0
        best_score = -1.0
        scores = {}
        counts = {}

        for angle in [0, 90, 180, 270]:
            # Keep same rotation direction convention used elsewhere: rotate(-angle)
            rotated = img.rotate(-angle, expand=True)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                temp_path = tf.name
            try:
                rotated.save(temp_path)
                result = trial_ocr.ocr(temp_path, cls=True)
                lines = result[0] if result and result[0] else []
                counts[angle] = len(lines)
                if not lines:
                    scores[angle] = 0.0
                    continue

                confs = [float(line[1][1]) for line in lines if line and line[1]]
                avg_conf = (sum(confs) / len(confs)) if confs else 0.0

                # Emphasize readable text quantity first, confidence second.
                score = (len(lines) * 100.0) + avg_conf
                scores[angle] = score

                if score > best_score:
                    best_score = score
                    best_angle = angle
            finally:
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

        base_score = scores.get(0, 0.0)
        return {
            "best_angle": best_angle,
            "best_score": best_score,
            "base_score": base_score,
            "scores": scores,
            "counts": counts,
        }
    except Exception as e:
        print(f"    [OCR-ROTATE] Failed: {e}")
        return {
            "best_angle": 0,
            "best_score": 0.0,
            "base_score": 0.0,
            "scores": {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0},
            "counts": {0: 0, 90: 0, 180: 0, 270: 0},
        }

def _crop_white_borders(
    image: Image.Image,
    threshold: int = 245,
    margin: int = 8,
) -> Image.Image:
    """
    Trim near-white page borders after rotation so content fills the page better.
    """
    try:
        gray = image.convert("L")
        arr = np.array(gray)
        mask = arr < threshold
        if not np.any(mask):
            return image

        ys, xs = np.where(mask)
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()

        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(image.width - 1, x2 + margin)
        y2 = min(image.height - 1, y2 + margin)
        return image.crop((x1, y1, x2 + 1, y2 + 1))
    except Exception:
        return image


def detect_and_correct_orientation(
    image_path: str,
    save_path: str = None,
    force_rotate_degrees: int = None,
    auto_crop: bool = True,
) -> str:
    """
    Detects orientation and writes an upright image.
    Returns the saved image path.
        Uses a cascade plus final validation:
            Tesseract OSD -> PaddleOCR voting -> Hough hint -> OCR score validator.

    If save_path is None, image_path is updated in-place.
    """
    try:
        img = Image.open(image_path)
        img_prep = ImageOps.exif_transpose(img).convert('L')
        target_path = save_path or image_path

        # If caller knows the exact correction (e.g., PDF page rotation metadata),
        # apply it directly for deterministic behavior.
        if force_rotate_degrees is not None:
            forced = int(force_rotate_degrees) % 360
            corrected_forced = ImageOps.exif_transpose(img)
            if forced != 0:
                corrected_forced = corrected_forced.rotate(forced, expand=True)
            if auto_crop:
                corrected_forced = _crop_white_borders(corrected_forced)
            corrected_forced.save(target_path)
            print(f"    [ORIENT] Applying forced rotation {forced}°")
            return target_path

        candidate_angle = 0
        candidate_source = "NONE"
        osd_conf = 0.0
        paddle_angle = 0
        hough_angle = 0
        
        # 1. Tesseract OSD
        try:
            osd = pytesseract.image_to_osd(img_prep, output_type=pytesseract.Output.DICT)
            rotate_angle = osd["rotate"]
            confidence = osd["orientation_conf"]
            
            if confidence > 10.0:
                osd_conf = float(confidence)
                candidate_angle = int(rotate_angle) % 360
                candidate_source = "OSD"
                print(f"    [OSD] Candidate rotation: {candidate_angle}° (Conf: {confidence:.1f})")
        except Exception:
            pass # Fall through to secondary methods
        
        # 2. PaddleOCR Angle Voting (secondary, mostly 0/180)
        paddle_angle = _get_paddle_rotation_vote(image_path)

        # 3. Hough hint (tertiary, mostly 90)
        hough_angle = _get_hough_rotation_hint(image_path)

        # 4. OCR confidence sweep (final validator)
        ocr_eval = _get_best_rotation_by_ocr_confidence(image_path)
        ocr_angle = int(ocr_eval.get("best_angle", 0))
        base_score = float(ocr_eval.get("base_score", 0.0))
        best_score = float(ocr_eval.get("best_score", 0.0))
        counts = ocr_eval.get("counts", {})
        base_count = int(counts.get(0, 0))
        best_count = int(counts.get(ocr_angle, 0))
        ocr_strong = (
            ocr_angle != 0
            and best_count >= max(5, base_count + 3)
            and best_score > max(base_score * 1.15, base_score + 25.0)
        )

        print(
            f"    [ORIENT-DBG] OSD={candidate_angle}({osd_conf:.1f}) "
            f"PADDLE={paddle_angle} HOUGH={hough_angle} "
            f"OCRbest={ocr_angle} count={best_count}/{base_count} "
            f"score={best_score:.1f}/{base_score:.1f}"
        )

        # Conservative policy: rotate only with strong and consistent evidence.
        if candidate_source == "OSD":
            if candidate_angle == 0:
                # OSD confidently says upright -> keep as-is.
                pass
            elif osd_conf >= 35.0:
                # High-confidence OSD is trusted unless OCR strongly contradicts.
                ocr_contradicts = (ocr_strong and ocr_angle not in (0, candidate_angle))
                if not ocr_contradicts:
                    pass
                else:
                    print(
                        f"    [ORIENT] OSD {candidate_angle}° contradicted by OCR {ocr_angle}°; keeping as-is"
                    )
                    candidate_angle = 0
                    candidate_source = "NONE"
            else:
                # Low-confidence OSD: require OCR agreement before rotating.
                if (ocr_strong and ocr_angle == candidate_angle) or osd_conf >= 18.0:
                    pass
                else:
                    print(
                        f"    [ORIENT] OSD confidence low ({osd_conf:.1f}) without OCR agreement; keeping as-is"
                    )
                    candidate_angle = 0
                    candidate_source = "NONE"
        else:
            # No OSD candidate: prefer agreement, but allow very strong OCR-only evidence.
            heuristic_agrees = (paddle_angle == ocr_angle and ocr_angle != 0) or (hough_angle == ocr_angle and ocr_angle != 0)
            ocr_very_strong = (
                ocr_angle != 0
                and best_count >= max(8, base_count + 5)
                and best_score > max(base_score * 1.30, base_score + 60.0)
            )

            if ocr_strong and heuristic_agrees:
                candidate_angle = ocr_angle
                candidate_source = "OCR+HEURISTIC"
            elif ocr_very_strong:
                candidate_angle = ocr_angle
                candidate_source = "OCR-ONLY"
            else:
                candidate_angle = 0
                candidate_source = "NONE"

        # As a final fallback when OSD gave no usable clue, allow strong direct heuristic.
        if candidate_angle == 0 and candidate_source == "NONE":
            if paddle_angle != 0 and paddle_angle == hough_angle:
                candidate_angle = paddle_angle
                candidate_source = "PADDLE+HOUGH"

        if candidate_angle != 0:
            print(f"    [ORIENT] Applying {candidate_angle}° from {candidate_source}")
            # Tesseract OSD rotate value is directly the correction to apply.
            if candidate_source == "OSD":
                corrected_img = img.rotate(candidate_angle, expand=True)
            else:
                corrected_img = img.rotate(-candidate_angle, expand=True)
            if auto_crop:
                corrected_img = _crop_white_borders(corrected_img)
            corrected_img.save(target_path)
        else:
            print("    [ORIENT] Keeping as-is (0°)")
            corrected_img = ImageOps.exif_transpose(img)
            if auto_crop:
                corrected_img = _crop_white_borders(corrected_img)
            corrected_img.save(target_path)

        return target_path
            
    except Exception as e:
        print(f"    [ERROR] Orientation correction failed: {e}")
        return image_path


def _split_line_into_words(line_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Split a line-level OCR result into individual word-level results.
    Each word gets a proportionally estimated bounding box based on
    character length within the line.
    """
    text = line_result.get("text", "").strip()
    if not text:
        return []

    words = text.split()
    if len(words) <= 1:
        return [line_result]

    x1 = line_result["x1"]
    y1 = line_result["y1"]
    x2 = line_result["x2"]
    y2 = line_result["y2"]
    total_width = x2 - x1

    total_chars = sum(len(w) for w in words) + len(words) - 1
    if total_chars <= 0:
        return [line_result]

    word_results = []
    current_x = x1
    for i, word in enumerate(words):
        word_char_len = len(word) + (1 if i < len(words) - 1 else 0)
        word_width = int(total_width * word_char_len / total_chars)

        word_result = line_result.copy()
        word_result["text"] = word
        word_result["x1"] = current_x
        word_result["y1"] = y1
        word_result["x2"] = min(current_x + word_width, x2)
        word_result["y2"] = y2
        
        # Propagate normalized coordinates if present
        if "norm_w" in line_result:
            # Ratio of this word's width to the total line width
            w_ratio = word_width / total_width
            # Ratio of this word's offset to the total line width
            offset_ratio = (current_x - x1) / total_width
            
            word_result["norm_x"] = round(line_result["norm_x"] + offset_ratio * line_result["norm_w"], 6)
            word_result["norm_w"] = round(w_ratio * line_result["norm_w"], 6)

        word_results.append(word_result)
        current_x = current_x + word_width

    return word_results

def run_ocr_on_images(
    image_paths: List[str],
    document_name: str,
    page_idx: int,
    dpi: int = 300,
) -> List[Dict[str, Any]]:
    """
    Run PaddleOCR on a list of images and return result dicts with normalized coordinates.
    """
    if PaddleOCR is None:
        raise RuntimeError("PaddleOCR is not available in this environment")

    ocr_engine = PaddleOCR(
        use_angle_cls=True,
        lang="en",
        ocr_version="PP-OCRv4",
        use_gpu=True,
        show_log=False,
        det_db_thresh=0.2,
        det_db_box_thresh=0.4,
        det_db_unclip_ratio=2.0
    )

    all_results = []

    for i, img_path in enumerate(image_paths):
        current_page = page_idx + i
        filename = os.path.basename(img_path)
        print(f"  OCR on {filename} (PaddleOCR server model) ...")

        try:
            # Get image dimensions for normalization
            with Image.open(img_path) as img:
                img_w, img_h = img.size

            result = ocr_engine.ocr(img_path, cls=True)

            if not result or not result[0]:
                print(f"    [INFO] No text detected in {filename}")
                continue

            for line in result[0]:
                bbox, (text, conf) = line
                text = text.strip()
                if not text or conf < 0.05:
                    continue

                xs = [pt[0] for pt in bbox]
                ys = [pt[1] for pt in bbox]
                x1, y1 = int(min(xs)), int(min(ys))
                x2, y2 = int(max(xs)), int(max(ys))

                # Normalize to 0.0 - 1.0 range
                norm_x = round(x1 / img_w, 6)
                norm_y = round(y1 / img_h, 6)
                norm_w = round((x2 - x1) / img_w, 6)
                norm_h = round((y2 - y1) / img_h, 6)

                line_result = {
                    "document":     document_name,
                    "source_image": filename,
                    "page":         current_page,
                    "text":         text,
                    "confidence":   round(conf, 4),
                    "x1": x1, "y1": y1,
                    "x2": x2, "y2": y2,
                    "norm_x": norm_x, "norm_y": norm_y,
                    "norm_w": norm_w, "norm_h": norm_h
                }

                # Split line-level result into word-level results
                word_results = _split_line_into_words(line_result)
                all_results.extend(word_results)

        except Exception as e:
            print(f"    [ERROR] OCR failed on {filename}: {e}")
            continue

    return all_results


# ──────────────────────────────────────────────────────────────────────────────
# Per-file pipeline
# ──────────────────────────────────────────────────────────────────────────────
def is_page_native_text(page: Any, min_chars: int = 50) -> bool:
    """
    Returns True if the specific PyMuPDF page contains enough selectable text
    to process natively.
    """
    try:
        text = page.get_text()
        return len(text.strip()) >= min_chars
    except Exception:
        return False


def extract_native_page_words(
    page: Any,
    page_idx: int,
    document_name: str,
    pdf_stem: str,
    dpi: int = 300,
) -> List[Dict[str, Any]]:
    """
    Extract words from a single native-text PDF page with exact bounding boxes.
    """
    scale = dpi / 72.0   # PDF points -> image pixels
    results = []
    
    # get_text("words") returns (x0,y0,x1,y1,word,block_no,line_no,word_no)
    words = page.get_text("words")
    img_filename = f"{pdf_stem}_page_{page_idx:03d}.png"

    for w in words:
        x0, y0, x1, y1, word_text = w[0], w[1], w[2], w[3], w[4]
        if not word_text.strip():
            continue
        results.append({
            "document":     document_name,
            "source_image": img_filename,
            "page":         page_idx,
            "text":         word_text.strip(),
            "confidence":   1.0,           # native extraction is exact
            "x1": int(x0 * scale),
            "y1": int(y0 * scale),
            "x2": int(x1 * scale),
            "y2": int(y1 * scale),
        })

    return results


def images_to_pdf(image_paths: List[str], output_pdf_path: str) -> None:
    """
    Stitch a list of image files (in order) into a single PDF.
    Every image becomes one page. Uses PyMuPDF — no extra dependency needed.
    """
    import fitz
    out_doc = fitz.open()
    for img_path in image_paths:
        img_doc = fitz.open(img_path)
        pdf_bytes = img_doc.convert_to_pdf()
        img_pdf = fitz.open("pdf", pdf_bytes)
        out_doc.insert_pdf(img_pdf)
        img_doc.close()
        img_pdf.close()
    out_doc.save(output_pdf_path, garbage=4, deflate=True)
    out_doc.close()
    print(f"  [OK] PDF assembled from {len(image_paths)} page(s) -> {output_pdf_path}")


def process_pdf(
    pdf_path: str,
    keywords: List[str],
    output_folder: str,
    dpi: int,
    do_highlight: bool,
    all_matches: List[Dict[str, Any]],
):
    """
    Image-first PDF pipeline — for every page:
      1. Render page  -> PNG
      2. Detect & correct rotation  (overwrites the PNG in-place)
      3. OCR on the upright image
      4. Classify keywords
      5. If matches: highlight the PNG -> save to highlighted_images/<doc>/
         If no matches: use the clean rendered PNG as-is
    After all pages:
      6. Stitch ALL page PNGs (highlighted or plain) into one output PDF
         so every page is always present in the correct order.
    """
    import fitz
    from keyword_classifier import classify_ocr_results
    from image_highlighter import highlight_image

    doc_name = Path(pdf_path).stem
    print(f"\n{'='*60}")
    print(f"[PDF] {os.path.basename(pdf_path)}")
    print(f"{'='*60}")

    doc = fitz.open(pdf_path)
    pdf_matches = []

    # Zoom for rendering pages to images
    zoom   = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    # Folder for per-page rendered PNGs
    image_folder = os.path.join(output_folder, "page_images", doc_name)
    os.makedirs(image_folder, exist_ok=True)

    # Folder for highlighted (or plain) page PNGs that go into the final PDF
    hi_img_folder = os.path.join(output_folder, "highlighted_images", doc_name)
    os.makedirs(hi_img_folder, exist_ok=True)

    # Ordered list of page images to stitch into the final PDF
    final_page_images: List[str] = []

    for page_idx, page in enumerate(doc, start=1):
        print(f"  Page {page_idx}/{doc.page_count}:")

        # ── Step 1: Render page to PNG ──────────────────────────────────────
        img_path = os.path.join(image_folder, f"{doc_name}_page_{page_idx:03d}.png")
        pix = page.get_pixmap(matrix=matrix)
        pix.save(img_path)
        print(f"    [1] Rendered -> {os.path.basename(img_path)}")

        # ── Step 2: Detect & correct rotation ──────────────────────────────
        use_native = is_page_native_text(page)
        # Mixed-source PDFs in this pipeline behave differently by metadata angle:
        #  - 90/270 pages are often still sideways after render and need correction.
        #  - 180 pages are typically already upright after render; forcing 180 flips them.
        # Use a conservative hint policy based on observed behavior.
        page_rotation_hint = None
        if int(page.rotation) % 360 in (90, 270):
            page_rotation_hint = (360 - int(page.rotation)) % 360

        # Always run orientation detection
        print(f"    [2] Checking orientation for better keyword detection...")
        detect_and_correct_orientation(
            img_path,
            force_rotate_degrees=page_rotation_hint,
            auto_crop=True,
        )

        # ── Step 3: OCR ────────────────────────────────────────────────────
        """if use_native:
            print(f"    [3] Extracting native words")
            page_results = extract_native_page_words(
                page, page_idx, doc_name, doc_name, dpi
            )
        else:"""
        print(f"    [3] Running PaddleOCR on corrected image")
        page_results = run_ocr_on_images(
                [img_path], document_name=doc_name, page_idx=page_idx, dpi=dpi
        )

        # ── Step 4: Classify keywords ───────────────────────────────────────
        matches = classify_ocr_results(page_results, keywords)
        print(f"    [4] Keyword matches: {len(matches)}")

        # ── Step 5: Highlight image or keep clean page ──────────────────────
        fname = os.path.basename(img_path)
        hi_path = os.path.join(hi_img_folder, fname.replace(".", "_highlighted."))

        if do_highlight and matches:
            pdf_matches.extend(matches)
            highlight_image(
                image_path=img_path,
                matches=matches,
                output_path=hi_path,
                keywords=keywords,
            )
            final_page_images.append(hi_path)
            print(f"    [5] Highlighted -> {os.path.basename(hi_path)}")
        else:
            # No keyword matches (or highlighting disabled): use the clean image.
            if matches:
                pdf_matches.extend(matches)
            final_page_images.append(img_path)
            print(f"    [5] No matches — clean page included as-is")

    doc.close()

# ── Step 6: Stitch ALL page images into one PDF ─────────────────────────
    if do_highlight:
        highlighted_pdf = os.path.join(output_folder, f"{doc_name}_highlighted.pdf")
        images_to_pdf(final_page_images, highlighted_pdf)

    if pdf_matches:
        all_matches.extend(pdf_matches)


def process_image(
    image_path: str,
    keywords: List[str],
    output_folder: str,
    all_matches: List[Dict[str, Any]],
):
    """Run OCR on a standalone image → classify → highlight."""
    from keyword_classifier import classify_ocr_results
    from image_highlighter import highlight_image

    doc_name = Path(image_path).stem
    print(f"\n{'='*60}")
    print(f"[IMG] {os.path.basename(image_path)}")
    print(f"{'='*60}")

    # 1. Orientation Correction
    oriented_dir = os.path.join(output_folder, "oriented_images")
    os.makedirs(oriented_dir, exist_ok=True)
    oriented_path = os.path.join(
        oriented_dir,
        f"{Path(image_path).stem}_oriented{Path(image_path).suffix}"
    )
    oriented_path = detect_and_correct_orientation(image_path, save_path=oriented_path)
    print(f"  [OK] Saved oriented image: {oriented_path}")

    # 2. OCR
    ocr_results = run_ocr_on_images([oriented_path], document_name=doc_name, page_idx=1)
    print(f"  [OK] OCR extracted {len(ocr_results)} text tokens")

    # Classify
    matches = classify_ocr_results(ocr_results, keywords)
    print(f"  [OK] Found {len(matches)} keyword matches")

    if matches:
        all_matches.extend(matches)

        # Highlight image
        hi_path = os.path.join(
            output_folder,
            Path(image_path).stem + "_highlighted" + Path(image_path).suffix,
        )
        highlight_image(
            image_path=oriented_path,
            matches=matches,
            output_path=hi_path,
            keywords=keywords,
        )


def process_pdf_orientation_only(
    pdf_path: str,
    output_folder: str,
    dpi: int,
):
    """
    Orientation-only PDF pipeline:
      1. Render each page to image
      2. Correct orientation page-by-page
      3. Stitch corrected images into one oriented PDF
    """
    import fitz

    doc_name = Path(pdf_path).stem
    print(f"\n{'='*60}")
    print(f"[PDF-ORIENT] {os.path.basename(pdf_path)}")
    print(f"{'='*60}")

    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    image_folder = os.path.join(output_folder, "orientation_only_pages", doc_name)
    os.makedirs(image_folder, exist_ok=True)

    final_page_images: List[str] = []

    for page_idx, page in enumerate(doc, start=1):
        print(f"  Page {page_idx}/{doc.page_count}:")
        img_path = os.path.join(image_folder, f"{doc_name}_page_{page_idx:03d}.png")
        pix = page.get_pixmap(matrix=matrix)
        pix.save(img_path)

        # Per-page conservative metadata hint policy.
        page_rotation_hint = None
        if int(page.rotation) % 360 in (90, 270):
            page_rotation_hint = (360 - int(page.rotation)) % 360

        detect_and_correct_orientation(
            img_path,
            force_rotate_degrees=page_rotation_hint,
            auto_crop=True,
        )
        final_page_images.append(img_path)

    doc.close()

    oriented_pdf = os.path.join(output_folder, f"{doc_name}_oriented.pdf")
    images_to_pdf(final_page_images, oriented_pdf)
    print(f"  [OK] Oriented PDF: {oriented_pdf}")


def process_image_orientation_only(
    image_path: str,
    output_folder: str,
):
    """Orientation-only image processing."""
    print(f"\n{'='*60}")
    print(f"[IMG-ORIENT] {os.path.basename(image_path)}")
    print(f"{'='*60}")

    oriented_dir = os.path.join(output_folder, "orientation_only_images")
    os.makedirs(oriented_dir, exist_ok=True)
    oriented_path = os.path.join(
        oriented_dir,
        f"{Path(image_path).stem}_oriented{Path(image_path).suffix}",
    )
    detect_and_correct_orientation(image_path, save_path=oriented_path)
    print(f"  [OK] Oriented image: {oriented_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────────────
def run_pipeline(args):
    orientation_only = bool(getattr(args, "orientation_only", False))
    keywords: List[str] = []

    if not orientation_only:
        from keyword_classifier import load_keywords
        from excel_reporter import save_classification_excel

        # ── Load keywords ──────────────────────────────────────────────────
        keywords = load_keywords(args.keywords)
        if not keywords:
            print("[ERROR] No keywords loaded. Please add keywords to keywords.txt")
            sys.exit(1)

        safe_print(f"\nKeywords to match: {keywords}\n")
    else:
        print("\n[INFO] Running in orientation-only mode (no OCR/highlighting/reports).\n")

    # ── Resolve input files ────────────────────────────────────────────────
    input_path = os.path.abspath(args.input)
    pdf_files:   List[str] = []
    image_files: List[str] = []

    if os.path.isfile(input_path):
        ext = Path(input_path).suffix.lower()
        if ext in PDF_EXTS:
            pdf_files.append(input_path)
        elif ext in IMAGE_EXTS:
            image_files.append(input_path)
        else:
            print(f"[ERROR] Unsupported file type: {ext}")
            sys.exit(1)

    elif os.path.isdir(input_path):
        for ext in PDF_EXTS:
            pdf_files.extend(glob.glob(os.path.join(input_path, f"*{ext}")))
        for ext in IMAGE_EXTS:
            image_files.extend(glob.glob(os.path.join(input_path, f"*{ext}")))

    else:
        print(f"[ERROR] Input path does not exist: {input_path}")
        sys.exit(1)

    total = len(pdf_files) + len(image_files)
    if total == 0:
        print("[ERROR] No PDF or image files found at the given input path.")
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF(s) and {len(image_files)} image(s) to process.\n")

    # ── Prepare output folder ──────────────────────────────────────────────
    output_folder = os.path.abspath(args.output)
    os.makedirs(output_folder, exist_ok=True)

    # ── Process files ──────────────────────────────────────────────────────
    all_matches: List[Dict[str, Any]] = []
    processed_documents: List[str] = []

    for pdf in pdf_files:
        processed_documents.append(Path(pdf).stem)
        try:
            if orientation_only:
                process_pdf_orientation_only(
                    pdf_path=pdf,
                    output_folder=output_folder,
                    dpi=args.dpi,
                )
            else:
                process_pdf(
                    pdf_path=pdf,
                    keywords=keywords,
                    output_folder=output_folder,
                    dpi=args.dpi,
                    do_highlight=not args.no_highlight,
                    all_matches=all_matches,
                )
        except Exception as e:
            print(f"  [ERROR] processing {pdf}: {e}")
            import traceback; traceback.print_exc()

    for img in image_files:
        processed_documents.append(Path(img).stem)
        try:
            if orientation_only:
                process_image_orientation_only(
                    image_path=img,
                    output_folder=output_folder,
                )
            else:
                process_image(
                    image_path=img,
                    keywords=keywords,
                    output_folder=output_folder,
                    all_matches=all_matches,
                )
        except Exception as e:
            print(f"  [ERROR] processing {img}: {e}")
            import traceback; traceback.print_exc()

    if orientation_only:
        print(f"\n[DONE] Orientation-only processing complete. Output folder: {output_folder}")
        return

    # ── Save Excel report ──────────────────────────────────────────────────
    excel_path = os.path.join(output_folder, "classification_results.xlsx")
    if all_matches:
        save_classification_excel(all_matches, excel_path)
        print(f"\n[OK] Excel report: {excel_path}")
    else:
        print("\n[WARN] No keyword matches found across all files. Excel not generated.")

    # ── Save JSON report ───────────────────────────────────────────────────
    from json_reporter import save_classification_json
    json_path = os.path.join(output_folder, "classification_results.json")
    save_classification_json(all_matches, json_path, document_names=processed_documents)

    # ── Save Consolidated Summary Excel ────────────────────────────────────
    try:
        from generate_summary_excel import generate_summary
        generate_summary(output_folder)
        print(f"\n[OK] Consolidated summary generated.")
    except Exception as e:
        print(f"\n[ERROR] Failed to generate consolidated summary: {e}")

    print(f"\n[DONE] Pipeline complete. Output folder: {output_folder}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Keyword Classification & Highlighting Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--input", "-i",
        default=".",
        help="Path to a PDF, image file, or folder to scan (default: current directory)",
    )
    p.add_argument(
        "--keywords", "-k",
        default="keywords.txt",
        help="Path to keywords file (default: keywords.txt)",
    )
    p.add_argument(
        "--output", "-o",
        default="output",
        help="Output folder for highlighted files and Excel (default: output/)",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI used when rendering PDF pages to images (default: 300)",
    )
    p.add_argument(
        "--no-highlight",
        action="store_true",
        default=False,
        help="Skip generating highlighted PDFs/images (Excel report only)",
    )
    p.add_argument(
        "--orientation-only",
        action="store_true",
        default=False,
        help="Only run page/image orientation correction and save oriented outputs",
    )
    return p


if __name__ == "__main__":
    # Set environment variables for proper UTF-8 handling on Windows
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    if sys.platform.startswith('win'):
        os.environ['PYTHONUTF8'] = '1'
    
    parser = build_parser()
    args = parser.parse_args()
    run_pipeline(args)
