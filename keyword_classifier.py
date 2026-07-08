"""
Keyword Classifier Module
Loads keywords from a text file and matches them against OCR-extracted text.
"""

import os
import re
from typing import List, Dict, Any
import Levenshtein


def load_keywords(keywords_path: str) -> List[str]:
    """
    Load keywords from a text file (one keyword per line).
    Lines starting with '#' are treated as comments and ignored.

    Args:
        keywords_path: Path to the keywords text file

    Returns:
        List of keyword strings (stripped, non-empty)
    """
    if not os.path.exists(keywords_path):
        raise FileNotFoundError(f"Keywords file not found: {keywords_path}")

    keywords = []
    with open(keywords_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                keywords.append(line)

    print(f"[OK] Loaded {len(keywords)} keywords from: {keywords_path}")
    return keywords


def _get_classification(keyword: str) -> str:
    """
    Returns the classification for a matched keyword.
    As per user request, all keyword matches are classified as "O2".
    """
    return "O2"


def _fuzzy_match(keyword: str, text: str, threshold: int = 2) -> bool:
    """
    Custom fuzzy matching logic to handle common OCR errors.
    - Ignores case.
    - Allows for a certain number of character mismatches (substitutions,
      insertions, or deletions). A simple Levenshtein distance.
    """
    # Don't fuzzy match short words where it's unreliable
    if len(keyword) < 4:
        return False
        
    # Calculate Levenshtein distance
    distance = Levenshtein.distance(keyword.lower(), text.lower())
    
    # Allow more errors for longer words
    max_errors = 1 if len(keyword) < 8 else threshold
    
    return distance <= max_errors


def _combine_matches_for_phrase(phrase_matches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Combines multiple word matches into a single representative match for the phrase.
    - Bounding box is the union of all word boxes.
    - Text is the joined text of all words.
    - Confidence is the average confidence.
    """
    if not phrase_matches:
        return {}

    # Take metadata from the first match
    combined = phrase_matches[0].copy()

    # Combine text and calculate average confidence
    combined["matched_text"] = " ".join(m["text"] for m in phrase_matches)
    combined["confidence"] = round(sum(m["confidence"] for m in phrase_matches) / len(phrase_matches), 4)

    # Create a bounding box that encloses all words in the phrase
    min_x1 = min(m["x1"] for m in phrase_matches)
    min_y1 = min(m["y1"] for m in phrase_matches)
    max_x2 = max(m["x2"] for m in phrase_matches)
    max_y2 = max(m["y2"] for m in phrase_matches)
    
    combined.update({"x1": min_x1, "y1": min_y1, "x2": max_x2, "y2": max_y2})
    
    # Also combine normalized coordinates if present
    if "norm_x" in phrase_matches[0]:
        min_norm_x = min(m["norm_x"] for m in phrase_matches)
        min_norm_y = min(m["norm_y"] for m in phrase_matches)
        max_norm_right = max(m["norm_x"] + m["norm_w"] for m in phrase_matches)
        max_norm_bottom = max(m["norm_y"] + m["norm_h"] for m in phrase_matches)
        
        combined.update({
            "norm_x": round(min_norm_x, 6),
            "norm_y": round(min_norm_y, 6),
            "norm_w": round(max_norm_right - min_norm_x, 6),
            "norm_h": round(max_norm_bottom - min_norm_y, 6)
        })
    
    return combined


def classify_ocr_results(
    ocr_results: List[Dict[str, Any]],
    keywords: List[str],
    debug: bool = True,
) -> List[Dict[str, Any]]:
    """
    Match OCR word results against a list of keywords and return matches.
    
    Since we now use word-level OCR, each OCR result already represents a single word
    with precise bounding boxes. We just need to check if any word matches our keywords.

    Returns:
        List of match dicts -- one per keyword occurrence, with precise boundaries.
    """
    matches = []
    
    # Separate single-word and multi-word keywords
    single_word_keywords = [k for k in keywords if " " not in k]
    multi_word_keywords = [k for k in keywords if " " in k]

    # --- Process single-word keywords (existing logic) ---
    for result in ocr_results:
        text = result.get("text", "").strip()
        if not text:
            continue

        for keyword in single_word_keywords:
            # Exact, fuzzy, or partial match logic
            if re.fullmatch(re.escape(keyword), text, re.IGNORECASE) or \
               _fuzzy_match(keyword, text) or \
               (keyword.lower() in text.lower() and len(keyword) >= 3):
                
                match = result.copy()
                match["keyword"] = keyword
                match["classification"] = _get_classification(keyword)
                match["matched_text"] = text
                # Determine match type for clarity
                if re.fullmatch(re.escape(keyword), text, re.IGNORECASE):
                    match["match_type"] = "exact"
                elif _fuzzy_match(keyword, text):
                    match["match_type"] = "fuzzy"
                else:
                    match["match_type"] = "partial"
                
                matches.append(match)
                break # Move to next OCR word once a keyword is matched

    # --- Process multi-word keywords ---
    if multi_word_keywords:
        num_ocr_words = len(ocr_results)
        for keyword in multi_word_keywords:
            phrase_words = keyword.split()
            num_phrase_words = len(phrase_words)

            # Slide a window across the ocr_results
            for i in range(num_ocr_words - num_phrase_words + 1):
                phrase_matches = []
                is_match = True
                for j in range(num_phrase_words):
                    ocr_word_text = ocr_results[i + j].get("text", "").strip()
                    phrase_word = phrase_words[j]

                    # Check for exact or fuzzy match for each word in the phrase
                    if not (re.fullmatch(re.escape(phrase_word), ocr_word_text, re.IGNORECASE) or \
                            _fuzzy_match(phrase_word, ocr_word_text)):
                        is_match = False
                        break
                    
                    phrase_matches.append(ocr_results[i + j])

                if is_match:
                    # Combine the matched words into a single record
                    combined_match = _combine_matches_for_phrase(phrase_matches)
                    combined_match["keyword"] = keyword
                    combined_match["classification"] = _get_classification(keyword)
                    combined_match["match_type"] = "phrase"
                    matches.append(combined_match)

    if debug:
        print(f"  [DEBUG] Checking {len(ocr_results)} OCR words against {len(keywords)} keywords...")
        all_words = [r.get("text", "").strip() for r in ocr_results if r.get("text", "").strip()]
        print(f"  [DEBUG] Sample OCR words: {all_words[:20]}")
        high_conf_words = [(r["text"], r["confidence"]) for r in ocr_results if r.get("confidence", 0) > 0.5]
        print(f"  [DEBUG] High confidence words (>50%): {high_conf_words[:15]}")

    return matches


def group_matches_by_document(
    matches: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Group a flat list of matches into:
        { document_name: { keyword: { pages: [...], matches: [...] } } }

    Useful for building the summary Excel sheet.
    """
    grouped: Dict[str, Dict[str, Any]] = {}

    for match in matches:
        doc = match.get("document", "unknown")
        kw = match.get("keyword", "unknown")
        page = match.get("page", 0)

        if doc not in grouped:
            grouped[doc] = {}
        if kw not in grouped[doc]:
            grouped[doc][kw] = {"pages": [], "matches": []}

        if page not in grouped[doc][kw]["pages"]:
            grouped[doc][kw]["pages"].append(page)

        grouped[doc][kw]["matches"].append(match)

    return grouped