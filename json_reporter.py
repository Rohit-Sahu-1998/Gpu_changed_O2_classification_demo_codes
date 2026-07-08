"""
JSON Reporter Module
Generates a structured JSON report of keyword classification results.
"""

import json
import os
from typing import List, Dict, Any

def save_classification_json(
  matches: List[Dict[str, Any]],
  output_path: str,
  document_names: List[str] = None,
):
    """
    Save keyword match results to a JSON file in the requested format.
    
    Format:
    [
      {
        "document_name": "...",
        "classification": "keyword_only", # or "O2" as per logic
        "total_matches": ...,
        "matches": [
          {
            "keyword": "...",
            "matched_text": "...",
            "page": ...,
            "bounding_box": { "x": ..., "y": ..., "width": ..., "height": ... },
            "match_type": "...",
            "confidence": ...
          }
        ]
      }
    ]
    """
    # Group matches by document
    docs = {}

    # Pre-seed all processed documents so no-match files are preserved in output.
    for doc_name in (document_names or []):
      docs[doc_name] = {
        "document_name": doc_name,
        "classification": "keyword not found",
        "total_matches": 0,
        "matches": []
      }

    for m in matches:
        doc_name = m.get("document", "unknown")
        if doc_name not in docs:
            docs[doc_name] = {
                "document_name": doc_name,
          "classification": "O2", # Consistent with user request for "O2"
                "total_matches": 0,
                "matches": []
            }

      # Promote doc classification to O2 once at least one keyword match is found.
        docs[doc_name]["classification"] = "O2"
        
        # Format the match
        match_entry = {
            "keyword": m.get("keyword", ""),
            "matched_text": m.get("matched_text", m.get("text", "")),
            "page": m.get("page", 1),
            "bounding_box": {
                "x": m.get("norm_x", 0.0),
                "y": m.get("norm_y", 0.0),
                "width": m.get("norm_w", 0.0),
                "height": m.get("norm_h", 0.0)
            },
            "match_type": m.get("match_type", "exact"),
            "confidence": m.get("confidence", 1.0)
        }
        
        docs[doc_name]["matches"].append(match_entry)
        docs[doc_name]["total_matches"] += 1

    # Convert to list
    output_data = list(docs.values())

    # Save to file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"[OK] JSON report saved: {output_path}")
    return output_path