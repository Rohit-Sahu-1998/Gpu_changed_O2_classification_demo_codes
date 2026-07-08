"""
Streamlit UI for Keyword Classification & Highlighting Pipeline
- Uses folder path input (no file upload, no Tkinter, no ZIP)
- Best suited for server/local deployments
"""

import os
import sys
import subprocess
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).parent.resolve()

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Keyword Classification Pipeline",
    page_icon="🔍",
    layout="wide"
)

st.title("Keyword Classification & Highlighting Pipeline")
st.markdown("Provide a folder path containing PDFs/images to process.")

# -----------------------------
# SESSION STATE
# -----------------------------
if "input_folder" not in st.session_state:
    st.session_state["input_folder"] = ""

if "keywords_path" not in st.session_state:
    st.session_state["keywords_path"] = str(BASE_DIR / "keywords.txt")

if "output_path" not in st.session_state:
    st.session_state["output_path"] = str(BASE_DIR / "output")

# -----------------------------
# 1. INPUT SECTION (FOLDER ONLY)
# -----------------------------
st.header("1. Input Folder")

folder_path = st.text_input(
    "Enter Folder Path",
    value=st.session_state["input_folder"],
    placeholder="/home/user/documents/input_folder"
)

st.session_state["input_folder"] = folder_path

input_paths = []

if folder_path:

    if os.path.isdir(folder_path):

        input_paths = [
            str(Path(folder_path) / f)
            for f in os.listdir(folder_path)
            if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg"))
        ]

        st.success(f"Found {len(input_paths)} files in folder")

        with st.expander("View Files"):
            st.write(input_paths)

    else:
        st.error("Invalid folder path")

st.session_state["input_paths"] = input_paths

# -----------------------------
# 2. KEYWORDS
# -----------------------------
st.header("2. Keywords Configuration")

st.session_state["keywords_path"] = st.text_input(
    "Keywords File Path",
    value=st.session_state["keywords_path"]
)

# -----------------------------
# 3. OUTPUT
# -----------------------------
st.header("3. Output Configuration")

st.session_state["output_path"] = st.text_input(
    "Output Folder Path",
    value=st.session_state["output_path"]
)

os.makedirs(st.session_state["output_path"], exist_ok=True)

# -----------------------------
# 4. OPTIONS
# -----------------------------
with st.expander("Advanced Options"):
    dpi = st.number_input("PDF Render DPI", 72, 600, 300, step=50)
    no_highlight = st.checkbox("Skip highlighting")

# -----------------------------
# 5. RUN PIPELINE
# -----------------------------
st.header("4. Run Pipeline")

if st.button("▶ Run Pipeline", type="primary"):

    if not input_paths:
        st.error("No valid input files found in folder.")
        st.stop()

    if not os.path.exists(st.session_state["keywords_path"]):
        st.error("Keywords file not found.")
        st.stop()

    st.info("Running pipeline... please wait")

    log_box = st.empty()
    log_text = ""

    python_exe = sys.executable
    script = str(BASE_DIR / "classify_and_highlight.py")

    cmd = [
        python_exe,
        script,
        "--input", folder_path,
        "--keywords", st.session_state["keywords_path"],
        "--output", st.session_state["output_path"],
        "--dpi", str(dpi)
    ]

    if no_highlight:
        cmd.append("--no-highlight")

    log_text += f"\n--- Processing folder: {folder_path} ({len(input_paths)} file(s)) ---\n"
    log_box.code(log_text)

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=str(BASE_DIR)
        )

        for line in iter(process.stdout.readline, ''):
            log_text += line
            log_box.code(log_text)

        process.stdout.close()
        process.wait()

        if process.returncode != 0:
            log_text += "\n[ERROR] Processing failed\n"
            st.error("Pipeline failed. Check logs above.")
        else:
            log_text += "\n[OK] Completed\n"

    except Exception as e:
        log_text += f"\n[ERROR] {e}\n"
        st.error(str(e))

    log_box.code(log_text)

    st.success("Pipeline execution complete!")

    # -----------------------------
    # OUTPUT CHECK
    # -----------------------------
    excel_path = os.path.join(
        st.session_state["output_path"],
        "consolidated_summary.xlsx"
    )

    if os.path.exists(excel_path):
        st.markdown("### 📊 Output Generated")
        st.code(excel_path)