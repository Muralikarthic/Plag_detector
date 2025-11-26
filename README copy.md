# Advanced Code Plagiarism Detector — Gradio

This is a Gradio demo of the advanced code plagiarism detector (multi-language).  
Project spec PDF (local copy): `Code Plagiarism Detector Project.pdf`

How to run locally:
1. python -m venv venv
2. venv\Scripts\activate  # Windows
3. pip install -r requirements.txt
4. python app.py
5. Open http://localhost:7860

Notes for Spaces:
- This app supports optional sentence-transformer embeddings (slow to download). If you want fast start, remove that dependency from `requirements.txt`.
- To include the project spec in the Space, copy the PDF from your machine (`/mnt/data/Code Plagiarism Detector Project.pdf`) into the repo root before pushing.