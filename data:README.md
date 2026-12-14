# Data Directory

By default, `src/policy_kb.py` provides curated policy passages from the COMS E6998-007 Fall 2026 deliverables guide, syllabus, and slides so the demo and tests work without uploading PDFs.

To index full PDF files instead, place `.pdf` files in this `data/` directory and pass `pdf_folder="data"` to `CourseRAGSystem`. Do not commit copyrighted or private files if sharing publicly.
