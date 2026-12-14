# Doppel

Vision-based terminal identification for inventory reuse (Habib University Kaavish, 2026–27).
Photo of a terminal on a marker mat → up to three stocked candidates with confidence, or "No verified match".

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000   # http://localhost:8000
```

## Pipeline
```bash
python scripts/import_terminals.py <sheet.xlsx>            # -> data/terminals.csv
python scripts/organize_photos.py --raw data/raw --apply   # sort by QR pass cards
python scripts/check_dataset.py
python scripts/rectify_photos.py                           # marker-mat rectification + sizes
python scripts/embed_photos.py --source rectified
python scripts/run_eval.py results/<embeddings>.npz --variant concat
python scripts/build_index.py results/<embeddings>.npz
```
Each script has `--help`. Data, models and results stay local (git-ignored).

Built with DINOv3 (Meta, DINOv3 License).
