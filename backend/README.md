# Detection API

Run `python -m backend.api` from the repository root after installing `backend/requirements.txt`. Open http://127.0.0.1:8000/docs for the interactive API.

| Route | Input |
| --- | --- |
| GET /health | Model availability and execution device |
| POST /detect | One multipart image in `file` |
| POST /detect/batch | Up to ten multipart images under repeated `files` fields |

Both POST routes accept query parameters `confidence` (0 to 1, default 0.25) and `ocr_method` (VGG19 or TROCR). Images are limited to 15 MiB and 24 megapixels each. Batch results preserve input order and report errors per file.

The detector uses `ranm26/rtdetr-v2-setup8`. VGG19 uses `ranm26/my-vgg19-classifier-v3` with the vgg19_v4_final.keras classifier. The alternative `microsoft/trocr-base-printed` model loads on first use. VGG19 reports mean character confidence and character crops. TrOCR reports the fraction of valid characters, which can reach 100% for incorrect readings. Check the crop manually.

Set `ANPR_PIPELINE=legacy` before startup to use the original March detector `ranm26/rtdetr-v2-r50-lpph-finetune-2` and 96-pixel classifier `ranm26/final-vgg19-v3` with `vgg19_fixed_weights.weights.h5`. The default is the July pipeline.

`api.py` handles HTTP requests. `models.py` loads the detector and classifier. `pipeline.py` crops detected plates and assembles results. `segmentation.py` handles lighting, skew and character boundaries. `ocr.py` reads characters or a whole plate.
