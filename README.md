# Automatic Number Plate Recognition

Upload a vehicle photograph to locate number plates and review the predicted text beside each plate crop. The web app accepts up to ten photos at a time. A Tk desktop client and a FastAPI service are also available.

**Capstone project by Anika Manucom, Andrea Catalan and Ashley Lavandero**

## Quick start

Install [Python 3.11](https://www.python.org/downloads/) and [Node.js 22.12 or newer](https://nodejs.org/) with npm. Use a 64-bit Python installation. The desktop and API modes only need Python. The desktop mode also needs Tk.

Download and extract the [main branch ZIP](https://github.com/AndreaCatalan/ANPR_App/archive/refs/heads/main.zip), or clone the repository with Git.

```sh
git clone https://github.com/AndreaCatalan/ANPR_App.git
cd ANPR_App
```

Open a terminal in the folder containing `run.py` and run the command for your platform.

| Platform | Start the web app |
| --- | --- |
| macOS or Linux | `python3.11 run.py` |
| Windows | `py -3.11 run.py` |

The launcher builds the React client, creates a local Python environment in `.venv311`, and installs the backend dependencies. Allow several GB of free disk space and an internet connection for the first run. When the terminal shows **Application startup complete**, open [the web app](http://127.0.0.1:8000/web/). Keep the terminal open. Press Ctrl+C to stop.

1. Choose one or more photos. Each image must be at most 15 MiB and 24 megapixels.
2. Leave VGG19 selected for character details or choose TrOCR for whole-plate recognition.
3. Click **Analyze**. Verify each prediction against the crop. High scores can accompany wrong characters.

## Other ways to run

On Windows, substitute `py -3.11` for `python3.11`.

| Command | What it starts |
| --- | --- |
| `python3.11 run.py desktop` | Tk window with its own API, or an existing healthy local API |
| `python3.11 run.py api` | API only, with [interactive documentation](http://127.0.0.1:8000/docs) |
| `python3.11 run.py --legacy` | Web app with the March detector and 96-pixel VGG19 classifier |
| `python3.11 run.py --offline` | Web app using previously cached Hugging Face files |
| `python3.11 run.py --refresh` | Reinstall required packages and rebuild the web client |

## Hugging Face and local inference

The backend downloads model files from Hugging Face and performs inference locally. Your photos go to the local API. The default server listens on 127.0.0.1. The project does not include the model files in the current checkout.

| Pipeline | Detector | Recognition |
| --- | --- | --- |
| July (default) | [RT-DETRv2 setup8](https://huggingface.co/ranm26/rtdetr-v2-setup8) | [VGG19 128 px](https://huggingface.co/ranm26/my-vgg19-classifier-v3) |
| March (`--legacy`) | [RT-DETRv2 fine-tune 2](https://huggingface.co/ranm26/rtdetr-v2-r50-lpph-finetune-2) | [VGG19 96 px](https://huggingface.co/ranm26/final-vgg19-v3) |
| Optional for either | Selected detector | [Microsoft TrOCR base printed](https://huggingface.co/microsoft/trocr-base-printed) |

The detector and VGG19 load at startup. TrOCR downloads on the first detected plate submitted with that method. To prepare for offline use, run each intended configuration online first and process a photo using each desired recognition method. Keep the Hugging Face cache, Python environment and web build. The offline flag applies to model loading. Package installation and web rebuilds may still require internet.

If a model returns 401 or 403, check that your Hugging Face account has access to the linked repository. Set `HF_TOKEN` in your terminal environment if needed. Keep tokens out of source files. See the [backend guide](backend/README.md) for model filenames, scoring and HTTP fields.

## Troubleshooting

- **Missing Tk** — Run `python3.11 -m tkinter` to check your Python installation. Install its matching Tk package or use web mode.
- **Port 8000 in use** — Stop your previous ANPR server before switching pipelines. The desktop app reuses an existing healthy ANPR server.
- **Setup failed** — Check Python and Node versions, available disk space and internet access. Retry with `--refresh`.
- **Slow first request** — Wait for model downloads to finish. CPU processing can take time, especially for batches.

## Development

| Folder | Contents |
| --- | --- |
| `frontend/` | React and Vite web client |
| `backend/` | FastAPI routes, model loaders, segmentation and OCR |
| `desktop/` | Tkinter client and macOS launcher |
| `tests/` | HTTP and recognition regression tests |
| `data/samples/` | Optional local photos, ignored by Git |

For frontend development, start `python3.11 run.py api` and run `npm --prefix frontend ci` followed by `npm --prefix frontend run dev` in another terminal. Use port 5173. Set `VITE_API_URL` before starting Vite to target another API.

To run lightweight tests without downloading model weights, use a Python 3.11 virtual environment.

```sh
python -m pip install -r backend/requirements-test.txt
python -m unittest discover -s tests
npm --prefix frontend ci
npm --prefix frontend run lint
npm --prefix frontend run build
```
