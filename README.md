# ANPR Plate Reader

Open vehicle photos, detect license plates and check the recognized text in one desktop window. The app processes photos locally. You can use your own images from any folder.

## Install on a Mac

These steps were tested on an Apple silicon Mac with Python 3.13. You need internet access for the first launch and several gigabytes of free space for Python packages and model files.

1. Install [Homebrew](https://brew.sh/) if needed. Open **Terminal** and install Python and its Tk window toolkit.

   ```bash
   brew install python@3.13 python-tk@3.13
   ```

2. [Download the project ZIP](https://github.com/AndreaCatalan/ANPR_App/archive/refs/heads/main.zip) and unzip it in **Downloads**. Alternatively, clone the repository with Git.

   ```bash
   cd ~/Downloads
   git clone https://github.com/AndreaCatalan/ANPR_App.git
   ```

3. Open the extracted or cloned folder in Finder and double-click **launcher.command**. You can also launch from Terminal. For the ZIP download, use the following commands.

   ```bash
   cd ~/Downloads/ANPR_App-main
   bash launcher.command
   ```

   For a Git clone, use `cd ~/Downloads/ANPR_App` instead.

Keep Terminal open. The launcher creates a private Python environment in `.venv` and installs the packages in `requirements.txt`. The app then downloads the [plate detector](https://huggingface.co/ranm26/rtdetr-v2-setup8), [VGG19 classifier](https://huggingface.co/ranm26/my-vgg19-classifier-v3) and [TrOCR model](https://huggingface.co/microsoft/trocr-base-printed). This can take several minutes. Wait for **Ready** above the image.

## Read a plate

1. Click the photo area or **Open images** to choose files. **Open folder** also searches subfolders. The repository does not include vehicle photos.
2. Select a photo in the top menu and click **Identify Image**. The window scrolls to **Recognition Result**. Scroll up to see the full photo again.
3. Compare **Plate Number** with **Detected Plate** before using **Copy plate**. When the detector finds several plates, use the menu below the character tiles to review each one.
4. To try another reading, switch between **TrOCR** and **VGG19** at the top and click **Identify Image** again.

### Understanding the scores

**Detection Confidence** measures how likely the selected region is to be a plate. **Readable** means the app returned text with an OCR score above 50%. Neither guarantees a correct reading.

- **TrOCR** is the desktop default. It reads the whole plate. The OCR score averages the probabilities of the model's text tokens. Several characters can share one token and its score. The character tiles show crops when the segment count matches the reading. Otherwise they show the predicted letters and digits.
- **VGG19** classifies individual crops and averages their confidence scores. It falls back to TrOCR when fewer than four segments are found and TrOCR is available.

Close the window to quit. Next time, double-click **launcher.command** in the same folder. You do not need to start a separate server.

## Troubleshooting

- **Missing Python or Tk** — Run the Homebrew command above. If you moved the project or changed Python versions, rename the project's `.venv` folder and launch again to rebuild it.
- **Model download failed** — Check your internet connection and click **Retry loading**. If only VGG19 is available, reopen the app while online to retry TrOCR.
- **Offline use** — After the first successful download, the app uses cached models automatically. To prevent download attempts, run `HF_HUB_OFFLINE=1 bash launcher.command` from the project folder.
- **No images found** — Choose a folder containing JPG, JPEG, PNG, BMP, GIF or WebP files. For a GIF, the app reads the first frame.
- **No plate detected** — Try a clearer image with a larger, unobstructed view of the plate.
