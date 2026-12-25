# ANPR Plate Reader

Open vehicle photos, detect license plates and check the recognized text in one desktop window. The app processes photos locally. You can use your own images from any folder.

## Install on a Mac

These steps were tested on an Apple silicon Mac with Python 3.13. You need internet access for the first launch and several gigabytes of free space for Python packages and model files.

1. Install [Homebrew](https://brew.sh/) if needed. Open **Terminal** and install Python and its Tk window toolkit.

   ```bash
   brew install python@3.13 python-tk@3.13
   ```

2. Open [AndreaCatalan/ANPR_App](https://github.com/AndreaCatalan/ANPR_App). Select **Code** and **Download ZIP**, then open the ZIP in Finder. If the version on `main` does not yet have the **Identify Image** button, [download the desktop update from PR #15](https://github.com/AndreaCatalan/ANPR_App/archive/refs/heads/feat/single-window-reader.zip).

   If you prefer Git, clone the repository instead.

   ```bash
   cd ~/Downloads
   git clone https://github.com/AndreaCatalan/ANPR_App.git
   ```

3. In the extracted or cloned folder, double-click **launcher.command**. To launch from Terminal instead, type `cd` followed by a space, drag the project folder into Terminal and press Return. Then run the following command.

   ```bash
   bash launcher.command
   ```

Keep Terminal open. The launcher creates a private Python environment in `.venv` and installs the packages in `requirements.txt`. The app then downloads the [plate detector](https://huggingface.co/ranm26/rtdetr-v2-setup8), [VGG19 classifier](https://huggingface.co/ranm26/my-vgg19-classifier-v3) and [TrOCR model](https://huggingface.co/microsoft/trocr-base-printed). This can take several minutes. Wait for **Ready** above the image.

## Add photos and read a plate

The GitHub download includes an empty `datasets` folder. Photos stay on your Mac. You can also open images directly from another folder without copying them.

1. For a quick test, copy four vehicle photos into `datasets`. Use JPG or PNG files with clearly visible plates. You can use more or fewer photos.
2. Click **Open folder**, select `datasets` and confirm. The app includes images in subfolders. To open a single photo, click **Open images** or the photo area.
3. Choose a filename from the top menu. Leave **TrOCR** selected for the first reading and click **Identify Image**.
4. The window scrolls to **Recognition Result**. Compare **Plate Number** with the **Detected Plate** crop. If several plates were found, use the menu below **Character Breakdown** to review each one. Select **Copy plate** to copy the displayed text.
5. To check a different reading, switch to **VGG19** and click **Identify Image** again. To continue, choose the next filename and click **Identify Image** for that photo. Selecting a folder does not process every photo automatically.

If you add or remove files while the app is running, choose **Open folder** again to refresh the list.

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
