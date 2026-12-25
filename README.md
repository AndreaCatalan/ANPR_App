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

Keep Terminal open. The launcher creates a private Python environment in `.venv` and installs the packages in `requirements.txt`. The app then downloads the [plate detector](https://huggingface.co/ranm26/rtdetr-v2-setup8), [VGG19 classifier](https://huggingface.co/ranm26/my-vgg19-classifier-v3) and [TrOCR model](https://huggingface.co/microsoft/trocr-base-printed). This can take several minutes. Wait for **Ready** at the bottom of the window.

## Read a plate

1. Choose **Open images** to select one or more files, or **Open folder** to include photos in its subfolders. The repository does not include sample vehicle photos.
2. Choose an image from the menu beside **Input image** and click **Detect plates**.
3. Choose a result from the plate menu on the right or click a labeled box in the photo. Check the green text, plate crop and character breakdown in the same window. Verify the text against the photo before choosing **Copy plate**. Detection confidence measures how likely the region is to contain a plate. It does not measure transcription accuracy.
4. If the reading looks wrong, change **OCR** and click **Detect plates** again. The default VGG19 model shows individual character crops and scores when segmentation succeeds. The OCR percentage is the mean of those character scores. If VGG19 finds too few characters, it tries TrOCR when available. TrOCR reads the whole plate and does not provide individual character scores.

Close the window to quit. Next time, double-click **launcher.command** in the same folder. You do not need to start a separate server.

## Troubleshooting

- **Missing Python or Tk** — Run the Homebrew command above. If you moved the project or changed Python versions, rename the project's `.venv` folder and launch again to rebuild it.
- **Model download failed** — Check your internet connection and click **Retry loading**. If only VGG19 is available, reopen the app while online to retry TrOCR.
- **Offline use** — After the first successful download of all three models, open Terminal in the project folder and run `HF_HUB_OFFLINE=1 bash launcher.command`.
- **No images found** — Choose a folder containing JPG, JPEG, PNG, BMP, GIF or WebP files. For a GIF, the app reads the first frame.
- **No plate detected** — Try a clearer image with a larger, unobstructed view of the plate.
