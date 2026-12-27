# Image classification and air quality forecasting in PyTorch

Md Ashraful · Artificial Intelligence coursework · Vilnius University

Two experiments explore how evaluation changes with the question being asked. Does a classifier recognize a brown bear even when it misses the species? How much does forecast error grow as we look further ahead?

## Run locally

Use Python 3.12. From the extracted project directory in Windows PowerShell, run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python rnn_pollution.py --demo --epochs 2
```

On Linux or macOS, use `python3.12 -m venv .venv` and `source .venv/bin/activate` for the first two commands. The quick demo generates a synthetic daily cycle with noise and writes forecast.png. Use a new --output path to keep earlier runs.

## Four-hour NO₂ forecasts · Assignment 5

[Forecasting code](rnn_pollution.py) · A two-layer LSTM with 64 hidden units takes 24 hourly observations and predicts the next four together. Adam minimizes squared error. The model with the lowest validation loss generates the test forecasts.

For the original experiment, supply two chronological one-dimensional NumPy arrays of hourly NO₂ readings in matching units. Each month had 744 observations. Check timestamps for gaps before exporting the arrays.

```sh
python rnn_pollution.py data/2021_07_no2.npy data/2021_08_no2.npy --epochs 150 --output august.png
```

The revised pipeline splits July before building windows and fits normalization on the training portion alone. July provides 568 training and 122 validation windows. August provides 717 test windows. The console reports MSE, RMSE and MAE for each horizon.

### Original coursework result

![Original training and validation losses, test errors and first-hour forecasts](original.png)

In the submitted run, training loss continued to fall while validation loss rose. The four-hour forecast also had larger errors than the one-hour forecast. The original implementation scaled all July observations together and split overlapping windows. This chart predates the split correction. Re-evaluating the revised model requires the original arrays.

## Brown bear recognition · Assignment 4

[Classifier code](classify_bears.py) · Put known brown bear photos in data/bears as JPEG or PNG files. The script reads only that folder's top level and downloads pretrained ImageNet weights on first use. VGG-16 alone requires over 500 MB.

```sh
python classify_bears.py data/bears --model efficientnet_b0
python classify_bears.py data/bears
```

The second command compares ResNet-50, VGG-16 and EfficientNet-B0 sequentially. Each uses its torchvision V1 transforms and labels.

| Metric | What counts as a hit |
| --- | --- |
| Exact | Brown bear ranks first |
| AnyBear | One of four bear classes ranks first |
| Top5 | Brown bear appears among the five highest scores |

A black bear prediction with brown bear in second place passes AnyBear and Top5 but fails Exact. A brown-bear-only sample cannot measure false positives on other animals.

## Scope

This portfolio edition adapts two coursework scripts for local use. The original photos and measurement arrays are absent from the submissions. The offline tests use fixtures to check classification scoring, chronological boundaries and constant input handling. No private data or model weights are required for those tests.
