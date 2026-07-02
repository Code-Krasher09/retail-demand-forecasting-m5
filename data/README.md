# Data Download Instructions

We use the [Kaggle M5 Forecasting Dataset](https://www.kaggle.com/c/m5-forecasting-accuracy).

## Setup Kaggle API
1. Create an account on Kaggle.
2. Go to your account settings and click "Create New API Token". This will download a `kaggle.json` file.
3. Place the `kaggle.json` file in your `~/.kaggle/` directory.

## Downloading the Dataset
Run the following command from the root of the repository to download and extract the dataset into the `data/raw` folder:

```bash
kaggle competitions download -c m5-forecasting-accuracy -p data/raw
unzip data/raw/m5-forecasting-accuracy.zip -d data/raw
rm data/raw/m5-forecasting-accuracy.zip
```
