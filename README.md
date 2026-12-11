# Music Genre Classification

Classifying music into 10 genres on the GTZAN collection. Audio is split into short slices, hand-crafted audio features (chroma, RMSE, spectral centroid/bandwidth/roll-off, zero-crossing rate, 20 MFCCs) are extracted with librosa, and mel-spectrogram images are generated. The project compares traditional machine-learning classifiers with deep models: a feed-forward network, an LSTM, and VGG16 transfer learning on spectrograms. Transfer learning and the SGD classifier gave the best accuracy, about 68% to 71%.

<p align="center">
  <img src="docs/features_chroma_rmse.png" width="45%" alt="Chromagram and RMS energy of a track"><br>
  <em>Chromagram and RMS energy of an audio slice (Figures 1 and 2 of the report).</em>
</p>

## Method

1. **Preprocessing:** GTZAN tracks are converted to WAV, trimmed, and split into equal pieces (50 slices in the notebooks for the tabular features, 5 slices for the LSTM input).
2. **Features:** per slice, chroma STFT, RMSE, spectral centroid, spectral bandwidth, spectral roll-off, zero-crossing rate and MFCCs, plus their averages, stored as a CSV (`Part2`). Mel-spectrogram images are generated separately (`Part3`).
3. **Traditional ML** (`Part8`): standardise, PCA to 800 components, then many scikit-learn classifiers (LDA, SVC, NuSVC, SGD, logistic regression, MLP, perceptron, random forest and others).
4. **Deep learning:** a dense network on the PCA features (`Part6`); a 3-layer LSTM (128/64/32 units) over the slice sequence, trained with eight optimizers (`Part5`); VGG16 (ImageNet weights, frozen) with a 512-unit dense head on the spectrograms (`Part7`). The report also describes plain CNNs with and without dropout and batch normalisation.

<p align="center">
  <img src="docs/pca_variance.png" width="40%" alt="PCA cumulative explained variance">
  <br><em>PCA: cumulative explained variance versus number of components (Figure 15 of the report).</em>
</p>

## Dataset

GTZAN Genre Collection (Tzanetakis and Cook, 2002): 1,000 tracks of 30 seconds, 10 genres with 100 tracks each, 22,050 Hz mono. `Part1` downloads it; the data itself is not stored in this repository.

## Results

Accuracy ranges as reported in the report:

| Traditional ML | Accuracy | | Deep learning | Accuracy |
|---|---|---|---|---|
| Linear Discriminant Analysis | 35% - 37% | | Neural network | 54% - 57% |
| Support Vector Classification | 59.5% - 62% | | CNN | 51% - 52% |
| Nu-SVC | 61.5% - 63% | | CNN + dropout + batch norm | 51.5% - 53% |
| Single-layer perceptron | 45.5% - 47% | | LSTM | 37.5% - 43% |
| SGD classifier | 68% - 71% | | VGG16 transfer learning | 68% - 71% |
| Logistic regression | 58.5% - 61% | | | |
| Logistic regression with CV | 63% - 65% | | | |
| MLP classifier | 61.5% - 63% | | | |

The report notes that the VGG16 model overfits (validation accuracy does not improve), that the LSTM has room for improvement, and cites roughly 84% as the best verified GTZAN accuracy in the literature.

<p align="center">
  <img src="docs/cnn_loss_accuracy.png" width="40%" alt="CNN loss and accuracy curves">
  <img src="docs/lstm_vgg16_loss_accuracy.png" width="40%" alt="LSTM and VGG16 loss and accuracy curves"><br>
  <em>Left: CNN, and CNN with dropout and batch norm. Right: LSTM, and VGG16 transfer learning (Figures 16 to 19 of the report).</em>
</p>

## Repository structure

```
Source/Part1.ipynb   download and unpack GTZAN
Source/Part2.ipynb   slice audio, extract features, write CSV
Source/Part3.ipynb   mel-spectrogram images, pickled arrays
Source/Part4.ipynb   5-slice features for the LSTM
Source/Part5.ipynb   LSTM with eight optimizers, confusion matrices
Source/Part6.ipynb   PCA + dense network
Source/Part7.ipynb   VGG16 transfer learning on spectrograms
Source/Part8.ipynb   traditional ML classifiers
Part*.ipynb          identical copies of the notebooks in Source/
docs/                figures used in this README (from the report)
```

## How to run

Inferred from the notebooks (written for Google Colab with Google Drive mounted, TensorFlow 1.x/Keras, librosa, pydub, scikit-learn): run `Part1` to `Part8` in order. Paths such as `/content/drive/My Drive/Project/...` are Colab-specific and need adjusting elsewhere. `Part3` generates images genre by genre because the full run is long on Colab.

## Report

[Music Genre Classification report (PDF, Google Drive)](https://drive.google.com/file/d/1RmzVKQBjfWbzoGTelTJs1rYiNvFbZG59/view?usp=sharing)

## Author

Seshadri Mazumder, IIIT Hyderabad. More work: [seshadri-c.github.io](https://seshadri-c.github.io)
