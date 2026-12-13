# Handwritten Digit Recognizer

[![CI](https://github.com/keshav2811/Digit-Recognizer/actions/workflows/ci.yml/badge.svg)](https://github.com/keshav2811/Digit-Recognizer/actions/workflows/ci.yml)

A convolutional neural network (CNN) built with TensorFlow/Keras that recognizes handwritten digits (0-9), with a Streamlit app for predictions on uploaded images.

## Project overview

- **Dataset:** MNIST, 70,000 grayscale 28×28 images (60,000 train / 10,000 test).
- **Model:** two Conv → BatchNorm → MaxPool blocks, dropout, and a dense classifier, trained with light augmentation (rotation, shift, zoom) so it copes with digits that aren't perfectly centred.
- **Evaluation:** 6,000 training images are held out for validation and early stopping. The 10,000-image test set is used **once**, at the end.
- **Frontend:** a Streamlit app that converts any upload to MNIST format before predicting, and shows the 28×28 image the model actually sees.

## Why the app preprocesses uploads

MNIST digits are white on black, scaled to fit a 20×20 box and centred by centre of mass. Simply resizing a phone photo to 28×28 gives the model something it has never seen, which is the usual reason an MNIST model that scores ~99% fails on real uploads. `preprocess.py` therefore:

1. inverts the image **only if** the background is light (earlier versions always inverted, which broke white-on-black images such as the bundled samples),
2. removes faint background noise,
3. crops to the digit,
4. scales the longer side to 20 px,
5. centres it by centre of mass in a 28×28 frame.

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

This downloads MNIST, trains for up to 20 epochs (`--epochs N` to change) with early stopping, prints the final test accuracy, writes it to `results.json`, saves the model to `models/digit_recognizer_model.keras` and the curves to `training_metrics.png`.

## Run the app

```bash
streamlit run app.py
```

To get test images, `python generate_samples.py` saves one MNIST example of each digit to `sample_images/`.

## Results

Measured by CI on the untouched 10,000-image MNIST test set ([run #1](https://github.com/keshav2811/Digit-Recognizer/actions/runs/49132905684)):

| Metric | Value |
|---|---|
| Test accuracy | **98.81%** |
| Test loss | 0.0413 |
| Epochs (early stopping) | 11 |

The trained model (`digit_recognizer_model.keras`) and the training curves can be downloaded from the run's **Artifacts**. Expect lower accuracy on your own handwriting, especially for thin strokes or several digits in one image.

## Tests and CI

```bash
pip install pytest
pytest -v
```

The tests check that uploads come out as MNIST-style 28×28 inputs (inverted only when needed, scaled to 20 px, centred) and that the model builds, trains, saves and reloads.

On every push, GitHub Actions runs the tests and then **trains the model on the real MNIST dataset**, publishes the measured test accuracy in the run summary, and uploads the trained model as an artifact.

## Project structure

```text
Digit-Recognizer/
├── app.py               # Streamlit app
├── preprocess.py        # upload → MNIST-format 28×28 input
├── train.py             # training + evaluation
├── generate_samples.py  # saves sample digits from the MNIST test set
├── tests/               # pytest suite
├── .github/workflows/   # CI: tests + training on MNIST
└── requirements.txt
```

## Future improvements

- Add a drawing canvas so users can sketch digits directly.
- Serve the model as a REST API (FastAPI).
- Segment and read multi-digit numbers.
