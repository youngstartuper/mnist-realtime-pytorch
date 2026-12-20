# Real-Time MNIST Digit Recognizer (PyTorch)

An interactive handwritten digit recognition project built with PyTorch and trained locally on an RTX 5070 GPU, achieving **~99% test accuracy**.

## Project Structure
- `model.py` — 2-layer CNN architecture (`Conv2d` + `BatchNorm2d` + `MaxPool2d` + `Dropout`)
- `train.py` — MNIST training & evaluation pipeline
- `app.py` — Real-time drawing canvas for live inference

## Setup
```bash
git clone https://github.com/youngstartuper/mnist-realtime-pytorch.git
cd mnist-realtime-pytorch
pip install -r requirements.txt
Pretrained Weights
Download the pretrained mnist.pth (trained on RTX 5070, ~99% accuracy) from the Releases page and place it in the project root folder.
Usage
# Optional: train the model yourself
python train.py

# Launch the real-time drawing app
python app.py

Note: The CNN architecture (model.py) and training pipeline (train.py) were written from scratch; AI assistance was used for the GUI boilerplate in app.py.