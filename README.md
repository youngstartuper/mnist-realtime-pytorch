# Real-Time MNIST Digit Recognizer (PyTorch)

An interactive handwritten digit recognition project built from scratch using PyTorch, trained locally on an RTX 5070 GPU.

## Project Structure
- `model.py` — CNN architecture (`nn.Module` with `Conv2d` + `BatchNorm2d`)
- `train.py` — MNIST training & evaluation pipeline
- `app.py` — Real-time drawing canvas for live inference *(in progress)*

## Roadmap
- [x] Repository & `.gitignore` setup
- [x] Model architecture (`model.py`)
- [ ] Training & accuracy benchmark (`train.py`)
- [ ] Real-time drawing UI (`app.py`)

## Usage
```bash
# Train the model and save weights (mnist.pth)
python train.py

# Run the live drawing app (coming soon)
python app.py
```

## AI did app.py
