# Fashion-MNIST Classifier from Scratch (C++)

A feed-forward neural network trained on [Fashion-MNIST](https://arxiv.org/pdf/1708.07747.pdf) using only the C++ standard library. Forward pass, backpropagation, and the Adam optimizer are implemented by hand.

**Author:** Jiří Skopal

## What it does

The program loads grayscale 28×28 images from CSV files, trains a multi-layer perceptron (MLP), reports train/validation/test accuracy, and writes per-sample predictions to `train_predictions.csv` and `test_predictions.csv`.

Typical results with the default hyperparameters (10 independent runs):

| Split | Accuracy |
|-------|----------|
| Train | > 90 % |
| Test  | > 88 % |

End-to-end runtime is well under 10 minutes on a modern CPU.

## Architecture & training

| Component | Choice |
|-----------|--------|
| Topology | 784 → 128 → 64 → 10 |
| Hidden activation | ReLU (He initialization) |
| Output activation | Softmax (Glorot initialization) |
| Loss | Categorical cross-entropy |
| Optimizer | Adam (minibatch SGD, batch size 32) |
| Epochs | 10 |
| Preprocessing | Pixel values ÷ 255; 80/20 train/validation split (shuffled) |

## Project layout

```
.
├── data/              # CSV dataset (not included — see data/README.md)
├── src/
│   ├── main.cpp               # Entry point
│   ├── model.{hpp,cpp}        # Network, training loop, backprop
│   ├── operations.{hpp,cpp}   # Matrix ops, weight init, Adam
│   ├── dataloading.{hpp,cpp}  # CSV I/O, split, export
│   └── activationfunctions.hpp
├── run.sh             # Compile and run (Linux / macOS)
└── README.md
```

## Requirements

- **C++17** compiler with optimization support (`g++` 10+ or equivalent `clang++`)
- **Fashion-MNIST** CSV files in `data/` (see [data/README.md](data/README.md))

No third-party libraries beyond the C++ standard library.

## Build & run

### Linux / macOS

```bash
./run.sh
```

### Windows

```bash
g++ -Wall -std=c++17 -O3 src/*.cpp -o network.exe
./network.exe
```


## Output

After a successful run, the project root contains:

- `train_predictions.csv` — one predicted class (0–9) per training sample, same order as the input CSV
- `test_predictions.csv` — same format for the test set

Console output includes per-epoch train/validation loss and accuracy, final test metrics, and total wall-clock time.

## Design notes

- **Memory reuse** — activations, potentials, and gradients are pre-allocated; the training loop updates in place rather than allocating fresh matrices each step.
- **Minibatch Adam** — gradients are accumulated over a minibatch, averaged, then applied with Adam moment estimates.
- **No test-set leakage** — the test set is used only for the final evaluation pass; hyperparameter tuning relies on the held-out validation split from training data.

## What is not in this repository

| Excluded | Reason |
|----------|--------|
| `data/*.csv` | ~150 MB; download instructions in `data/README.md` |
| Compiled `network` binary | Platform-specific; build locally with `run.sh` |
