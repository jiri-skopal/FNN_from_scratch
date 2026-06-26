# Dataset

Place the Fashion-MNIST CSV files in this folder before building and running:

| File | Description |
|------|-------------|
| `fashion_mnist_train_vectors.csv` | Training images (60 000 × 784 pixels) |
| `fashion_mnist_train_labels.csv` | Training labels (60 000 integers, 0–9) |
| `fashion_mnist_test_vectors.csv` | Test images (10 000 × 784 pixels) |
| `fashion_mnist_test_labels.csv` | Test labels (10 000 integers, 0–9) |

The vectors are comma-separated grayscale pixel values (0–255) per row. Labels are one integer per line.

## Where to get the data

- **Fashion-MNIST paper:** [Xiao et al., 2017](https://arxiv.org/pdf/1708.07747.pdf)
- **Official site:** [https://github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)

If your download is in IDX/binary format, convert it to the CSV layout above (784 comma-separated values per image row, one label per line).
