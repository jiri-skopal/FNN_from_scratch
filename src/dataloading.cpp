// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Functionality around data loading, preprocessing and exporting.
// ################################################################################

#include "dataloading.hpp"
#include "iostream"
#include "fstream"
#include "sstream"
#include <random>
#include <algorithm>

/* Implementation of function for loading the data vectors. The samples are stored row-wise.
   Each sample is also normalized to range [0,1]. */
int load_vectors(const std::string &filename, std::vector<std::vector<double>> &data, int rows, int cols) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open the file!" << std::endl;
        return 1;
    }

    std::string line;
    int row = 0;
    while (getline(file, line) && row < rows) {
        std::stringstream stream(line);
        std::string value;

        int col = 0;
        while (getline(stream, value, ',') && col < cols) {
            data[row][col] = std::stof(value) / 255.0;
            col++;
        }

        row++;
    }
    file.close();
    return 0;
}

/* Implementation of function for loading the data labels. The labels are stored row-wise. Each label is one-hot
   encoded - is created n cells, where n is size of output layer or also range of values the labels can acquire, and
   only one from the n cells has value 1.0 according to the loaded label which then serves as index in the n cells. */
int load_labels(const std::string &filename, std::vector<std::vector<double>> &data, int rows) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open the file!" << std::endl;
        return 1;
    }

    std::string line;
    int row = 0;
    while (getline(file, line) && row < rows) {
        // loaded label serves as index
        int label = static_cast<int>(std::stoi(line));
        data[row][label] = 1.0;
        row++;
    }
    file.close();
    return 0;
}

/* Implementation of function for randomly splitting the input data to training and validation sets in ratio 8:2. This is done by
   Creating indices for all input samples. These indices are then shuffled and input data are separated by them. */
void shuffle_split(const std::vector<std::vector<double>> &input_vectors, const std::vector<std::vector<double>> &input_labels,
                std::vector<std::vector<double>> &training_vectors, std::vector<std::vector<double>> &training_labels,
                std::vector<std::vector<double>> &validation_vectors, std::vector<std::vector<double>> &validation_labels) {

    // Create indices for all input samples.
    std::vector<size_t> indices(input_vectors.size());
    std::iota(indices.begin(), indices.end(), 0);

    // Using Mersenne Twister pseudo-random generator
    std::random_device seed_generator;
    std::mt19937 num_generator(seed_generator());
    std::shuffle(indices.begin(), indices.end(), num_generator);

    for (size_t i = 0; i < training_vectors.size(); i++) {
        training_vectors[i] = input_vectors[indices[i]];
        training_labels[i] = input_labels[indices[i]];
    }
    size_t index = 0;
    for (size_t i = training_vectors.size(); i < indices.size(); i++) {
        validation_vectors[index] = input_vectors[indices[i]];
        validation_labels[index] = input_labels[indices[i]];
        index++;
    }
}

/* Implementation of function for exporting predictions of training and test datasets to desired files. Each prediction is on
   individual row same as the labels from input files. */
int export_predictions(const std::vector<int> &train_predicts, const std::vector<int> &test_predicts) {
    std::ofstream trainFile("train_predictions.csv");
    std::ofstream testFile("test_predictions.csv");

    if (!trainFile.is_open() || !testFile.is_open()) {
        std::cerr << "Error: Could not open the file!" << std::endl;
        return 1;
    }

    for (int predict : train_predicts) {
        trainFile << predict << '\n';
    }
    for (int predict : test_predicts) {
        testFile << predict << '\n';
    }

    trainFile.close();
    testFile.close();
    return 0;
}