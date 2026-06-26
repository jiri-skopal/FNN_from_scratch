// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Main entry point: load data, train, evaluate, export predictions.
//
// Using MLP with two hidden layers with 128 and 64 neurons.
// Input data are split to training set and validation set in ratio 8:2.
// Normalization is done by dividing values by 255.
// For hidden layers is used HE initialization and ReLU activation function.
// For output layer is used Glorot initialization and Softmax activation.
// Cost function is Categorical cross-entropy.
// Evaluation function is accuracy.
// Training is done in 10 epochs by SGD with minibatch of size 32 and with of Adam optimizer,
// before each epoch is the training set randomly shuffled.
//
// Ran over 10 times with exactly this configuration and hyperparameters, each time got
// train accuracy over 90 % and test accuracy over 88 % with light differences between runs.
// ################################################################################

#include <iostream>
#include "dataloading.hpp"
#include "model.hpp"
#include <chrono>

std::chrono::high_resolution_clock::time_point timer_start;

int main() {
    //*******************************************************************************//
    //                         Data loading and preprocessing                        //
    //*******************************************************************************//
    timer_start = std::chrono::high_resolution_clock::now();
    std::cout << "Loading data..." << std::endl;
    // Training dataset
    int rows = 60000; // number of samples
    int cols = 784; // length of one sample
    int classes = 10; // number of categories/classes
    std::vector<std::vector<double>> input_vectors(rows, std::vector<double>(cols, 0.0));
    std::vector<std::vector<double>> input_labels(rows, std::vector<double>(classes, 0.0));
    int vectors = load_vectors("data/fashion_mnist_train_vectors.csv", input_vectors, rows, cols);
    int labels = load_labels("data/fashion_mnist_train_labels.csv", input_labels, rows);
    // Training data are first loaded all together and then divided into only training set and validation set in ratio 8:2
    std::vector<std::vector<double>> training_vectors(rows * 0.8, std::vector<double>(cols, 0.0));
    std::vector<std::vector<double>> training_labels(rows * 0.8, std::vector<double>(classes, 0.0));
    std::vector<std::vector<double>> validation_vectors(rows * 0.2, std::vector<double>(cols, 0.0));
    std::vector<std::vector<double>> validation_labels(rows * 0.2, std::vector<double>(classes, 0.0));
    shuffle_split(input_vectors, input_labels, training_vectors, training_labels, validation_vectors, validation_labels);

    // Test dataset
    int test_rows = 10000; // Number of test samples
    std::vector<std::vector<double>> test_vectors(test_rows, std::vector<double>(cols, 0.0));
    std::vector<std::vector<double>> test_labels(test_rows, std::vector<double>(classes, 0.0));
    int test_vecs = load_vectors("data/fashion_mnist_test_vectors.csv", test_vectors, test_rows, cols);
    int test_labs = load_labels("data/fashion_mnist_test_labels.csv", test_labels, test_rows);
    

    if (vectors == 1 || labels == 1 || test_vecs == 1 || test_labs == 1) {
        std::cerr << "Error: Could not load the data!" << std::endl;
        return 1;
    }
    else {
        std::cout << "Loaded " << rows << " samples." << std::endl;
    }

    //*******************************************************************************//
    //                      Initializing and training the model                      //
    //*******************************************************************************//
    size_t input_layer = cols; // number of input neurons
    size_t output_layer = classes; // number of output neurons
    // using two hidden layers with 128 and 64 neurons
    std::vector<size_t> layers = {input_layer, 128, 64, output_layer};

    // using minibatch of size 32
    NN network(2, layers, 32);

    //  training for 10 epochs
    network.train(training_vectors, training_labels, validation_vectors, validation_labels, 10);

    //*******************************************************************************//
    //                   Evaluating the model and exporting results                  //
    //*******************************************************************************//
    
    // Compute cost value and accuracy for test data
    network.test(test_vectors, test_labels);

    // Compute particular predictios for test data and export it
    std::cout << "Exporting predictions... ";
    std::vector<int> train_predicts(input_vectors.size(), 0);
    std::vector<int> test_predicts(test_vectors.size(), 0);

    for (size_t i = 0; i < train_predicts.size(); i++) {
        train_predicts[i] = network.predict(input_vectors[i]);
    }
    for (size_t i = 0; i < test_predicts.size(); i++) {
        test_predicts[i] = network.predict(test_vectors[i]);
    }
    int exported = export_predictions(train_predicts, test_predicts);

    if (exported == 1) {
        std::cout << std::endl;
        std::cerr << "Error: Could not export the predictions!" << std::endl;
        return 1;
    }
    else {
        std::cout << "done." << std::endl;
    }

    std::chrono::high_resolution_clock::time_point timer_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = timer_end - timer_start;
    div_t elapsed_time = div(static_cast<int>(elapsed.count()), 60);
    std::cout << "Overall time is " << elapsed_time.quot << ":" << elapsed_time.rem << "." << std::endl;

    return 0;
}