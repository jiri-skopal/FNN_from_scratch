// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Header file for functionality around data loading, preprocessing and exporting.
// ################################################################################

#pragma once

#include <string>
#include <vector>

/**
 * Loads input vectors from the data file.
 * 
 * The loaded vectors are stored in 2D vector, row-wise and as doubles. In normalization process all values
 * of input samples are divided by its maximal possible, that means by 255, so that all values are in range [0,1].
 * 
 * @param filename Relative path to the data file.
 * @param data 2D vector where are the loaded vectors stored.
 * @param rows Number of samples.
 * @param cols Length of one sample./Number of values in one sample.
 */
int load_vectors(const std::string &filename, std::vector<std::vector<double>> &data, int rows, int cols);

/**
 * Loads correspoding result labels for input vectors from the data file.
 * 
 * The loaded labels are stored in 2D vector. Row-wise Labels are one-hot encoded.
 * 
 * @param filename Relative path to the data file.
 * @param data 2D vector where are the loaded labels stored.
 * @param rows Number of samples.
 */
int load_labels(const std::string &filename, std::vector<std::vector<double>> &data, int rows);

/**
 * Randomly split the input data to seperate training and validation sets in ratio 8:2.
 * 
 * @param input_vectors All loaded input data vectors.
 * @param input_labels All loaded input data labels for corresponding vectors.
 * @param training_vectors 80 % of all input vectors are set as training set.
 * @param training_labels 80 % of all input labels are set as training set.
 * @param validation_vectors 20 % of all input vectors are set as validation set.
 * @param validation_labels 20 % of all input labels are set as validation set.
 */
void shuffle_split(const std::vector<std::vector<double>> &input_vectors, const std::vector<std::vector<double>> &input_labels,
                std::vector<std::vector<double>> &training_vectors, std::vector<std::vector<double>> &training_labels,
                std::vector<std::vector<double>> &validation_vectors, std::vector<std::vector<double>> &validation_labels);

/**
 * Export predicted labels for training set and for test set to desired .csv files.
 * 
 * @param train_predicts Predictions for all training data (training set + validation set).
 * @param test_predicts Predictions for all test data.
 */
int export_predictions(const std::vector<int> &train_predicts, const std::vector<int> &test_predicts);