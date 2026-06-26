// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Header file for operations as matrix multiplication, activation, initialization and others.
// ################################################################################

#pragma once

#include <vector>
#include <string>

/**
 * Multiplication of values incoming to the neurons with their corresponding weights.
 * 
 * Compute kind of "matrix multiplication" of inputs and weights between two layers.
 * Using switch inner loops.
 * 
 * @param input Values incoming to the neurons in current layer.
 * @param weights Weights for all neurons in current layer.
 * @param potentials Vector where should be inner potentials stored.
 */
void multiply(const std::vector<double> input, const std::vector<std::vector<double>> &weights,
         std::vector<double> &potentials);

/**
 * Activation of all given inner potentials according to given activation function.
 * 
 * @param potentials Inner potentials of all neurons of current layer.
 * @param outputs Vector where should be activated values stored.
 * @param activation_function Name of activation function to be used.
 */
void activate(const std::vector<double> &potentials, std::vector<double> &outputs,
         std::string activation_function);

/**
 * Initialization of weights. Normal He for hidden layers, normal Xavier for output layer.
 * 
 * @param weights Weights for all hidden and output layers.
 * @param layers Vector with number of neurons for each individual layer. First one is input layer, last one output layer,
 * the rest are hidden layers.
 */
void weights_initialization(std::vector<std::vector<std::vector<double>>> &weights, std::vector<size_t> layers);

/**
 * Shuffle of training data.
 * 
 * @param training_inputs Given training vectors which are passed to the model and trained with.
 * @param training_labels Given training labels which are compared with computed outputs during training.
 */
void shuffleVectors(std::vector<std::vector<double>> &training_inputs, std::vector<std::vector<double>> &training_labels);