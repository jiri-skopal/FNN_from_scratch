// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Implementation for operations as matrix multiplication, activation of neurons and others.
// ################################################################################

#include "operations.hpp"
#include "activationfunctions.hpp"
#include <unordered_map>
#include <random>
#include <iostream>
#include <algorithm>

/* Implementation of "matrix multiplication" which computes inner potentials of given layer, using switched inner loops.
   Corresponding biases are already present in the vector of potentials before the beginning of this calculation. */
void multiply(const std::vector<double> input, const std::vector<std::vector<double>> &weights, std::vector<double> &potentials) {

    for (size_t i = 0; i < input.size(); i++) {
        for (size_t j = 0; j < weights.size(); j++) {
            potentials[j] += weights[j][i] * input[i];
        }
    }
}

/* Implementation of activation of the inner potentials according to given activation function. */ 
void activate(const std::vector<double> &potentials, std::vector<double> &outputs, std::string activation_function) {
    
    std::unordered_map<std::string, void(*)(const std::vector<double> &potentials, std::vector<double> &outputs)> functions {
        {"unit", unit_step},
        {"sigmoid", sigmoid},
        {"relu", relu},
        {"softmax", softmax}
    };

    auto activation = functions.find(activation_function);
    activation->second(potentials, outputs);
}

/* Implementation of weights initialization. Using normal He initialization for hidden layers because of using ReLU activation function and
   Glorot (normal Xavier) initialization for output layer because of Softmax activation. Going through each hidden + output layer. Set the
   weights according to number of input neurons to the layer and output neuros from the layer by the normal Xavier initialization in output
   layer. Set the weights according to number of input neurons by the normal He initialization in hidden layer. Biases are initialized on 0. */
void weights_initialization(std::vector<std::vector<std::vector<double>>> &weights, std::vector<size_t> layers) {

    // Using Mersenne Twister pseudo-random generator
    std::random_device seed_generator;
    std::mt19937 num_generator(seed_generator());

    for (size_t k = 1; k < layers.size(); k++) {
        // Creation of specific normal distribution for each layer with weights
        size_t inputs_num = layers[k-1]; // number of input neurons to current layer
        size_t outputs_num = k < (layers.size()-1) ? 0 : layers[k]; /* number of output neurons in current layer (0 for He initialization in 
        hidden layers, real number of output neurons in hidden layers for Normal Xavier initialization) */
        double stddev = std::sqrt(2.0/(inputs_num+outputs_num));
        std::normal_distribution<> normal_dist(0, stddev);

        // Initialization of the weights from current layer with created distribution, biases are already set to 0.0 and kept like that
        for (size_t i = 0; i < layers[k]; i++) {
            for (size_t j = 0; j < layers[k-1]; j++) {
                weights[k-1][i][j] = normal_dist(num_generator);
                
            }
        }
    }
}

/* Implementation of shuffling training data. Training vectors and labels are put into corresponding pairs and these are then shuffle for easy
   manipulation so that the corresponding training pairs are preserved, in the end are the pairs divided and put back into the original vectors. */
void shuffleVectors(std::vector<std::vector<double>> &training_inputs, std::vector<std::vector<double>> &training_labels) {

    std::vector<std::pair<std::vector<double>, std::vector<double>>> pairs(training_inputs.size());
    for (size_t i = 0; i < pairs.size(); i++) {
        pairs[i] = {training_inputs[i], training_labels[i]};
    }

    // Using Mersenne Twister pseudo-random generator
    std::random_device seed_generator;
    std::mt19937 num_generator(seed_generator());
    
    std::shuffle(pairs.begin(), pairs.end(), num_generator);

    for (size_t i = 0; i < pairs.size(); i++) {
        training_inputs[i] = pairs[i].first;
        training_labels[i] = pairs[i].second;
    }
}