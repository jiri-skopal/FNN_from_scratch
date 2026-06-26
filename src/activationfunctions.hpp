// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Header file for activation functions. Some are not currently used in this project,
// but were used sooner during solving easier tasks.
// ################################################################################

#pragma once

#include <cmath> // for exp()

/**
 * Unit step activation function.
 * 
 * If is the inner potential greater or equal to the threshold, then output is 1,
 * otherwise 0.
 * 
 * @param potentials Inner potentials of current layer to be activated.
 * @param outputs Output vector with activated inner potentials.
 */
inline void unit_step(const std::vector<double> &potentials, std::vector<double> &outputs) {
    for (size_t j = 0; j < potentials.size(); j++) {
        if (potentials[j] >= 0.0) {
            outputs[j] = 1.0;
        }
        else {
            outputs[j] = 0.0;
        }
    }
}

/**
 * Sigmoid activation function.
 * 
 * @param potentials Inner potentials of current layer to be activated.
 * @param outputs Output vector with activated inner potentials.
 */
inline void sigmoid(const std::vector<double> &potentials, std::vector<double> &outputs) {
    for (size_t j = 0; j < potentials.size(); j++) {
        outputs[j] = 1.0 / (1.0 + std::exp(-potentials[j]));
    }
}

/**
 * Derivative of sigmoid activation function.
 * 
 * @param potentials Inner potentials of current layer which are arguments of the derivation of activation function.
 * @param derivatives Output vector with values of the derivation of activation function at potentials.
 */
inline void sigmoid_derivative(const std::vector<double> &potentials, std::vector<double> &derivatives) {
    sigmoid(potentials, derivatives);
    for (size_t j = 0; j < derivatives.size(); j++) {
        derivatives[j] *= (1.0 - derivatives[j]); 
    }
}

/**
 * ReLU activation function.
 * 
 * @param potentials Inner potentials of current layer to be activated.
 * @param outputs Output vector with activated inner potentials.
 */
inline void relu(const std::vector<double> &potentials, std::vector<double> &outputs) {
    for (size_t j = 0; j < potentials.size(); j++) {
        if (potentials[j] >= 0.0) {
            outputs[j] = potentials[j];
        }
        else {
            outputs[j] = 0.0;
        }
    }
}

/**
 * Derivative of ReLU activation function. That is actually unit step function.
 * 
 * @param potentials Inner potentials of current layer which are arguments of the derivation of activation function.
 * @param derivatives Output vector with values of the derivation of activation function at potentials.
 */
inline void relu_derivative(const std::vector<double> &potentials, std::vector<double> &derivatives) {
    unit_step(potentials, derivatives);
}

 /**
 * Softmax activation function.
 * 
 * @param potentials Inner potentials of current layer to be activated.
 * @param outputs Output vector with activated inner potentials.
 */
inline void softmax(const std::vector<double> &potentials, std::vector<double> &outputs) {
    double sum_of_exp = 0.0;
    for (size_t i = 0; i < potentials.size(); i++) {
        sum_of_exp += std::exp(potentials[i]);
    }
    for (size_t j = 0; j < potentials.size(); j++) {
        outputs[j] = std::exp(potentials[j]) / sum_of_exp;
    }
}