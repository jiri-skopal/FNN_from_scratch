// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Implementation of the model of the neural network and its functionality.
// ################################################################################

#include "model.hpp"
#include "operations.hpp"
#include "activationfunctions.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>

extern std::chrono::high_resolution_clock::time_point timer_start;

/* Implementation of constructor of the model. The weights are always between two layers, so we need n - 1 weights matrices,
   where n is the number of all layers, same for and outputs and potentials. */
NN::NN(size_t hidden_layers_num, std::vector<size_t> layers, size_t mini_batch) {
        for (size_t i = 0; i < hidden_layers_num + 1; i++) {

            // Initialize weights for all neurons in current layer, provisionally to zero, but later different initialization.
            std::vector<std::vector<double>> layer_weights(layers[i+1], std::vector<double>(layers[i], 0.0));
            weights.push_back(layer_weights);

            // Initialize biases for all neurons in current layer, biases initialized to zero.
            std::vector<double> layer_biases(layers[i+1], 0.0);
            biases.push_back(layer_biases);

            // Initialize inner potentials for all neurons in current layer.
            std::vector<double> layer_potentials(layers[i+1], 0.0);
            potentials.push_back(layer_potentials);

            // Initialize outputs from all neurons in current layer.
            std::vector<double> layer_outputs(layers[i+1], 0.0);
            outputs.push_back(layer_outputs);

            // Initialize deltas for each neuron in current layer.
            std::vector<double> layer_deltas(layers[i+1], 0.0);
            deltas.push_back(layer_deltas);

            // Initialize gradients for each weight in current layer
            std::vector<std::vector<double>> layer_gradients(layers[i+1], std::vector<double>(layers[i], 0.0));
            gradients.push_back(layer_gradients);

            // Initialize gradients for each bias in current layer
            std::vector<double> layer_bias_gradients(layers[i+1], 0.0);
            bias_gradients.push_back(layer_bias_gradients);

            // Accumulated gradients for each weight in current layer for momentum
            std::vector<std::vector<double>> layer_prev_w_gradients(layers[i+1], std::vector<double>(layers[i], 0.0));
            prev_w_gradients.push_back(layer_prev_w_gradients);

            // Accumulated gradients for each bias in current layer for momentum
            std::vector<double> layer_prev_b_gradients(layers[i+1], 0.0);
            prev_b_gradients.push_back(layer_prev_b_gradients);

            // Accumulated learning rates for each weight in current layer for RMSProp
            std::vector<std::vector<double>> layer_prev_learn_rate(layers[i+1], std::vector<double>(layers[i], 0.0));
            prev_learn_rates.push_back(layer_prev_learn_rate);

            // Accumulated learning rates for each bias in current layer for RMSProp
            std::vector<double> layer_prev_b_learn_rate(layers[i+1], 0.0);
            prev_b_learn_rates.push_back(layer_prev_b_learn_rate);
        }
        mini_batch_size = mini_batch;

        // HE and Glorot initialization of weights
        weights_initialization(weights, layers);
}


/* Implementation of training phase of the model by using backpropagation, SGD with minibatch and Adam optimizer. */
void NN::train(std::vector<std::vector<double>> &training_inputs, std::vector<std::vector<double>> &training_labels,
            std::vector<std::vector<double>> &validation_vectors, std::vector<std::vector<double>> &validation_labels, int epochs) {

    // Hyperparameters for Adam optimizer
    double momentum_rate = 0.9;
    double rmsprop_rate = 0.999;
    double learning_rate_influence = 0.001;
    double epsilon = 0.00000001;

    std::chrono::high_resolution_clock::time_point timestamp;
    std::cout << "Starting training..." << std::endl;

    // Counting number of processed minibatches for computing corrected bias during SGD with Adam optimizer
    int batch_counter = 1;

    for (int e = 0; e < epochs; e++) {
        std::cout << "------------------------------------------------------" << std::endl;

        // Shuffle the training set for randomness in SGD
        shuffleVectors(training_inputs, training_labels);

        // Editing weights and biases during training by SGD
        for (size_t batch = 0; batch < (training_inputs.size() / mini_batch_size); batch++) {

            // Accumulate the gradients for the whole minibatch during backpropagation and then use it in gradient descent
            for (size_t t = batch * mini_batch_size; t < ((batch + 1) * mini_batch_size); t++) {
                forward_pass(training_inputs[t]);
                backward_pass(training_labels[t], training_inputs[t]);
            }

            gradient_descent(momentum_rate, rmsprop_rate, learning_rate_influence, epsilon, batch_counter);
            batch_counter++;            
        }

        // After each epoch computing cost of training set + duration of computation
        double cost = cost_function(training_inputs, training_labels);
        timestamp = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = timestamp - timer_start;
        div_t elapsed_time = div(static_cast<int>(elapsed.count()), 60);
        std::cout << "After " << e << " epochs: Train cost is " << cost << ". Time is " << elapsed_time.quot << ":"
             << elapsed_time.rem << "." << std::endl;

        // After each epoch also computing cost and accuracy of validation set
        cost = cost_function(validation_vectors, validation_labels);
        double accuracy = evaluate(validation_vectors, validation_labels);

        std::cout << "Validation set: Cost is " << cost << ". Accuracy is " << accuracy << "." << std::endl;
    }

    std::cout << "------------------------------------------------------" << std::endl;

    // Concatenating training and validation set for evaluation of whole input dataset after training finished
    validation_vectors.insert(validation_vectors.end(), training_inputs.begin(), training_inputs.end());
    validation_labels.insert(validation_labels.end(), training_labels.begin(), training_labels.end());

    // Computing cost and accuracy of the whole input dataset set
    double cost = cost_function(validation_vectors, validation_labels);
    double accuracy = evaluate(validation_vectors, validation_labels) * 100.0;
    std::cout << "Finished training." << std::endl;
    std::cout << "Training set: Cost is " << cost << ". Accuracy is " << accuracy << " %." << std::endl;
}


/* Implentation of function which evaluates and test the trained model on test dataset. */
void NN::test(const std::vector<std::vector<double>> &test_vectors, const std::vector<std::vector<double>> &test_labels) {
    double cost = cost_function(test_vectors, test_labels);
    double accuracy = evaluate(test_vectors, test_labels) * 100.0;
    std::cout << "Test set: Cost is " << cost << ". Accuracy is " << accuracy << " %." << std::endl;
}


/* Implementation of one forward pass of the model with one given sample. */
void NN::forward_pass(std::vector<double> input) {
    // From input layer to first hidden layer, using ReLU activation function.
    multiply(input, weights[0], potentials[0]);
    activate(potentials[0], outputs[0], "relu");
    // From first hidden layer to second hidden layer, using ReLU activation function.
    multiply(outputs[0], weights[1], potentials[1]);
    activate(potentials[1], outputs[1], "relu");
    // From second hidden layer to output layer, using Softmax activation function.
    multiply(outputs[1], weights[2], potentials[2]);
    activate(potentials[2], outputs[2], "softmax");
}


/* Implementation of one backward pass of the model. Starting in output layer and going down to the first hidden layer,
   gradually computing gradients in current layer. The gradients are accumulated during processing of whole minibatch
   and later avegared in gradient descent. */
void NN::backward_pass(std::vector<double> training_label, std::vector<double> input) {
    for (int k = static_cast<int>(outputs.size() - 1); k >= 0; k--) {

        // output layer - uses derivation of softmax
        if (k == static_cast<int>(outputs.size() - 1)) {
            for (size_t i = 0; i < outputs[k].size(); i++) {
                /* Gradient without the factor from the gradient equation y_i (output of neuron in one layer lower),
                   so that the computed deltas can be used in computing gradient in lower layers. */
                deltas[k][i] = outputs[k][i] - training_label[i];
                
                // Bias do not care about outputs from layer lower, because their input is always bias unit equal to one
                bias_gradients[k][i] += deltas[k][i];
                for (size_t j = 0; j < gradients[k][i].size(); j++) {
                    gradients[k][i][j] += deltas[k][i] * outputs[k-1][j];
                }
            }

        }
        // hidden layers - uses derivation of ReLU
        else {
            std::vector<double> derivatives(potentials[k].size(), 0.0);
            relu_derivative(potentials[k], derivatives);

            for (size_t i = 0; i < outputs[k].size(); i++) {
                // Accumulates the error from deltas and weights in layers above  
                double error = 0.0;                
                for (size_t j = 0; j < deltas[k+1].size(); j++) {
                    error += deltas[k+1][j] * weights[k+1][j][i];
                }
                /* Gradient without the factor from the gradient equation y_i (output of neuron in one layer lower),
                   so that the computed deltas can be used in computing gradient in lower layers. */
                deltas[k][i] = error * derivatives[i];

                // Bias do not care about outputs from layer lower, because their input is always bias unit equal to one
                bias_gradients[k][i] += deltas[k][i];
                for (size_t j = 0; j < gradients[k][i].size(); j++) {
                    if (k != 0) {
                        gradients[k][i][j] += deltas[k][i] * outputs[k-1][j];
                    }
                    // first hidden layer - outputs from layer lower are particular values of input data vector
                    else {
                        gradients[k][i][j] += deltas[k][i] * input[j];
                    }
                }
            }
        }
        /* After computing forward pass and getting the outputs, it is necessary to set inner potentials to their default values => biases.
           During matrix multiplication the inner potentials are NOT overwritten as there is for cycle with addition. So all inner potentials
           should be set to zero before next forward pass, so we can take advantage of this running loop and already set the potentials to
           value of corresponding biases and then we dont have to add the biases during the matrix multiplication in next forward pass. */
        for (size_t j = 0; j < potentials[k].size(); j++) {
                potentials[k][j] = biases[k][j];
            }
    }
}


/* Implementation of Stochastic gradient descent with minibatch of size 32 and Adam optimizer. The accumulated gradients from backpropagations are
   averaged. The SGD for weights and biases is the same, but if differs in gradients computation, so it has to be seperated. */
void NN::gradient_descent(double momentum_rate, double rmsprop_rate, double learning_rate_influence, double epsilon, int batch_counter) {
    for (size_t k = 0; k < weights.size(); k++) {

        for (size_t i = 0; i < weights[k].size(); i++) {

            for (size_t j = 0; j < weights[k][i].size(); j++) {
                /* Incorporate all accumulated previous gradients and learning rates of weights from previous minibatches to make use of Momentum and RMSProp in Adam
                   optimizer. The current accumulated gradient from last minibatch is averaged. */
                prev_w_gradients[k][i][j] = momentum_rate * prev_w_gradients[k][i][j] + (1.0 - momentum_rate) * (gradients[k][i][j] / mini_batch_size);
                prev_learn_rates[k][i][j] = rmsprop_rate * prev_learn_rates[k][i][j] + (1.0 - rmsprop_rate) * (std::pow(gradients[k][i][j] / mini_batch_size, 2.0));

                /* Calculate corrected biases for momentum and learning rate so that the very first one minibatches have the right and big influence on weights change. */
                double bias_corrected_momentum = prev_w_gradients[k][i][j] / (1 - std::pow(momentum_rate, batch_counter));
                double bias_corrected_learn_rate = prev_learn_rates[k][i][j] / (1 - std::pow(rmsprop_rate, batch_counter));

                // Updating the particular weights
                weights[k][i][j] -= learning_rate_influence * (bias_corrected_momentum / (std::sqrt(bias_corrected_learn_rate) + epsilon));

                // Set gradient of each weight to zero, so that it is prepared to start accumulating gradients of another minibatch
                gradients[k][i][j] = 0.0;
            }

            /* Incorporate all accumulated previous gradients and learning rates of biases from previous minibatches to make use of Momentum and RMSProp in Adam
               optimizer. The current accumulated gradient from last minibatch is averaged. */
            prev_b_gradients[k][i] = momentum_rate * prev_b_gradients[k][i] + (1.0 - momentum_rate) * (bias_gradients[k][i] / mini_batch_size);
            prev_b_learn_rates[k][i] = rmsprop_rate * prev_b_learn_rates[k][i] + (1.0 - rmsprop_rate) * (std::pow(bias_gradients[k][i] / mini_batch_size, 2.0));

            /* Calculate corrected biases for momentum and learning rate so that the very first one minibatches have the right and big influence on biases change. */
            double bias_corrected_momentum = prev_b_gradients[k][i] / (1 - std::pow(momentum_rate, batch_counter));
            double bias_corrected_learn_rate = prev_b_learn_rates[k][i] / (1 - std::pow(rmsprop_rate, batch_counter));

            // Updating the biases.
            biases[k][i] -= learning_rate_influence * (bias_corrected_momentum / (std::sqrt(bias_corrected_learn_rate) + epsilon));

            // Set gradient of each bias to zero, so that it is prepared to start accumulating gradients of another minibatch
            bias_gradients[k][i] = 0.0;
        }
    }
}


/* Implementation of cost function for any dataset (training, validation, test). Categorical cross-entropy.
Firstly is done forward pass after which are inner potentials set to corresponding initial biases of neurons so
that the network would be ready for another forward pass. After that is computed cost value as categorical cross-entropy. */
double NN::cost_function(const std::vector<std::vector<double>> &vectors, const std::vector<std::vector<double>> &labels) {
    
    std::vector<std::vector<double>> predicts(vectors.size(), std::vector<double>(labels[0].size(), 0.0));

    for (size_t t = 0; t < vectors.size(); t++) {
        forward_pass(vectors[t]);
        for (size_t i = 0; i < potentials.size(); i ++) {
            for (size_t j = 0; j < potentials[i].size(); j++) {
                potentials[i][j] = biases[i][j];
            }
        }
        predicts[t] = outputs.back();
    }

    double cost = 0.0;
    for (size_t i = 0; i < predicts.size(); i++) {
        for (size_t j = 0; j < predicts[i].size(); j++) {
            cost += (labels[i][j] * std::log(predicts[i][j]));
        }
    }
    return (cost * (-1.0 / vectors.size()));
}


/* Implementation of evaluation function for any dataset (training, validation, test). Accuracy.
Firstly is done forward pass after which are inner potentials set to corresponding initial biases of neurons so
that the network would be ready for another forward pass. After that is computed evaluation as accuracy. */
double NN::evaluate(const std::vector<std::vector<double>> &vectors, const std::vector<std::vector<double>> &labels) {

    std::vector<std::vector<double>> predicts(vectors.size(), std::vector<double>(labels[0].size(), 0.0));

    for (size_t t = 0; t < vectors.size(); t++) {
        forward_pass(vectors[t]);
        for (size_t i = 0; i < potentials.size(); i ++) {
            for (size_t j = 0; j < potentials[i].size(); j++) {
                potentials[i][j] = biases[i][j];
            }
        }
        predicts[t] = outputs.back();
    }

    double correct_predictions = 0.0;
    for (size_t i = 0; i < predicts.size(); i++) {
        // Get the particular category from one-hot encoded result
        int label = std::distance(predicts[i].begin(), std::max_element(predicts[i].begin(), predicts[i].end()));
        if (labels[i][label] == 1.0) {
            correct_predictions++;
        }
    }
    return correct_predictions / labels.size();
}


/* Implentation of function for prediction of one given sample. */
int NN::predict(std::vector<double> train_input) {
    // After computing forward pass and getting the outputs, it is necessary to set inner potentials to their default values => biases.
    forward_pass(train_input);
    for (size_t i = 0; i < potentials.size(); i ++) {
        for (size_t j = 0; j < potentials[i].size(); j++) {
            potentials[i][j] = biases[i][j];
        }
    }
    // Get the particular category from one-hot encoded result
    int label = std::distance(outputs.back().begin(), std::max_element(outputs.back().begin(), outputs.back().end()));
    return label;
}