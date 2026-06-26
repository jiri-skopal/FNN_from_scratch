// ################################################################################
// Multi-layer perceptron for Fashion-MNIST — implemented from scratch in C++.
//
// Author: Jiří Skopal
//
// Header file for the neural network model.
//
// MLP with two hidden layers with 128 and 64 neurons. SGD with minibatch of size 32
// and Adam optimizer.
// ################################################################################

#pragma once

#include <vector>

/**
 * Class representing the model of neural network and its functionality.
 */
class NN {
    public:
        /**
         * A constructor.
         * 
         * @param hidden_layers_num Number of hidden layers.
         * @param layers Vector with number of neurons for each individual layer. First one is input layer, last one output layer,
         * the rest between them are hidden layers.
         * @param batch Number of samples in one minibatch.
         */
        NN(size_t hidden_layers_num, std::vector<size_t> layers, size_t batch);

        /**
         * Training the model.
         * 
         * Using backpropagation, SGD with minibatch of size 32 and Adam optimizer.
         * 
         * @param train_inputs Given training vectors which are passed to the model and trained with.
         * @param training_labels Given training labels which are compared with computed outputs of corresponding vectors during training.
         * @param validation_vectors Given validation vectors on which is the model evaluated after each epoch.
         * @param validation_labels Given validation labels for evaluation of the model after each epoch.
         * @param epochs Number of epochs.
         */
        void train(std::vector<std::vector<double>> &training_inputs, std::vector<std::vector<double>> &training_labels,
                std::vector<std::vector<double>> &validation_vectors, std::vector<std::vector<double>> &validation_labels, int epochs);

        /**
         * Testing the model.
         * 
         * Computes cost value and accuracy of test dataset after training is finished.
         * 
         * @param test_vectors Given test vectors on which is the model evaluated after training is finished.
         * @param test_labels Given test labels for evaluation of the model after training.
         */
        void test(const std::vector<std::vector<double>> &test_vectors, const std::vector<std::vector<double>> &test_labels);

        /**
         * Predicts the result for one given input sample. Result has range as the input data labels before preprocessing.
         *
         * @param train_input Given input sample for which is the prediction computed.
         */
        int predict(std::vector<double> train_input);
        
    private:
        // Vector with 2D vector of weights for each hidden layer and output layer, weights are stored row-wise for each neuron.
        std::vector<std::vector<std::vector<double>>> weights;
        // Vector with biases for each neuron in hidden layers and output layer.
        std::vector<std::vector<double>> biases;
        // Vector with inner potentials for each hidden layer and output layer.
        std::vector<std::vector<double>> potentials;
        // Vector with outputs for each hidden layer and output layer.
        std::vector<std::vector<double>> outputs;
        /* Delta from gradient of loss function for each of neuron. The factor from the gradient equation y_i (output of neuron in one layer lower)
           is omitted in this part, so that the computed deltas can be used in computing gradient in lower layers. */
        std::vector<std::vector<double>> deltas;
        // Gradients of loss function for each weight
        std::vector<std::vector<std::vector<double>>> gradients;
        // Gradients of loss function for each bias
        std::vector<std::vector<double>> bias_gradients;
        // Vector with accumulated gradients for each weight from previous training to introduce momentum into the SGD
        std::vector<std::vector<std::vector<double>>> prev_w_gradients;
        // Vector with accumulated gradients for each bias from previous training to introduce momentum into the SGD
        std::vector<std::vector<double>> prev_b_gradients;
        // Vector with accumulated learning rates for each weight from previous training to introduce RMSProp into the SGD
        std::vector<std::vector<std::vector<double>>> prev_learn_rates;
        // Vector with accumulated learning rates for each bias from previous training to introduce RMSProp into the SGD
        std::vector<std::vector<double>> prev_b_learn_rates;
        // Number of samples in one minibatch
        size_t mini_batch_size;

        /**
         * Forward pass.
         * 
         * Computes the forward pass of the model with given input vector.
         * 
         * @param input Given input vector which is passed to the model.
         */
        void forward_pass(std::vector<double> input);

        /**
         * Cost function.
         * 
         * Computes the cost value for given dataset. Categorical cross-entropy.
         * 
         * @param vectors Given dataset for which is the cost value computed.
         * @param labels True labels for given input vectors.
         */
        double cost_function(const std::vector<std::vector<double>> &vectors,  const std::vector<std::vector<double>> &labels);

        /**
         * Backward pass.
         * 
         * Computes the gradient of loss function with respect to each weight using backpropagation of the error. The gradients are
         * accumulated for the whole minibatch and later averaged in gradient descent.
         * 
         * @param training_label True label for given input.
         * @param input Current input vector which was forward passed.
         */
        void backward_pass(std::vector<double> training_label, std::vector<double> input);

        /**
         * Stochastic gradient descent with minibatch of size 32 and Adam optimizer.
         * 
         * Updates all weights and biases according to computed gradients in backward pass so that the error from loss function is reduced.
         * 
         * @param momentum_rate Hyperparameter for Adam. Represents momentum rate.
         * @param rmsprop_rate Hyperparameter for Adam. Represents RMSProp rate.
         * @param learning_rate_influence Hyperparameter for Adam. Represents influence of learning rate.
         * @param epsilon Hyperparameter for Adam. For not dividing by zero.
         * @param batch_counter Number of currently processed minibatches during training.
         */
        void gradient_descent(double momentum_rate, double rmsprop_rate, double learning_rate_influence, double epsilon, int batch_counter);

        /**
         * Evaluation function.
         * 
         * Computes the accuracy for given dataset and true labels.
         * 
         * @param vectors Given dataset for which is the cost value computed.
         * @param labels True labels for given input vectors.
         */
        double evaluate(const std::vector<std::vector<double>> &vectors, const std::vector<std::vector<double>> &labels);
};