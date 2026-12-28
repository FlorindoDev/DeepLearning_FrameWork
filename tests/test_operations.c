#include "test_common.h"
#include "../optimizers/optimizer.h"
#include <math.h>
#include <stdio.h>

void test_operations(void){
    test_begin("ReLU e derivata");
    const double values[] = {-2, 0, 1, 3};
    const double expected_relu[] = {0, 0, 1, 3};
    const double expected_derivative[] = {0, 0, 1, 1};
    af_array input = test_array(values, 2, 2);
    af_array output = relu(input);
    af_array derivative = relu_derivative(input);
    test_array_close(output, expected_relu, 2, 2, "ReLU");
    test_array_close(derivative, expected_derivative, 2, 2, "derivata ReLU");
    af_release_array(output); af_release_array(derivative); af_release_array(input);
    test_pass("4 valori, inclusi numeri negativi e zero.");

    test_begin("Softmax e Jacobiana");
    const double scores[] = {1, 2, 2, 0};
    const double targets[] = {1, 0, 0, 1};
    double p0 = 1.0 / (1.0 + exp(1.0));
    double p1 = 1.0 / (1.0 + exp(-2.0));
    double expected_p[] = {p0, p1, 1.0-p0, 1.0-p1};
    double expected_ce[] = {-1.0/(2*p0), 0, 0, -1.0/(2*(1-p1))};
    double expected_loss = -(log(p0) + log(1-p1)) / 2;
    af_array probabilities = softmax(test_array(scores, 2, 2), 1);
    af_array jacobian = softmax_derivative(probabilities);
    test_array_close(probabilities, expected_p, 2, 2, "softmax");
    dim_t dims[4];
    test_assert(af_get_dims(&dims[0], &dims[1], &dims[2], &dims[3], jacobian) == AF_SUCCESS, "forma Jacobiana");
    test_assert(dims[0] == 2 && dims[1] == 2 && dims[2] == 2, "forma Jacobiana");
    double actual_j[8];
    test_assert(af_get_data_ptr(actual_j, jacobian) == AF_SUCCESS, "lettura Jacobiana");
    for(int n = 0; n < 2; n++) for(int i = 0; i < 2; i++) for(int j = 0; j < 2; j++){
        double expected = expected_p[n + 2*i] * ((i == j ? 1.0 : 0.0) - expected_p[n + 2*j]);
        test_close(actual_j[n + 2*i + 4*j], expected, TEST_TOLERANCE, "Jacobiana softmax");
    }
    test_micro("Jacobiana softmax: tutti gli 8 valori");
    af_release_array(jacobian);
    test_pass("Probabilità e 8 valori della Jacobiana per 2 esempi.");

    test_begin("Cross entropy e derivata");
    af_array target = test_array(targets, 2, 2);
    af_array loss = cross_entropy(probabilities, target);
    af_array loss_gradient = cross_entropy_derivative(probabilities, target);
    test_array_close(loss, &expected_loss, 1, 1, "cross entropy");
    test_array_close(loss_gradient, expected_ce, 2, 2, "derivata cross entropy");
    af_release_array(loss_gradient); af_release_array(loss);
    af_release_array(target); af_release_array(probabilities);
    test_pass("Loss media e gradiente delle probabilità per 2 esempi.");

    test_begin("Aggiornamento SGD");
    double weights[] = {1, 2}, grad[] = {0.5, -1}, expected_weights[] = {0.95, 2.1};
    af_array weight = test_array(weights, 1, 2), gradient = test_array(grad, 1, 2);
    sgd(&weight, gradient, 0.1);
    test_array_close(weight, expected_weights, 1, 2, "SGD");
    af_release_array(weight); af_release_array(gradient);
    test_pass("2 parametri aggiornati con learning rate 0.1.");
}
