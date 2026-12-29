#include "test_common.h"
#include "../optimizers/optimizer.h"
#include <math.h>
#include <stdio.h>

void test_operations(void){
    test_begin("RMSNorm");
    const double tokens[] = {3, 0, 1, -4, 0, 1};
    const double expected_norm[] = {3 / sqrt(12.5 + 1e-5), 0, 1 / sqrt(1 + 1e-5),
                                    -4 / sqrt(12.5 + 1e-5), 0, 1 / sqrt(1 + 1e-5)};
    af_array token_array = test_array(tokens, 3, 2);
    af_array normalized = rms_norm(token_array);
    test_assert(normalized != NULL, "creazione RMSNorm");
    test_array_close(normalized, expected_norm, 3, 2, "RMSNorm per token");
    test_array_close(token_array, tokens, 3, 2, "input RMSNorm invariato");
    const double rms_incoming[] = {0.5, -1.0, 0.3, 2.0, 0.7, -0.8};
    af_array rms_g = test_array(rms_incoming, 3, 2);
    af_array rms_gradient = rms_norm_derivative(token_array, rms_g);
    test_assert(rms_gradient != NULL, "creazione gradiente RMSNorm");
    dim_t rms_dims[4];
    test_assert(af_get_dims(&rms_dims[0], &rms_dims[1], &rms_dims[2], &rms_dims[3], rms_gradient) == AF_SUCCESS &&
                rms_dims[0] == 3 && rms_dims[1] == 2 && rms_dims[2] == 1 && rms_dims[3] == 1,
                "forma gradiente RMSNorm");
    double rms_values[6];
    test_assert(af_get_data_ptr(rms_values, rms_gradient) == AF_SUCCESS, "lettura gradiente RMSNorm");
    const double h = 1e-7;
    for(int n = 0; n < 3; n++) for(int j = 0; j < 2; j++){
        double plus[] = {tokens[n], tokens[n + 3]};
        double minus[] = {tokens[n], tokens[n + 3]};
        plus[j] += h;
        minus[j] -= h;
        double rp = sqrt((plus[0]*plus[0] + plus[1]*plus[1])/2 + 1e-5);
        double rm = sqrt((minus[0]*minus[0] + minus[1]*minus[1])/2 + 1e-5);
        double fp = (rms_incoming[n]*plus[0] + rms_incoming[n + 3]*plus[1]) / rp;
        double fm = (rms_incoming[n]*minus[0] + rms_incoming[n + 3]*minus[1]) / rm;
        test_close(rms_values[n + 3*j], (fp - fm)/(2*h), 1e-6, "gradiente RMSNorm");
    }
    test_array_close(token_array, tokens, 3, 2, "input RMSNorm invariato dopo derivata");
    test_array_close(rms_g, rms_incoming, 3, 2, "gradiente in arrivo RMSNorm invariato");
    test_micro("Gradiente RMSNorm: differenze finite per tutti i token");
    af_release_array(rms_gradient);
    af_release_array(rms_g);
    af_release_array(normalized);
    af_release_array(token_array);
    test_pass("Righe distinte, valori negativi e token nullo.");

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

    test_begin("Softmax e gradiente");
    const double scores[] = {1, 2, 2, 0};
    const double targets[] = {1, 0, 0, 1};
    double p0 = 1.0 / (1.0 + exp(1.0));
    double p1 = 1.0 / (1.0 + exp(-2.0));
    double expected_p[] = {p0, p1, 1.0-p0, 1.0-p1};
    double expected_ce[] = {-1.0/(2*p0), 0, 0, -1.0/(2*(1-p1))};
    double expected_loss = -(log(p0) + log(1-p1)) / 2;
    af_array probabilities = softmax(test_array(scores, 2, 2), 1);
    test_array_close(probabilities, expected_p, 2, 2, "softmax");
    const double incoming[] = {1.0, -0.5, -2.0, 3.0};
    af_array incoming_gradient = test_array(incoming, 2, 2);
    af_array softmax_gradient = softmax_derivative(probabilities, incoming_gradient);
    test_assert(softmax_gradient != NULL, "creazione gradiente softmax");
    dim_t dims[4];
    test_assert(af_get_dims(&dims[0], &dims[1], &dims[2], &dims[3], softmax_gradient) == AF_SUCCESS &&
                dims[0] == 2 && dims[1] == 2 && dims[2] == 1 && dims[3] == 1,
                "forma gradiente softmax");
    double actual[4];
    test_assert(af_get_data_ptr(actual, softmax_gradient) == AF_SUCCESS, "lettura gradiente softmax");
    for(int n = 0; n < 2; n++) for(int j = 0; j < 2; j++){
        double plus[] = {scores[n], scores[n + 2]};
        double minus[] = {scores[n], scores[n + 2]};
        plus[j] += h;
        minus[j] -= h;
        double ep0 = exp(plus[0]), ep1 = exp(plus[1]);
        double em0 = exp(minus[0]), em1 = exp(minus[1]);
        double fp = (incoming[n] * ep0 + incoming[n + 2] * ep1) / (ep0 + ep1);
        double fm = (incoming[n] * em0 + incoming[n + 2] * em1) / (em0 + em1);
        test_close(actual[n + 2*j], (fp - fm) / (2*h), 1e-6, "gradiente softmax");
    }
    test_array_close(probabilities, expected_p, 2, 2, "predizioni softmax invariate");
    test_array_close(incoming_gradient, incoming, 2, 2, "gradiente in arrivo invariato");
    test_micro("Gradiente softmax confrontato con differenze finite");
    af_release_array(softmax_gradient);
    af_release_array(incoming_gradient);
    test_pass("Probabilità e gradiente per 2 esempi.");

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
