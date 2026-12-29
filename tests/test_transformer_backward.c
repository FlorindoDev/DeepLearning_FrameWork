#include "test_common.h"
#include "../models/Transformer/Transformer.h"
#include <math.h>
#include <stdio.h>

static void set_values(node* parameter, const double* values, dim_t rows, dim_t cols){
    af_array replacement = test_array(values, rows, cols);
    af_release_array(parameter->valore);
    parameter->valore = replacement;
}

static double evaluate_loss(transformer* model, af_array target){
    node* output = forward_transformer(model);
    af_array loss = cross_entropy(output->valore, target);
    double value = 0;
    test_assert(loss && af_get_scalar(&value, loss) == AF_SUCCESS, "lettura loss Transformer");
    af_release_array(loss);
    return value;
}

void test_transformer_backward(void){
    test_begin("Transformer post-norm: gradienti del grafo completo");
    double x[] = {0.8, 0.3, 0.2, 0.7};
    double wq[] = {0.7, 0.2, 0.1, 0.6};
    double wk[] = {0.4, 0.3, 0.2, 0.8};
    double wv[] = {0.9, 0.1, 0.3, 0.7};
    double gamma1[] = {1.1, 0.9};
    double wh[] = {0.6, 0.2, 0.1, 0.5, 0.3, 0.4};
    double bh[] = {0.2, 0.1, 0.3};
    double w_mlp_output[] = {0.4, 0.3, 0.2, 0.1, 0.5, 0.6};
    double b_mlp_output[] = {0.2, 0.1};
    double gamma2[] = {0.8, 1.2};
    double wo[] = {0.4, -0.3, 0.1, 0.5, -0.2, 0.6};
    double bo[] = {0.1, -0.2, 0.3};
    const double labels[] = {1, 0, 0, 0, 0, 1};
    int hidden[] = {3};
    af_array input = test_array(x, 2, 2);
    af_array target = test_array(labels, 2, 3);
    transformer* model = init_transformer_graph(input, hidden, 1, 3);

    node* params[] = {
        get_index(model->attention, 3), get_index(model->attention, 0),
        get_index(model->attention, 1), get_index(model->attention, 2),
        get_index(model->layer_norm, 0), get_index(model->mlp, 0),
        get_index(model->mlp, 1), get_index(model->mlp, 2),
        get_index(model->mlp, 3), get_index(model->layer_norm, 1),
        get_index(model->output_projection, 0), get_index(model->output_projection, 1)
    };
    double* values[] = {x, wq, wk, wv, gamma1, wh, bh, w_mlp_output, b_mlp_output, gamma2, wo, bo};
    const char* names[] = {"input", "Wq", "Wk", "Wv", "gamma attenzione",
                           "peso nascosto", "bias nascosto", "peso uscita",
                           "bias uscita", "gamma MLP", "W_o", "b_o"};
    const int rows[] = {2, 2, 2, 2, 1, 2, 1, 3, 1, 1, 2, 1};
    const int cols[] = {2, 2, 2, 2, 2, 3, 3, 2, 2, 2, 3, 3};
    const int groups = (int)(sizeof params / sizeof params[0]);
    double analytic[12][6] = {{0}};
    int valid[12] = {0}, errors = 0;

    for(int group = 0; group < groups; group++)
        set_values(params[group], values[group], rows[group], cols[group]);
    node* output = forward_transformer(model);
    node* loss = add_op(output, NULL, target, OP_CROSS_ENTROPY);
    node* roots[] = {loss};
    vector leafs = {.nodes = roots, .size = 1, .length = 1};
    backwards(&leafs, target);
    for(int group = 0; group < groups; group++){
        af_array gradient = params[group]->gradiente_input_1;
        dim_t d0, d1, d2, d3;
        valid[group] = gradient &&
            af_get_dims(&d0, &d1, &d2, &d3, gradient) == AF_SUCCESS &&
            d0 == rows[group] && d1 == cols[group] && d2 == 1 && d3 == 1 &&
            af_get_data_ptr(analytic[group], gradient) == AF_SUCCESS;
    }

    const double step = 1e-6, tolerance = 2e-6;
    for(int group = 0; group < groups; group++){
        double max_error = 0, worst_analytic = 0, worst_numerical = 0;
        int worst_index = 0;
        for(int i = 0; i < rows[group] * cols[group]; i++){
            values[group][i] += step;
            set_values(params[group], values[group], rows[group], cols[group]);
            double plus = evaluate_loss(model, target);
            values[group][i] -= 2*step;
            set_values(params[group], values[group], rows[group], cols[group]);
            double minus = evaluate_loss(model, target);
            values[group][i] += step;
            set_values(params[group], values[group], rows[group], cols[group]);
            double numerical = (plus - minus) / (2*step);
            if(valid[group]){
                double error = fabs(analytic[group][i] - numerical);
                if(!isfinite(error)) max_error = INFINITY;
                else if(error > max_error){
                    max_error = error;
                    worst_index = i;
                    worst_analytic = analytic[group][i];
                    worst_numerical = numerical;
                }
            }
        }
        if(!valid[group]){
            printf("    [ERRORE] %s: gradiente assente o forma errata\n", names[group]);
            errors++;
        }else if(max_error > tolerance){
            printf("    [ERRORE] %s[%d]: analitico %.9g, numerico %.9g, errore %.6g\n",
                   names[group], worst_index, worst_analytic, worst_numerical, max_error);
            errors++;
        }else{
            printf("    [OK] %s: errore massimo %.2e\n", names[group], max_error);
        }
    }
    train_transformer(CROSS_ENTROPY, target, model);
    double updated[6];
    test_assert(af_get_data_ptr(updated, model->output_projection->nodes[0]->valore) == AF_SUCCESS, "lettura proiezione aggiornata");
    int changed = 0;
    for(int i = 0; i < 6; i++) changed |= fabs(updated[i] - wo[i]) > 1e-12;
    test_assert(changed, "aggiornamento di W_o");
    double updated_bias[3];
    test_assert(af_get_data_ptr(updated_bias, model->output_projection->nodes[1]->valore) == AF_SUCCESS, "lettura bias aggiornato");
    changed = 0;
    for(int i = 0; i < 3; i++) changed |= fabs(updated_bias[i] - bo[i]) > 1e-12;
    test_assert(changed, "aggiornamento di b_o");
    free_transformer(model);
    af_release_array(input);
    af_release_array(target);
    test_assert(errors == 0, "gradienti Transformer post-norm");
    test_pass("Gradienti di input, attenzione, MLP, gamma, W_o e b_o verificati con differenze finite.");
}
