#include "models/MLP/MLP.h"
#include "data/mnist_loader.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

#define MNIST_FEATURES 784
#define MNIST_CLASSES 10
#define HIDDEN_NEURONS 64
#define DEFAULT_EPOCHS 5
#define DEFAULT_BATCH_SIZE 1
#define DEFAULT_TRAIN_EXAMPLES 60000
#define DEFAULT_TEST_EXAMPLES 10000

static int positive_number(const char* text, int* value){
    char* end = NULL;
    long parsed = strtol(text, &end, 10);
    if(*text == '\0' || *end != '\0' || parsed <= 0 || parsed > INT_MAX) return 0;
    *value = (int)parsed;
    return 1;
}

static int evaluate(vector* model, const mnist_data* data, const char* name){
    node* input_node = model->nodes[model->length - 1];
    af_array training_input = input_node->valore;
    input_node->valore = data->input;

    node* output = forward_mlp(model, RELU, SOFTMAX);
    af_array loss = cross_entropy(output->valore, data->target);
    double* predictions = malloc((size_t)data->count * MNIST_CLASSES * sizeof *predictions);
    double loss_value = 0;
    int ok = predictions != NULL && loss != NULL &&
             af_get_scalar(&loss_value, loss) == AF_SUCCESS &&
             af_get_data_ptr(predictions, output->valore) == AF_SUCCESS;

    if(ok){
        int correct = 0;
        for(int row = 0; row < data->count; row++){
            int best = 0;
            for(int c = 1; c < MNIST_CLASSES; c++){
                if(predictions[row + (size_t)c * data->count] >
                   predictions[row + (size_t)best * data->count]) best = c;
            }
            if(best == data->labels[row]) correct++;
        }
        printf("  %s - Loss: %.4f  |  Accuratezza: %.2f%% (%d/%d esempi corretti)\n",
               name, loss_value, 100.0 * correct / data->count, correct, data->count);
    }else{
        fprintf(stderr, "[!] Impossibile valutare il modello\n");
    }

    free(predictions);
    if(loss != NULL) af_release_array(loss);
    _clear_mlp(model);
    input_node->valore = training_input;
    return ok;
}

int main(int argc, char** argv){
    int epochs = DEFAULT_EPOCHS, batch_size = DEFAULT_BATCH_SIZE;
    int train_limit = DEFAULT_TRAIN_EXAMPLES, test_limit = DEFAULT_TEST_EXAMPLES;
    if(argc > 5 || (argc > 1 && !positive_number(argv[1], &epochs)) ||
       (argc > 2 && !positive_number(argv[2], &batch_size)) ||
       (argc > 3 && !positive_number(argv[3], &train_limit)) ||
       (argc > 4 && !positive_number(argv[4], &test_limit))){
        fprintf(stderr, "Uso: %s [epoche] [batch_size] [esempi_train] [esempi_test]\n", argv[0]);
        return EXIT_FAILURE;
    }

    mnist_data training = {0}, test = {0};
    if(!mnist_load("train", train_limit, &training)) return EXIT_FAILURE;
    if(!mnist_load("t10k", test_limit, &test)){
        mnist_free(&training);
        return EXIT_FAILURE;
    }

    af_set_seed(42);
    int layers[] = {MNIST_FEATURES, HIDDEN_NEURONS, MNIST_CLASSES};
    vector* model = init_graph(&layers[1], 2, training.input);
    printf("MNIST: %d esempi di training, %d di test\n", training.count, test.count);
    printf("MLP: %d -> %d -> %d | epoche: %d | batch: %d\n",
           layers[0], layers[1], layers[2], epochs, batch_size);

    int ok = 1;
    for(int epoch = 0; epoch < epochs; epoch++){
        train_loop(CROSS_ENTROPY, training.target, model, RELU, 1, batch_size);
        printf("Epoca %d/%d\n", epoch + 1, epochs);
        if(!evaluate(model, &training, "Training") || !evaluate(model, &test, "Test")){
            ok = 0;
            break;
        }
    }

    _free_mlp(model);
    mnist_free(&training);
    mnist_free(&test);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
