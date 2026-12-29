#include "norm.h"

af_array rms_norm(af_array to_norm){
    af_array quadrati = 0, media = 0, epsilon = 0, somma = 0;
    af_array radice = 0, risultato = 0;
    af_dtype tipo;
    dim_t dimensione = 1;

    af_get_type(&tipo, to_norm);
    af_mul(&quadrati, to_norm, to_norm, false);
    af_mean(&media, quadrati, 1);
    af_constant(&epsilon, 1e-5, 1, &dimensione, tipo);
    af_add(&somma, media, epsilon, true);
    af_sqrt(&radice, somma);
    af_div(&risultato, to_norm, radice, true);

    af_release_array(quadrati);
    af_release_array(media);
    af_release_array(epsilon);
    af_release_array(somma);
    af_release_array(radice);

    return risultato;
}

af_array rms_norm_derivative(af_array input){
    dim_t dims[4];
    af_dtype tipo;
    af_get_dims(&dims[0], &dims[1], &dims[2], &dims[3], input);
    af_get_type(&tipo, input);

    af_array quadrati = 0, media = 0, epsilon = 0, somma = 0, radice = 0;
    af_array normalizzato = 0, normalizzato_j = 0, prodotto = 0, scala = 0;
    af_array prodotto_scalato = 0, identita = 0, delta = 0, differenza = 0, risultato = 0;
    dim_t scalare[] = {1};
    dim_t forma_identita[] = {dims[1], dims[1]};
    dim_t forma_delta[] = {1, dims[1], dims[1]};

    // J[i,j] = (delta[i,j] - (x[i]/r)*(x[j]/r)/d) / r.
    af_mul(&quadrati, input, input, false);
    af_mean(&media, quadrati, 1);
    af_constant(&epsilon, 1e-5, 1, scalare, tipo);
    af_add(&somma, media, epsilon, true);
    af_sqrt(&radice, somma);
    af_div(&normalizzato, input, radice, true);
    af_reorder(&normalizzato_j, normalizzato, 0, 2, 1, 3);
    af_mul(&prodotto, normalizzato, normalizzato_j, true);
    af_constant(&scala, 1.0 / (double)dims[1], 1, scalare, tipo);
    af_mul(&prodotto_scalato, prodotto, scala, true);
    af_identity(&identita, 2, forma_identita, tipo);
    af_moddims(&delta, identita, 3, forma_delta);
    af_sub(&differenza, delta, prodotto_scalato, true);
    af_div(&risultato, differenza, radice, true);

    af_release_array(quadrati);
    af_release_array(media);
    af_release_array(epsilon);
    af_release_array(somma);
    af_release_array(radice);
    af_release_array(normalizzato);
    af_release_array(normalizzato_j);
    af_release_array(prodotto);
    af_release_array(scala);
    af_release_array(prodotto_scalato);
    af_release_array(identita);
    af_release_array(delta);
    af_release_array(differenza);
    return risultato;
}
