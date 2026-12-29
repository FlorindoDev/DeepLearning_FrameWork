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

af_array rms_norm_derivative(af_array x, af_array g){
    af_dtype tipo;
    af_get_type(&tipo, g);

    af_array x_convertito = NULL;
    af_array quadrati = NULL, media_quadrati = NULL;
    af_array epsilon = NULL, somma = NULL, r = NULL;
    af_array gx = NULL, media_gx = NULL;
    af_array r_quadrato = NULL, r_cubo = NULL;
    af_array primo_termine = NULL, secondo_termine = NULL;
    af_array prodotto = NULL, risultato = NULL;

    dim_t dimensione = 1;

    af_cast(&x_convertito, x, tipo);

    af_mul(&quadrati, x_convertito, x_convertito, false);
    af_mean(&media_quadrati, quadrati, 1);
    af_constant(&epsilon, 1e-5, 1, &dimensione, tipo);
    af_add(&somma, media_quadrati, epsilon, true);
    af_sqrt(&r, somma);

    af_mul(&gx, g, x_convertito, false);
    af_mean(&media_gx, gx, 1);

    af_div(&primo_termine, g, r, true);

    af_mul(&r_quadrato, r, r, false);
    af_mul(&r_cubo, r_quadrato, r, false);
    af_mul(&prodotto, x_convertito, media_gx, true);
    af_div(&secondo_termine, prodotto, r_cubo, true);

    // gradiente_x = primo termine - secondo termine.
    af_sub(&risultato, primo_termine, secondo_termine, false);

    af_release_array(x_convertito);
    af_release_array(quadrati);
    af_release_array(media_quadrati);
    af_release_array(epsilon);
    af_release_array(somma);
    af_release_array(r);
    af_release_array(gx);
    af_release_array(media_gx);
    af_release_array(r_quadrato);
    af_release_array(r_cubo);
    af_release_array(primo_termine);
    af_release_array(prodotto);
    af_release_array(secondo_termine);
    return risultato;
}