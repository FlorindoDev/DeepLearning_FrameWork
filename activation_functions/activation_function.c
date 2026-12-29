#include "activation_function.h"

/*
################################################################
# RELU                                                         #
################################################################
*/

af_array relu(af_array input){
    af_array zero = 0, risultato = 0;
    dim_t dims[] = {1};

    af_constant(&zero, 0.0, 1, dims, f64);
    af_maxof(&risultato, input, zero, true);
    af_release_array(zero);

    return risultato;
}

af_array relu_derivative(af_array input){
    af_array zero = 0, maschera = 0, risultato = 0;
    dim_t dims[] = {1};

    af_constant(&zero, 0.0, 1, dims, f64);      // matrice di zeri
    af_gt(&maschera, input, zero, true);        //crea una maschera di 1 e 0
    af_cast(&risultato, maschera, f64);         //converte in f64
    af_release_array(zero);
    af_release_array(maschera);

    return risultato;
}

/*
################################################################
# SOFTMAX                                                      #
################################################################
*/

af_array softmax(af_array input, int dim){

    af_array massimi = 0, centrata = 0, esponenziali = 0;
    af_array somme = 0, risultato = 0;

    // centrata = input - massimo di ogni gruppo lungo dim (riga se dim=0, colonna se dim=1).
    // La softmax resta invariata, ma exp riceve valori <= 0 ed evita overflow.
    af_max(&massimi, input, dim);
    af_sub(&centrata, input, massimi, true); 

    af_exp(&esponenziali, centrata);
    af_sum(&somme, esponenziali, dim);
    af_div(&risultato, esponenziali, somme, true);

    af_release_array(input);
    af_release_array(massimi);
    af_release_array(centrata);
    af_release_array(esponenziali);
    af_release_array(somme);

    return risultato;

}

af_array softmax_derivative(af_array predizioni, af_array gradiente_loss){

    af_array predizioni_convertite = NULL;
    af_array prodotto = NULL;
    af_array somma = NULL;
    af_array differenza = NULL;
    af_array risultato = NULL;

    af_dtype tipo;
    af_get_type(&tipo, gradiente_loss);
    af_cast(&predizioni_convertite, predizioni, tipo);

    // prodotto = g × s
    af_mul(&prodotto, gradiente_loss, predizioni_convertite, false);

    // somma = somma(g × s) su ogni riga
    af_sum(&somma, prodotto, 1);

    // differenza = g − somma(g × s)
    // true permette di applicare la somma a ogni colonna della riga.
    af_sub(&differenza, gradiente_loss, somma, true);

    // risultato = s × (g − somma(g × s))
    af_mul(&risultato, predizioni_convertite, differenza, false);

    af_release_array(predizioni_convertite);
    af_release_array(prodotto);
    af_release_array(somma);
    af_release_array(differenza);

    return risultato;
}
