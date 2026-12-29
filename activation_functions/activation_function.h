#ifndef ACTIVATION_FUNCTION_HEADER
    #define ACTIVATION_FUNCTION_HEADER 0
    #include "../general.h"

    // L'input resta valido; il chiamante rilascia il risultato.
    af_array relu(af_array input);
    // In zero si usa la convenzione derivata = 0.
    af_array relu_derivative(af_array input);

    /*
        dim = 0: normalizza ogni colonna; dim = 1: ogni riga.
        Restituisce un nuovo array, oppure NULL in caso di errore.
    */
    af_array softmax(af_array input, int dim);

    // Predizioni softmax e gradiente in arrivo: [campioni, classi], con softmax per riga.
    // Restituisce il gradiente rispetto all'input della softmax, con la stessa forma
    // e lo stesso tipo del gradiente in arrivo, senza costruire la Jacobiana.
    // Gli input restano validi; il chiamante rilascia il risultato.
    af_array softmax_derivative(af_array predizioni, af_array gradiente_loss);

#endif
