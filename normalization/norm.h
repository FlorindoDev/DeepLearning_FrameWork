#ifndef NORM_HEADER
    #define NORM_HEADER 0
    #include "../general.h"

    // Un token per riga; epsilon = 1e-5. Il chiamante rilascia il risultato.
    af_array rms_norm(af_array to_norm);

    // Input [token, d]; risultato [token, d, d], senza parametri allenabili.
    // L'input resta valido; il chiamante rilascia il risultato.
    af_array rms_norm_derivative(af_array input);


#endif
