#ifndef VECTOR_HEADER
    #define VECTOR_HEADER 0
    #include "../general.h"
    #include "graph.h"
    
    typedef struct node node;
    
    typedef struct vector{
        node** nodes;
        int size;
        int length;
    } vector;


    /*
    ################################################################
    # CREAZIONE E RIDIMENSIONAMENTO                                #
    ################################################################
    */
    vector* create_vector(int size);
    vector* resize_vector(vector* vec);

    /*
    ################################################################
    # INSERIMENTO DEI NODI                                         #
    ################################################################
    */

    void add_node(vector* vec, node* node);

    //ordina secondo il numero di gradienti che deve ancora ricevere
    void quicksort(vector* vec, int left, int right);

    /*
    ################################################################
    # ACCESSO AI NODI                                              #
    ################################################################
    */
    int isEmpty(vector* vec);
    node* head(vector* vec);
    node* pop_head(vector* vec);
    node* get_index(vector* vec, int index);
    node* first_different(vector* vec, node* excluded);
    node* find_by_type(vector* vec, int type);
    node* find_by_operation(vector* vec, op operation);
    af_array head_values(vector* vec);

    /*
    ################################################################
    # UNIONE DEI VETTORI                                           #
    ################################################################
    */
    vector* join_vectors(vector* vec1, vector* vec2);
    void left_join(vector* vec1, vector* vec2);
    void right_join(vector* vec1, vector* vec2);



#endif
