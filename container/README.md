# container: vettori e grafo

Questa cartella contiene `vector`, un contenitore di puntatori a nodi, e il grafo usato dal framework. Per il significato dei gradienti e la visita all'indietro, vedi il [README di AutoGrad](../autograd/README.md).

## Indice

- [Vector](#vector)
- [Nodo e collegamenti](#nodo-e-collegamenti)
- [Costruzione e memoria](#costruzione-e-memoria)

## Vector

Un `vector` contiene:

| Campo | Significato |
| --- | --- |
| `nodes` | Array di puntatori a `node` |
| `size` | Capacità: quanti puntatori può contenere |
| `length` | Numero di puntatori effettivamente inseriti |

Per esempio, con `size = 4` e `length = 2`, i primi due posti sono occupati e ne restano due disponibili. Il vettore conserva i **puntatori**: non crea copie dei nodi.

| Funzione | Cosa fa |
| --- | --- |
| `create_vector(size)` | Crea un vettore vuoto con la capacità richiesta |
| `add_node(vec, nodo)` | Aggiunge un puntatore se c'è spazio; non ridimensiona e non segnala se il vettore è pieno |
| `resize_vector(vec)` | Crea un vettore di capacità doppia, copia i puntatori e libera il vecchio vettore |
| `head`, `get_index`, `head_values` | Accedono al primo nodo, a un nodo per indice o al valore del primo nodo |
| `first_different` | Restituisce il primo nodo diverso da quello passato |
| `find_by_type`, `find_by_operation` | Restituiscono il primo nodo del tipo o dell'operazione richiesti |
| `join_vectors` | Crea un vettore con gli elementi del primo seguiti da quelli del secondo, poi libera i due vettori originali |
| `left_join`, `right_join` | Copiano i puntatori in uno dei due vettori se c'è spazio |

Le funzioni di ricerca restituiscono `NULL` se non trovano un nodo. Gli indici validi vanno da `0` a `length - 1`: il controllo attuale di `get_index` non esclude correttamente tutti gli indici non validi, quindi il chiamante deve rispettare questo intervallo.

Dopo un resize, usa il puntatore restituito perché il vecchio vettore è stato liberato:

```c
vec = resize_vector(vec);
```

`resize_vector` raddoppia `size`: partendo da `size = 0`, rimane a zero. Il codice non gestisce in modo completo errori di allocazione o overflow. `join_vectors` richiede due vettori distinti; la capacità del risultato è il doppio della somma delle loro lunghezze. Queste operazioni liberano i contenitori e i loro array, **non i nodi** puntati.

## Nodo e collegamenti

Un `node` contiene un valore ArrayFire, il tipo, l'operazione, due campi per i gradienti e due vettori di collegamenti:

| Campo | Significato |
| --- | --- |
| `valore` | Matrice contenuta o prodotta dal nodo |
| `tipo` | Per esempio `TYPE_INPUT`, `TYPE_WEIGHT`, `TYPE_BIAS` o `TYPE_OP` |
| `operazione` | Per esempio `OP_MATMUL`, `OP_SUM`, `OP_RELU` o `OP_NULL` per un nodo iniziale |
| `fathers` | Nodi usati come ingressi per calcolare questo nodo |
| `childs` | Nodi che usano il valore di questo nodo |
| `gradiente_input_1`, `gradiente_input_2` | Gradienti usati dalla backpropagation; il significato dipende dall'operazione |

Per `M = X * W`, `X` e `W` sono i **padri** di `M`, mentre `M` è figlio di entrambi:

```mermaid
flowchart LR
    X["X: primo padre"] --> M["M = X × W"]
    W["W: secondo padre"] --> M
```

Nel codice, `M->fathers = [X, W]`; sia `X->childs` sia `W->childs` contengono `M`.

Nella MLP le operazioni binarie sono create con l'ingresso come primo padre e il peso o bias come secondo. ReLU, softmax e loss hanno un solo padre. I collegamenti sono vettori: la struttura non impone un limite generale di due figli; il numero di operandi dipende dall'operazione.

## Costruzione e memoria

- `alloc_node` alloca un nodo; `init_node` imposta i suoi campi. `create_val` crea un nodo per un valore iniziale.
- `add_child(padre, figlio)` aggiorna entrambi i collegamenti e crea o ingrandisce i vettori necessari.
- `add_op(sinistro, destro, target, operazione)` calcola subito il valore e crea il nodo operazione. Per le operazioni a un ingresso, `destro` è `NULL`; il target è usato dalla cross entropy.
- I vettori dei collegamenti contengono puntatori e non possiedono automaticamente i nodi collegati. Ogni nodo e i suoi array ArrayFire vanno liberati una sola volta.
- La MLP conserva nel proprio vettore pesi, bias e input. `_clear_mlp` libera le operazioni e i gradienti creati nel passo precedente; `_free_mlp` libera anche i nodi del modello.

`find_leaf` è ancora dichiarata in `graph.h`, ma al momento non ha un'implementazione in `graph.c`; la MLP passa direttamente il nodo loss a `backwards`.
