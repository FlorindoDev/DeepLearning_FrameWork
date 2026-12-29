# container: vettori e grafo

Nel grafo ogni nodo conserva una matrice ArrayFire. Per seguire il calcolo di `X × W`, parti dal nodo prodotto e leggi i suoi `fathers` per trovare gli operandi. Per sapere quali operazioni riutilizzano quel prodotto, segui i suoi `childs`. Entrambi gli elenchi usano lo stesso contenitore di puntatori, `vector`.

## Indice

- [Vector](#vector)
- [Nodo e collegamenti](#nodo-e-collegamenti)
- [Significato dei gradienti](#significato-dei-gradienti)
- [Esempio di utilizzo dei nodi](#esempio-di-utilizzo-dei-nodi)
- [Costruzione e memoria](#costruzione-e-memoria)
- [Pulizia e rilascio del grafo](#pulizia-e-rilascio-del-grafo)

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
| `pop_head(vec)` | Rimuove e restituisce il primo nodo, spostando gli altri a sinistra; restituisce `NULL` se il vettore è vuoto |
| `quicksort(vec, left, right)` | Ordina i nodi nell'intervallo indicato per `gradients_to_be_received` crescente |
| `first_different` | Restituisce il primo nodo diverso da quello passato |
| `find_by_type`, `find_by_operation` | Restituiscono il primo nodo del tipo o dell'operazione richiesti |
| `join_vectors` | Crea un vettore con gli elementi del primo seguiti da quelli del secondo, poi libera i due vettori originali |
| `left_join`, `right_join` | Copiano i puntatori in uno dei due vettori se c'è spazio |

Le funzioni di ricerca restituiscono `NULL` se non trovano un nodo. Gli indici validi vanno da `0` a `length - 1`.

Dopo un resize, usa il puntatore restituito perché il vecchio vettore è stato liberato:

```c
vec = resize_vector(vec);
```

`resize_vector` raddoppia `size`. `join_vectors` richiede due vettori distinti; la capacità del risultato è il doppio della somma delle loro lunghezze. Queste operazioni liberano i contenitori e i loro array, **non i nodi** puntati.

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
| `gradients_to_be_received` | Contatore dei contributi ancora attesi durante il backward |
| `in_queue` | Segnala che il nodo è stato inserito nella coda del backward |

Per `M = X * W`, `X` e `W` sono i **padri** di `M`, mentre `M` è figlio di entrambi:

```mermaid
flowchart LR
    X["X: primo padre"] --> M["M = X × W"]
    W["W: secondo padre"] --> M
```

Nel codice, `M->fathers = [X, W]`; sia `X->childs` sia `W->childs` contengono `M`.

Nella MLP le operazioni binarie sono create con l'ingresso come primo padre e il peso o bias come secondo. ReLU, softmax e loss hanno un solo padre. I collegamenti sono vettori: la struttura non impone un limite generale di due figli; il numero di operandi dipende dall'operazione.

## Significato dei gradienti

Per leggere un gradiente, parti dall’operazione che lo ha calcolato. Se `M = X × W`, dopo il backward `M->gradiente_input_1` contiene il contributo per `X` e `M->gradiente_input_2` quello per `W`. La posizione segue l’ordine dei padri in `add_op`. Se altre operazioni usano `X`, ciascuna conserva il proprio contributo finché il backward li raccoglie.

Indicando con `L` la loss, con `Y` il valore del nodo operazione e con `G = dL/dY` il gradiente che arriva dal nodo successivo, i campi hanno questo significato:

| Operazione del nodo | `gradiente_input_1` | `gradiente_input_2` |
| --- | --- | --- |
| `OP_MATMUL`, `Y = A * B` | Gradiente rispetto al padre sinistro `A`: `G * Bᵀ` | Gradiente rispetto al padre destro `B`: `Aᵀ * G` |
| `OP_MUL`, `Y = A ⊙ B` | `G ⊙ B` | `G ⊙ A` |
| `OP_DIV`, `Y = A / B` | Gradiente rispetto al numeratore `A`: `G / B` | Gradiente rispetto al denominatore `B`: `-G * A / B²` |
| `OP_SUM`, `Y = A + B` | `G`, propagato verso il primo padre `A` | Non viene riempito; nel caso della MLP il gradiente del bias `B` è calcolato visitando il nodo bias, sommando `G` sulle righe del batch |
| `OP_TRANSPOSE`, `Y = Aᵀ` | Gradiente rispetto ad `A`: `Gᵀ` | Non usato |
| `OP_RELU`, `Y = ReLU(A)` | Gradiente rispetto ad `A`: `G` moltiplicato elemento per elemento per la derivata di ReLU | Non usato |
| `OP_RMSNORM`, `Y = RMSNorm(A)` | Gradiente rispetto ad `A`, calcolato direttamente da `A` e `G` senza costruire la Jacobiana | Non usato |
| `OP_SOFTMAX`, `Y = softmax(A)` | Gradiente rispetto ai logits `A`, calcolato direttamente da `Y` e `G` senza costruire la Jacobiana | Non usato |
| `OP_CROSS_ENTROPY`, `Y = L` | Gradiente della loss rispetto alle predizioni `A`: `-target / (N * A)`, con `N` numero di esempi | Non usato; il target è un argomento della loss, non un nodo padre |
| `OP_NULL` | Per input, pesi e bias, gradiente rispetto al valore del nodo, secondo le ipotesi descritte sotto | Non usato per questi nodi |

Per esempio, se `Y = A * B` è un prodotto tra scalari con `A = 2`, `B = 3` e dalla parte successiva del grafo arriva `G = 4`, il nodo `Y` contiene `gradiente_input_1 = 12` per `A` e `gradiente_input_2 = 8` per `B`. Il gradiente rispetto al valore di `Y` è invece `4`: in questo nodo i due campi conservano i gradienti dei suoi **padri**, non quello del suo risultato.

Per i nodi `TYPE_INPUT` e `TYPE_WEIGHT`, il backward somma i contributi dei figli nel loro `gradiente_input_1`, scegliendo per ciascun figlio il campo corrispondente alla posizione del padre. Per `TYPE_BIAS` somma anche sulle righe.

## Esempio di utilizzo dei nodi

Supponendo di avere già gli array ArrayFire `x`, `w` e `target` con dimensioni compatibili, si può costruire un grafo e leggere i gradienti dopo il backward:

```c
#include "container/graph.h"
#include "container/vector.h"
#include "container/graph_cleanup.h"
#include "autograd/backpropagation.h"

// x: [campioni, feature], w: [feature, classi], target: [campioni, classi]
node* input = create_val(x, TYPE_INPUT);
node* peso = create_val(w, TYPE_WEIGHT);
vector* iniziali = create_vector(2);
add_node(iniziali, input);
add_node(iniziali, peso);
node* prodotto = add_op(input, peso, NULL, OP_MATMUL);
node* predizioni = add_op(prodotto, NULL, NULL, OP_SOFTMAX);
node* loss = add_op(predizioni, NULL, target, OP_CROSS_ENTROPY);

node* nodi_finali[] = {loss};
vector foglie = {.nodes = nodi_finali, .size = 1, .length = 1};
backwards(&foglie, target);

// Gradienti rispetto agli ingressi del prodotto:
af_array grad_input = prodotto->gradiente_input_1; // dL/dx
af_array grad_peso = prodotto->gradiente_input_2;   // dL/dw

// Nei nodi iniziali il primo campo contiene il gradiente del loro valore:
af_array grad_input_nodo = input->gradiente_input_1; // dL/dx
af_array grad_peso_nodo = peso->gradiente_input_1;  // dL/dw

// Dopo aver usato i gradienti, libera il grafo e il vettore iniziali.
free_graph(iniziali);
```

Gli ultimi quattro `af_array` sono riferimenti ai campi dei nodi, non copie indipendenti: dopo `free_graph` non sono più utilizzabili. Il vettore `foglie` è locale e non possiede i nodi. Nell'esempio `create_val` usa gli handle `x` e `w` direttamente: `free_graph` li rilascia; il `target` resta invece di proprietà del chiamante. Per conservare un handle dell'input o del peso, passane uno trattenuto con `af_retain_array`.

## Costruzione e memoria

- `alloc_node` alloca un nodo; `init_node` imposta i suoi campi. `create_val` crea un nodo per un valore iniziale.
- `add_child(padre, figlio)` aggiorna entrambi i collegamenti e crea o ingrandisce i vettori necessari.
- `add_op(sinistro, destro, target, operazione)` calcola subito il valore e crea il nodo operazione. Per le operazioni a un ingresso, `destro` è `NULL`; il target è usato dalla cross entropy. Per `OP_RMSNORM`, `destro` è il parametro `γ`: viene creato un nodo di normalizzazione seguito dal prodotto per `γ`.
- I vettori dei collegamenti contengono puntatori e non possiedono automaticamente i nodi collegati. Ogni nodo e i suoi array ArrayFire vanno liberati una sola volta.
- Per l'uso dei vettori nei modelli e la loro liberazione, consulta il [README dei modelli](../models/README.md).

La MLP passa direttamente il nodo loss a `backwards`.

## Pulizia e rilascio del grafo

Il modulo [graph_cleanup](graph_cleanup.h) fornisce due funzioni condivise dalla MLP e dal Transformer:

| Funzione | Cosa fa |
| --- | --- |
| `clear_graph(graph)` | Percorre i figli dei nodi nel vettore, libera i nodi raggiungibili non presenti nel vettore, i gradienti e i collegamenti. Conserva i nodi del vettore e i loro valori, azzerando anche `in_queue` e `gradients_to_be_received`. |
| `free_graph(graph)` | Esegue `clear_graph` e libera anche i nodi nel vettore, i loro valori e il vettore stesso. Il vettore deve essere allocato dinamicamente. |

Passa un vettore con una sola voce per ciascun nodo iniziale da conservare. La pulizia avviene in due passaggi.

1. `clear_graph` copia i puntatori iniziali in un elenco di lavoro e lo estende seguendo i figli. Prima di aggiungere un figlio verifica se il puntatore è già presente. Così un nodo raggiunto da due rami compare una sola volta.
2. Solo dopo aver raccolto i nodi, rilascia gradienti e collegamenti. Per i nodi aggiunti durante la visita rilascia anche il valore ArrayFire e il nodo stesso.

Questo ordine conta nel Transformer. Il risultato della prima RMSNorm alimenta sia la MLP sia la seconda somma residuale. Per pulire tutto il forward in una sola visita, il modello riunisce i nodi persistenti di attenzione, MLP e normalizzazione. Al passo successivo ritrova i pesi aggiornati e ricostruisce le operazioni. [Implementazione della pulizia](graph_cleanup.c)

Dopo `clear_graph` puoi riutilizzare i nodi iniziali. Per conservare il valore di un nodo temporaneo oltre la pulizia, trattieni prima un handle con `af_retain_array` e rilascialo dopo l'uso.
