# AutoGrad: backpropagation

Questo modulo calcola i gradienti della loss risalendo il grafo. La struttura dei nodi e dei collegamenti è descritta nel [README di container](../container/README.md); per usare MLP e Transformer, consulta il [README dei modelli](../models/README.md).

## Indice

- [Come leggere il grafo](#come-leggere-il-grafo)
- [Esempio: grafo di forward della MLP](#esempio-grafo-di-forward-della-mlp)
- [Esempio: grafo di backward della MLP](#esempio-grafo-di-backward-della-mlp)
- [Come si usa](#come-si-usa)

## Come leggere il grafo

Nel forward, i dati scorrono dagli ingressi verso la loss. Nel backward si percorrono i collegamenti nella direzione opposta.

Se `X` alimenta sia la proiezione `Q` sia la connessione residuale, ciascun ramo contribuisce a `dL/dX`. Per raccogliere un contributo si guarda quale operando del figlio corrisponde a `X`. Il backward somma i contributi prima di applicare la derivata locale. Nel Transformer anche le proiezioni `K` e `V` contribuiscono al gradiente dello stesso input.

## Esempio: grafo di forward della MLP

L'esempio segue il [grafo della MLP classica](../tests/README.md#grafo-1-mlp-classica), con un livello nascosto e uno di uscita. `X` è l'input, `W1` e `W2` sono i pesi, `B1` e `B2` i bias, `H` l'uscita della ReLU, `P` le predizioni e `L` la loss. Per le dimensioni delle matrici, vedi le [convenzioni del progetto](../README.md#matrici-e-convenzioni).

Per esempio, con due campioni e una rete `2 → 3 → 2`, puoi seguire il forward guardando la forma dopo ogni operazione.

| Passaggio | Operazione | Forma del risultato |
| --- | --- | --- |
| Primo livello | `X × W1 + B1` | `2 × 3` |
| Attivazione nascosta | `H = ReLU(X × W1 + B1)` | `2 × 3` |
| Punteggi delle classi | `A2 = H × W2 + B2` | `2 × 2` |
| Probabilità | `P = softmax(A2)` per riga | `2 × 2` |
| Errore medio | `L = cross_entropy(P, target)` | Scalare |

## Esempio: grafo di backward della MLP

Partendo dalla loss `L`, il backward visita i nodi nella direzione delle frecce e calcola i gradienti per i loro ingressi:

```mermaid
flowchart LR
    L["Loss L"] -->|"dL/dP"| P["Softmax P"]
    P -->|"dL/dA2"| A2["Somma A2"]
    A2 -->|"dL/dM2"| M2["Prodotto M2"]
    A2 -->|"somma sul batch"| B2["Bias B2"]
    M2 -->|"dL/dH"| H["ReLU H"]
    M2 -->|"dL/dW2"| W2["Peso W2"]
    H -->|"dL/dA1"| A1["Somma A1"]
    A1 -->|"dL/dM1"| M1["Prodotto M1"]
    A1 -->|"somma sul batch"| B1["Bias B1"]
    M1 -->|"dL/dX"| X["Input X"]
    M1 -->|"dL/dW1"| W1["Peso W1"]
```

## Come si usa

`backwards(foglie, target)` riceve il vettore dei nodi finali. Nel training la sola foglia passata alla funzione è la cross entropy, insieme allo stesso target usato nel forward.

1. Il backward calcola `dL/dP` a partire da probabilità e target. La softmax usa una formula diretta per applicare la propria derivata a questo gradiente, senza costruire la Jacobiana.
2. Ogni operazione raccoglie i contributi dei figli con `sum_child_gradients`. Per esempio, se `M2 = H × W2` riceve il gradiente `G`, salva `G × W2ᵀ` per `H` e `Hᵀ × G` per `W2`. Per un bias condiviso, il nodo bias somma i contributi sulle righe.
3. Per stabilire l'ordine di visita, la funzione mantiene una coda separata dal vettore del chiamante. Dopo ogni operazione decrementa il contatore dei padri e ordina la coda per numero di contributi ancora attesi. Il flag `in_queue` evita inserimenti ripetuti.
4. Alla fine della visita i contatori vengono azzerati. I gradienti restano nei nodi, dove SGD può leggerli prima della pulizia del grafo.

Per costruire la loss e recuperare i due gradienti del prodotto in C, segui [l'esempio completo](../container/README.md#esempio-di-utilizzo-dei-nodi). L'implementazione della visita e delle derivate locali si trova in [backpropagation.c](backpropagation.c).

Ogni passo di training costruisce un nuovo grafo di operazioni. Prima di ripetere il forward, i modelli rilasciano gradienti e nodi temporanei del passo precedente.

Per la softmax, indicando con `P` le probabilità e con `G` il gradiente in arrivo, il gradiente dei logits è `P ⊙ (G - somma(G ⊙ P))`, con la somma sulle colonne di ogni riga. Per RMSNorm, con input `X` e `r = sqrt(media(X²) + 1e-5)`, il gradiente è `G / r - X ⊙ media(G ⊙ X) / r³`, con le medie sulle feature di ogni riga. Anche questo calcolo evita di costruire la Jacobiana nel backward; `rms_norm_derivative` rimane disponibile separatamente per calcolarla e verificarla nei test.
