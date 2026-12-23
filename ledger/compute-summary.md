# Costi, tempi e memoria

| Modello | Finestra registrata training (ore) | Picco allocato osservato (GiB) | Picco riservato (GiB) | Costo noto |
|---|---:|---:|---:|---|
| Baseline fornita | 10,580 | 19,25 | — | — |
| MLP3328 | 11,28, dichiarate | 20,05, dichiarato | — | — |
| MLP3584 | 17,521, segmenti riusciti | 21,1 | — | — |
| Gated Bigram | 21,752, segmenti riusciti | 21 | — | — |
| Nonuniform MLP | 20,130, finestre launcher | 20,804 | 22,980 | USD 3,94557 stimati per training + USD 0,04340 per evaluation |

Le finestre hanno definizioni diverse. I valori non sono misure di GPU busy time o fatture. I costi complessivi, inclusi tentativi non misurati, setup, idle, storage e trasferimenti, rimangono sconosciuti. Vedere il ledger e l'addendum MLP3328 per interruzione per esaurimento credito, fallimenti Gated Bigram e MLP3584, preparazione fallita e diagnostica Nonuniform.
