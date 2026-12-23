# Dati originali dei grafici

- `validation.csv`: eventi trainer e punto finale della valutazione indipendente. I rombi marcano gli endpoint indipendenti archiviati. La croce MLP3328 indica il punto arrotondato riportato sul branch.
- `training.csv`: eventi train con candidate count, LR e stadio. I pannelli distinguono sampled e full softmax. MLP3328 ha pannello vuoto perché manca il JSONL.
- `benchmarks.csv`: metrica ufficiale in percentuale per ciascun modello/task. Le barre tratteggiate sono valori arrotondati pubblicati dal branch MLP3328.
- Le linee verticali indicano inizio mix (1.499.955.200 token) e fine fase stabile (2.099.937.280). La linea orizzontale in validazione indica la CE del controllo.

Rigenera i PNG con Python e Matplotlib 3.10.8, eseguendo `python tools/plot_results.py` dalla radice. I JSON originali sono in `experiments/`, i JSONL in `logs/`.
