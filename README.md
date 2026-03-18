Questo progetto realizza un'analisi completa su un dataset immobiliare (`Housing.csv`) con l'obiettivo di classificare le abitazioni in base alle loro caratteristiche, applicando e confrontando diversi algoritmi di Machine Learning.

Il dataset viene caricato, analizzato e ripulito: vengono rimosse le colonne non rilevanti, le variabili categoriche (es. `yes`/`no`) vengono codificate numericamente tramite `LabelEncoder`, e le feature vengono standardizzate con `StandardScaler`.
Vengono prodotte visualizzazioni univariate (istogrammi, grafici a torta) e bivariate (boxplot, grafici a barre, heatmap di correlazione) per comprendere la distribuzione dei dati e le relazioni tra le variabili.
I modelli vengono addestrati e valutati su 20 iterazioni con split train/test (80/20), con tuning degli iperparametri tramite `GridSearchCV`:
- Regressione Logistica
- SVM  Lineare
- SVM Polinomiale
- SVM con kernel radiael
Per ogni modello vengono calcolati accuratezza, precisione, tasso di misclassificazione e matrice di confusione media, con relativi intervalli di confidenza al 95%.
Viene eseguito il test di Shapiro-Wilk per verificare la normalità della distribuzione del campione di training, supportato da boxplot e QQ-plot.

`Python` · `scikit-learn` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `scipy`
