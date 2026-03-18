# -*- coding: utf-8 -*-
"""
Created on Thu Jan 11 21:16:33 2024

@author: simob
"""

from sklearn import preprocessing
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV #Tuning Dei parametri
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score #Matrice Di Confusione
from sklearn.linear_model import LogisticRegression #Regressione Lineare
from sklearn.svm import SVC
from sklearn import svm
from scipy import stats
from random import shuffle
from sklearn.metrics import precision_score, accuracy_score,confusion_matrix, ConfusionMatrixDisplay


# CARICA DEL DATASET
df = pd.read_csv('Housing.csv')

# PRE-PROCESSING

# Durante questa fase il dataset verrà controllato e ripulito da tutti i valori 
# corrotti o non funzionali allo scopo del progetto

# Utiliziamo la funzione describe la quale ci fornisce una visione generale sui
# dati del dataset

print(df.shape)
df.info()
df.describe()

# Notiamo che non sono presenti valori NaN, abbiamo due tipologie di Dati e non
# è necessario alcun Sampling in quanto le osservazioni sono gia in numero ridotto (545)

df = df.drop(columns = ['hotwaterheating'])
df.to_csv('Progetto aggiornato2.csv', index = False)

# eliminazione valori NaN (non necessario in quanto non sono presenti valori NaN)
# df = df.dropna()

# Al posto di 'yes' e 'no' inseriamo valori 1 o 0 per semplificare l'utilizzo 
# di questi parametri
 
label_encoder = preprocessing.LabelEncoder()
df['mainroad'] = label_encoder.fit_transform(df['mainroad'])

label_encoder = preprocessing.LabelEncoder()
df['morethan5m'] = label_encoder.fit_transform(df['morethan5m'])

label_encoder = preprocessing.LabelEncoder()
df['guestroom'] = label_encoder.fit_transform(df['guestroom'])

label_encoder = preprocessing.LabelEncoder()
df['basement'] = label_encoder.fit_transform(df['basement'])

label_encoder = preprocessing.LabelEncoder()
df['airconditioning'] = label_encoder.fit_transform(df['airconditioning'])

label_encoder = preprocessing.LabelEncoder()
df['prefarea'] = label_encoder.fit_transform(df['prefarea'])

# Al posto di 'furnished', 'semi-furnished', 'unfurnished' inseriamo valori 0,1,2
furnishingstatus_mapping = {'furnished': 0, 'semi-furnished': 1, 'unfurnished': 2}
df['furnishingstatus'] = df['furnishingstatus'].map(furnishingstatus_mapping)

# Salviamo le modifiche del dataset
df.to_csv('Progetto aggiornato5.csv', index = False )

print(df.shape)
df.info()
df.describe()

# Controllo di outlier tramite boxplot
df.boxplot(by=['bathrooms'], column=['price'],color='k')
plt.axline([5,df['price'].mean()],slope=0,color='g')
plt.title('Distribuzione del valore di bathrooms in relazione al prezzo')
plt.xlabel('bathrooms')
plt.ylabel('price')
plt.show()

df.boxplot(by=['bathrooms'], column=['area'],color='k')
plt.axline([5,df['area'].mean()],slope=0,color='g')
plt.title('Distribuzione del valore di bathrooms in relazione all area')
plt.xlabel('bathrooms')
plt.ylabel('area feet3')
plt.show()

df.boxplot(by=['bedrooms'], column=['area'],color='k')
plt.axline([5,df['area'].mean()],slope=0,color='g')
plt.title('Distribuzione del valore di bedrooms in relazione all area')
plt.xlabel('bedrooms')
plt.ylabel('area feet3')
plt.show()
# 

df.boxplot(by=['bedrooms'], column=['price'],color='k')
plt.axline([5,df['price'].mean()],slope=0,color='g')
plt.title('Distribuzione del valore di bedrooms in relazione al prezzo')
plt.xlabel('bedrooms')
plt.ylabel('price 10m')
plt.show()

df.boxplot(by=['stories'], column=['price'],color='k')
plt.axline([5,df['price'].mean()],slope=0,color='g')
plt.title('Distribuzione del valore di stories in relazione al prezzo')
plt.xlabel('stories')
plt.ylabel('price 10m')
plt.show()

df.boxplot(by=['stories'], column=['area'],color='k')
plt.axline([5,df['area'].mean()],slope=0,color='g')
plt.title('Distribuzione del valore di stories in relazione all area')
plt.xlabel('stories')
plt.ylabel('area feet3')
plt.show()


# Dall'analisi degli outliers tramite i boxplot notiamo che tendenzialmente 
# all'aumentare dei valori di bathrooms, bedrooms e stories corrisponde la crescita di prezzo
# Credo che ogni outlier in questo caso sia importante,in quanto determinate 
# combinazioni di caratteristiche della casa, possono far variare di molto 
# il prezzo dalla media, denotando outliers sani di cui bisogna tener conto.

# EXPLORATORY DATA ANALYSIS

# UNIVARIATI
# Analizzo tramite istogrammi e grafici a torta, alcuni parametri che 
# utilizzerò successivamente per la parte di Machine Learning

plt.hist(df['bedrooms'],bins = 30, edgecolor='black', color='purple')
plt.title('Istogramma bedrooms')
plt.xlabel('Valori')
plt.ylabel('Frequenza')
plt.show()

count = df['bedrooms'].value_counts()
plt.pie(count , labels = ['3','2','4','5','6','1'])
plt.title('Valori camere da letto')
plt.show()

plt.hist(df['bathrooms'],bins = 30, edgecolor='black', color='purple')
plt.title('Istogramma bathrooms')
plt.xlabel('Valori')
plt.ylabel('Frequenza')
plt.show()

count = df['bathrooms'].value_counts()
plt.pie(count ,labels = ['1','2','3','4'])
plt.title('Valori Bathrooms')
plt.show()

count = df['airconditioning'].value_counts()
plt.pie(count , labels = ['no','yes'])
plt.title('Valori airconditioning')
plt.show()

count = df['prefarea'].value_counts()
plt.pie(count , labels = ['no','yes'], colors=['purple','y'])
plt.title('Valori area preferenziale')
plt.show()

count = df['furnishingstatus'].value_counts()
plt.pie(count , labels = ['semi-furnished','unfurnished','furnished'])
plt.title('Valori arredamento')
plt.show()

count = df['guestroom'].value_counts()
plt.pie(count , labels = ['no','yes'])
plt.title('Valori guestroom')
plt.show()

count = df['mainroad'].value_counts()
plt.pie(count , labels = ['yes','no'])
plt.title('Valori case in strada principale')
plt.show()

count = df['basement'].value_counts()
plt.pie(count , labels = ['no','yes'])
plt.title('Valori basement')
plt.show()

# BIVARIATI
# Metto in relazione più variabili per ottenere un'idea ancora più dettagliata
# dei dati che ho a disposizione, per poi vedere che influenza avranno sulla 
# variabile dipendente

dfMainroad = df[df['mainroad']==1]
dfSiParking = df[df['parking']>0]
df3Bedrooms = df[df['bedrooms']>3]
df2Stories = df[df['stories']>2]

# Case in Mainroad in PrefArea
count = dfMainroad['prefarea'].value_counts()
plt.bar(['out PrefArea', 'in PrefArea'], count, color = 'gray', edgecolor ='black')
plt.title('Case in Mainroad in PrefArea')
plt.show()

# Case con parcheggio in Mainroad
count = dfSiParking['mainroad'].value_counts()
plt.bar(['in Mainroad', 'out Mainroad'], count, color = 'gray', edgecolor = 'black')
plt.title('Case con parcheggio in Mainroad')
plt.show()

# Case con parcheggio in PrefArea
count = dfSiParking['prefarea'].value_counts()
plt.bar(['out PrefArea', 'in PrefArea'], count, color = 'gray', edgecolor = 'black')
plt.title('Case con parcheggio in PrefArea')
plt.show()

# Case in PrefArea con più di 3 camere da letto
count = df3Bedrooms['prefarea'].value_counts()
plt.bar(['out PrefArea', 'in PrefArea'], count, color = 'gray', edgecolor = 'black')
plt.title('Case in PrefArea con più di 3 camere da letto')
plt.show()

# Casa in Mainroad con più di 2 piani
count = df2Stories['mainroad'].value_counts()
plt.bar(['in Mainroad', 'out Mainroad'], count, color = 'gray', edgecolor = 'black')
plt.title('Casa in Mainroad con più di 2 piani')
plt.show()

# Matrice di correlazione
plt.figure(figsize=(18,15))
sns.heatmap(df.corr(),annot=True, fmt=".2f")
plt.title("Correlation Between Features",fontsize=18,color="purple");
plt.show()

#%% Splitting

#creo gli array dei diversi modelli per inserire l'accuracy di ogni campione
test_accuracy_list=[]
test_precision_list=[]
test_misclassification_rate_list=[]
test_matrix_list=[]

test_accuracy_listSVML=[]
test_precision_listSVML=[]
test_misclassification_rate_listSVML=[]
confusion_matrix_listSVML=[]

test_accuracy_listSVMP=[]
test_precision_listSVMP=[]
test_misclassification_rate_listSVMP=[]
confusion_matrix_listSVMP=[]

test_accuracy_listSVMR=[]
test_precision_listSVMR=[]
test_misclassification_rate_listSVMR=[]
confusion_matrix_listSVMR=[]


k=20

# Definisco colonne contenenti variabili indipendenti
X = df.iloc[:,1:-1].values
# definisco colonna contenente variabile target
y = df.iloc[:,-1].values

# Ciclo che permetterà di eseguire più volte la fase di addestramento e di 
# ricerca degli iperparametri per ogni modello


for i in range(k):
        
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=i)
        
        # Standardizzo le feautures per  garantire che tutte abbiano media zero 
        # e deviazione standard unitaria, rendendo più agevole
        # l'addestramento dei modelli di machine learning e favorendo la convergenza
        # più rapida degli algoritmi di ottimizzazione.
        stand = preprocessing.StandardScaler()
        X_train = stand.fit_transform(X_train)
        X_test = stand.transform(X_test)
        
        if(i==0):
            print()
            print("Dimensioni del training set: ", X_train.shape)
            print("Dimensioni del test set: ",X_test.shape)
            print()
        
        print(i)
        
        #%% Addestramento del modello
        
        # Definisco i modelli di Regressione Logistica e i vari SVM 
        
        #                                                 Regressione Logistica
        lr = LogisticRegression()
        lr.fit(X_train, y_train)
        lr_predictions = lr.predict(X_test)
        
        lr_cm = confusion_matrix(y_test, lr_predictions)
        lr_accuracy = accuracy_score(y_test, lr_predictions)
        
        test_accuracy_list.append(lr_accuracy)
        
        # Calcolo della accuratezza
        lr_accuracy = accuracy_score(y_test, lr_predictions)
        
        # Calcolo della precisione
        lr_precision = precision_score(y_test, lr_predictions, average = 'micro')

        # Calcolo del tasso di misclassificazione
        lr_misclassification_rate = 1 - lr_accuracy
        
        # Calcolo matrice di confusione
        lr_cm = confusion_matrix(y_test, lr_predictions) 
        
        # Aggiunta dell'accuratezza alla lista di accuratezza
        test_accuracy_list.append(lr_accuracy)
        
        # Aggiunta dei valori alla lista di precisione
        test_precision_list.append(lr_precision)

        # Aggiunta dei valori al tasso di misclassificazione
        test_misclassification_rate_list.append(lr_misclassification_rate)
        
        # Aggiunta della matrice di confusione alla lista
        test_matrix_list.append(lr_cm)
        
        
        #----------------------------------------------------------------------
        
        #                                                           SVM Lineare
        # Ricerca dei parametri ottimali
        # I valori specificati per il parametro 'C' nella ricerca dei parametri
        # ottimali per i modelli SVM sono scelti in base a una scelta euristica.
        # Il parametro 'C' in SVM controlla il trade-off tra l'ottimizzazione
        # del margine e la penalizzazione degli errori sul set di addestramento. 
        # Valori più alti di 'C' producono un margine più stretto e possono portare a
        # un adattamento più accurato ai dati di addestramento, ma potenzialmente 
        # un'elevata sensibilità al rumore. Valori più bassi di 'C' consentono
        # un margine più ampio, riducendo la sensibilità al rumore, ma potenzialmente
        # portando a un adattamento meno accurato.

        # Nella scelta dei valori per 'C', vengono considerati diversi ordini di
        # grandezza (0.1, 1, 10) per coprire una gamma di valori potenziali. Questo 
        # consente di esplorare sia valori più bassi che valori più alti per trovare il
        # giusto equilibrio tra margine e errore di addestramento.
        
        linear_param_grid = {
            'C': [0.1, 1, 10]
        }
        
        linear_svm = SVC(kernel='linear')
        # Creazione dell'oggetto GridSearchCV   
        linear_grid_search = GridSearchCV(linear_svm, linear_param_grid, cv=5)
        # Addestramento del modello su tutti i possibili set di iperparametri
        linear_grid_search.fit(X_train, y_train)
        
        #Valutazione finale del modello migliore sui dati di test
        linear_best_params = linear_grid_search.best_params_
        
        print("SVM Lineare - Parametri ottimali:", linear_best_params)
        
        linear_best_svm = SVC(kernel='linear', **linear_best_params)
        linear_best_svm.fit(X_train, y_train)
        linear_svm_predictions = linear_best_svm.predict(X_test)
       
        
        # Calcolo della accuratezza
        linear_svm_accuracy = accuracy_score(y_test, linear_svm_predictions)
        
        # Calcolo della precisione
        linear_svm_precision = precision_score(y_test, linear_svm_predictions, average = 'micro')

        # Calcolo del tasso di misclassificazione
        linear_svm_misclassification_rate = 1 - linear_svm_accuracy
        
        # Calcolo matrice di confusione
        linear_svm_cm = confusion_matrix(y_test, linear_svm_predictions) 
        
        
        # Aggiunta dell'accuratezza alla lista di accuratezza
        test_accuracy_listSVML.append(linear_svm_accuracy)
        
        # Aggiunta dei valori alla lista di precisione
        test_precision_listSVML.append(linear_svm_precision)

        # Aggiunta dei valori al tasso di misclassificazione
        test_misclassification_rate_listSVML.append(linear_svm_misclassification_rate)
        
        # Aggiunta della matrice di confusione alla lista
        confusion_matrix_listSVML.append(linear_svm_cm)

        
        #----------------------------------------------------------------------
        
        #                                                       SVM Polinomiale
        # Ricerca dei parametri ottimali
        # Un valore più alto per 'degree' consente un modello polinomiale più
        # complesso, che potrebbe adattarsi meglio ai dati di addestramento
        # complessi. Tuttavia, un grado del polinomio troppo alto potrebbe portare 
        # a un'elevata complessità del modello e al rischio di overfitting.
        poly_param_grid = {
            'C': [0.1, 1, 10],
            'degree': [2, 3, 4]
        }
        
        poly_svm = SVC(kernel='poly')
        poly_grid_search = GridSearchCV(poly_svm, poly_param_grid, cv=5)
        poly_grid_search.fit(X_train, y_train)
        
        poly_best_params = poly_grid_search.best_params_
        
        print("SVM Polinomiale - Parametri ottimali:", poly_best_params)
        
        poly_best_svm = SVC(kernel='poly', **poly_best_params)
        poly_best_svm.fit(X_train, y_train)
        poly_svm_predictions = poly_best_svm.predict(X_test)
        
        
        # Calcolo della accuratezza
        poly_svm_accuracy = accuracy_score(y_test, poly_svm_predictions)
        
        # Calcolo della precisione
        poly_svm_precision = precision_score(y_test, poly_svm_predictions, average = 'micro')

        # Calcolo del tasso di misclassificazione
        poly_svm_misclassification_rate = 1 - poly_svm_accuracy
        
        # Calcolo matrice di confusione
        poly_svm_cm = confusion_matrix(y_test, poly_svm_predictions) 
        
        
        # Aggiunta dell'accuratezza alla lista di accuratezza
        test_accuracy_listSVMP.append(poly_svm_accuracy)
        
        # Aggiunta dei valori alla lista di precisione
        test_precision_listSVMP.append(poly_svm_precision)

        # Aggiunta dei valori al tasso di misclassificazione
        test_misclassification_rate_listSVMP.append(poly_svm_misclassification_rate)
        
        # Aggiunta della matrice di confusione alla lista
        confusion_matrix_listSVMP.append(poly_svm_cm)
        
        
        #----------------------------------------------------------------------
        
        #                                                           SVM Radiale
        #Ricerca dei parametri ottimali
        rbf_param_grid = {
            'C': [0.1, 1, 10],
            'gamma': ['scale', 'auto']
        }
        
        rbf_svm = SVC(kernel='rbf')
        rbf_grid_search = GridSearchCV(rbf_svm, rbf_param_grid, cv=5)
        rbf_grid_search.fit(X_train, y_train)
        
        rbf_best_params = rbf_grid_search.best_params_
        
        print("SVM Radiale - Parametri ottimali:", rbf_best_params)
        
        rbf_best_svm = SVC(kernel='rbf', **rbf_best_params)
        rbf_best_svm.fit(X_train, y_train)
        rbf_svm_predictions = rbf_best_svm.predict(X_test)
        
        
        # Calcolo della accuratezza
        rbf_svm_accuracy = accuracy_score(y_test, rbf_svm_predictions)
        
        # Calcolo della precisione
        rbf_svm_precision = precision_score(y_test, rbf_svm_predictions, average = 'micro')

        # Calcolo del tasso di misclassificazione
        rbf_svm_misclassification_rate = 1 - rbf_svm_accuracy
        
        # Calcolo matrice di confusione
        rbf_svm_cm = confusion_matrix(y_test, rbf_svm_predictions) 
        
        
        # Aggiunta dell'accuratezza alla lista di accuratezza
        test_accuracy_listSVMR.append(rbf_svm_accuracy)
        
        # Aggiunta dei valori alla lista di precisione
        test_precision_listSVMR.append(rbf_svm_precision)

        # Aggiunta dei valori al tasso di misclassificazione
        test_misclassification_rate_listSVMR.append(rbf_svm_misclassification_rate)
        
        # Aggiunta della matrice di confusione alla lista
        confusion_matrix_listSVMR.append(rbf_svm_cm)
        
        
        #------------------------------------------------------------------------------
        
        

#%% Grafici Accuratezza

# Confronto delle accuratezze dei vari algoritmi attraverso grafici

# Creazione del boxplot per visualizzare la distribuzione dei dati di accuratezza
plt.figure(figsize=(10, 6))
sns.boxplot(data=[test_accuracy_list, test_accuracy_listSVML, test_accuracy_listSVMP, test_accuracy_listSVMR])
plt.xticks([0, 1, 2, 3], ['Regressione Logistica', 'SVM Lineare', 'SVM Polinomiale', 'SVM Radiale'])
plt.xlabel('Modelli')
plt.ylabel('Accuratezza')
plt.title('Confronto delle accuratezze dei modelli')
plt.show()

# Creazione del grafico a barre per confrontare le accuratezze medie dei modelli
mean_accuracies = [np.mean(test_accuracy_list), np.mean(test_accuracy_listSVML),
                   np.mean(test_accuracy_listSVMP), np.mean(test_accuracy_listSVMR)]

plt.figure(figsize=(10, 6))
sns.barplot(x=['Regressione Logistica', 'SVM Lineare', 'SVM Polinomiale', 'SVM Radiale'], y=mean_accuracies)
plt.xlabel('Modelli')
plt.ylabel('Accuratezza media')
plt.title('Confronto delle accuratezze medie dei modelli')
plt.ylim(0, 1)
plt.show()

#%% Studio statistico sui risultati

# Per ognuno degli algoritmi calcolo valori di statistica descrittiva e inferenziale
# che vengono stampati 

# Calcolo delle statistiche descrittive per la REGRESSIONE LOGISTICA
mean_accuracy_lr = np.mean(test_accuracy_list)
std_accuracy_lr = np.std(test_accuracy_list)
std_mean_lr = std_accuracy_lr / np.sqrt(len(test_accuracy_list))
min_accuracy_lr = np.min(test_accuracy_list)
max_accuracy_lr = np.max(test_accuracy_list)
if std_accuracy_lr == 0:
    confidence_interval_lr = (mean_accuracy_lr, mean_accuracy_lr)
else:
    confidence_interval_lr = stats.t.interval(0.95, len(test_accuracy_list) - 1, loc=mean_accuracy_lr, scale=stats.sem(test_accuracy_list))

mean_precision_lr = np.mean(test_precision_list)
std_precision_lr = np.std(test_precision_list)
std_mean_precision_lr = std_precision_lr / np.sqrt(len(test_precision_list))
min_precision_lr = np.min(test_precision_list)
max_precision_lr = np.max(test_precision_list)
if std_precision_lr == 0:
    confidence_interval_precision_lr = (mean_precision_lr, mean_precision_lr)
else:
    confidence_interval_precision_lr = stats.t.interval(0.95, len(test_precision_list) - 1, loc=mean_precision_lr, scale=stats.sem(test_precision_list))

mean_misclassification_rate_lr = np.mean(test_misclassification_rate_list)
std_misclassification_rate_lr = np.std(test_misclassification_rate_list)
std_mean_misclassification_rate_lr = std_misclassification_rate_lr / np.sqrt(len(test_misclassification_rate_list))
min_misclassification_rate_lr = np.min(test_misclassification_rate_list)
max_misclassification_rate_lr = np.max(test_misclassification_rate_list)
if std_misclassification_rate_lr == 0:
    confidence_interval_misclassification_rate_lr = (mean_misclassification_rate_lr, mean_misclassification_rate_lr)
else:
    confidence_interval_misclassification_rate_lr = stats.t.interval(0.95, len(test_misclassification_rate_list) - 1, loc=mean_misclassification_rate_lr, scale=stats.sem(test_misclassification_rate_list))

mean_confusion_matrix_lr = np.mean(test_matrix_list, axis=0)

print()

# Stampa delle statistiche descrittive per la regressione logistica
print("Statistiche descrittive per la Regressione Logistica:")
print("Media dell'accuratezza:", mean_accuracy_lr)
print("Deviazione standard dell'accuratezza:", std_accuracy_lr)
print("Errore standard della media dell'accuratezza:", std_mean_lr)
print("Minimo dell'accuratezza:", min_accuracy_lr)
print("Massimo dell'accuratezza:", max_accuracy_lr)
print("Intervallo di confidenza (95%) dell'accuratezza:", confidence_interval_lr)
print()
print("Media della precisione:", mean_precision_lr)
print("Deviazione standard della precisione:", std_precision_lr)
print("Errore standard della media della precisione:", std_mean_precision_lr)
print("Minimo della precisione:", min_precision_lr)
print("Massimo della precisione:", max_precision_lr)
print("Intervallo di confidenza (95%) della precisione:", confidence_interval_precision_lr)
print()
print("Media del tasso di misclassificazione:", mean_misclassification_rate_lr)
print("Deviazione standard del tasso di misclassificazione:", std_misclassification_rate_lr)
print("Errore standard della media del tasso di misclassificazione:", std_mean_misclassification_rate_lr)
print("Minimo del tasso di misclassificazione:", min_misclassification_rate_lr)
print("Massimo del tasso di misclassificazione:", max_misclassification_rate_lr)
print("Intervallo di confidenza (95%) del tasso di misclassificazione:", confidence_interval_misclassification_rate_lr)
print()

# Crea il grafico di matrice di confusione
plt.imshow(mean_confusion_matrix_lr, cmap=plt.cm.Blues)
# Aggiungi etichette agli assi
plt.xticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
plt.yticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
# Aggiungi valore a ciascuna cella della matrice
thresh = mean_confusion_matrix_lr.max() / 2.
for i in range(mean_confusion_matrix_lr.shape[0]):
    for j in range(mean_confusion_matrix_lr.shape[1]):
        plt.text(j, i, format(mean_confusion_matrix_lr[i, j], '.2f'),
                 horizontalalignment="center",
                 color="white" if mean_confusion_matrix_lr[i, j] > thresh else "black")
# Aggiungi una barra colorata per rappresentare la scala dei colori
plt.colorbar()
# Aggiungi titolo e etichette degli assi
plt.title("Matrice di Confusione Regressione Logistica")
plt.xlabel("Valori Predetti")
plt.ylabel("Valori Veri")
# Mostra il grafico
plt.show()


# Calcolo delle statistiche descrittive per la SVM LINEARE
mean_accuracy_svm_linear = np.mean(test_accuracy_listSVML)
std_accuracy_svm_linear = np.std(test_accuracy_listSVML)
std_mean_svm_linear = std_accuracy_svm_linear / np.sqrt(len(test_accuracy_listSVML))
min_accuracy_svm_linear = np.min(test_accuracy_listSVML)
max_accuracy_svm_linear = np.max(test_accuracy_listSVML)
if std_accuracy_svm_linear == 0:
    confidence_interval_svm_linear = (mean_accuracy_svm_linear, mean_accuracy_svm_linear)
else:
    confidence_interval_svm_linear = stats.t.interval(0.95, len(test_accuracy_listSVML) - 1, loc=mean_accuracy_svm_linear, scale=stats.sem(test_accuracy_listSVML))

mean_precision_svm_linear = np.mean(test_precision_listSVML)
std_precision_svm_linear = np.std(test_precision_listSVML)
std_mean_precision_svm_linear = std_precision_svm_linear / np.sqrt(len(test_precision_listSVML))
min_precision_svm_linear = np.min(test_precision_listSVML)
max_precision_svm_linear = np.max(test_precision_listSVML)
if std_precision_svm_linear == 0:
    confidence_interval_precision_svm_linear = (mean_precision_svm_linear, mean_precision_svm_linear)
else:
    confidence_interval_precision_svm_linear = stats.t.interval(0.95, len(test_precision_listSVML) - 1, loc=mean_precision_svm_linear, scale=stats.sem(test_precision_listSVML))

mean_misclassification_rate_svm_linear = np.mean(test_misclassification_rate_listSVML)
std_misclassification_rate_svm_linear = np.std(test_misclassification_rate_listSVML)
std_mean_misclassification_rate_svm_linear = std_misclassification_rate_svm_linear / np.sqrt(len(test_misclassification_rate_listSVML))
min_misclassification_rate_svm_linear = np.min(test_misclassification_rate_listSVML)
max_misclassification_rate_svm_linear = np.max(test_misclassification_rate_listSVML)
if std_misclassification_rate_svm_linear == 0:
    confidence_interval_misclassification_rate_svm_linear = (mean_misclassification_rate_svm_linear, mean_misclassification_rate_svm_linear)
else:
    confidence_interval_misclassification_rate_svm_linear = stats.t.interval(0.95, len(test_misclassification_rate_listSVML) - 1, loc=mean_misclassification_rate_svm_linear, scale=stats.sem(test_misclassification_rate_listSVML))

mean_confusion_matrix_svm_linear = np.mean(confusion_matrix_listSVML, axis=0)

# Stampa delle statistiche descrittive per la SVM lineare
print("Statistiche descrittive per la SVM Lineare:")
print("Media dell'accuratezza:", mean_accuracy_svm_linear)
print("Deviazione standard dell'accuratezza:", std_accuracy_svm_linear)
print("Errore standard della media dell'accuratezza:", std_mean_svm_linear)
print("Minimo dell'accuratezza:", min_accuracy_svm_linear)
print("Massimo dell'accuratezza:", max_accuracy_svm_linear)
print("Intervallo di confidenza (95%) dell'accuratezza:", confidence_interval_svm_linear)
print()
print("Media della precisione:", mean_precision_svm_linear)
print("Deviazione standard della precisione:", std_precision_svm_linear)
print("Errore standard della media della precisione:", std_mean_precision_svm_linear)
print("Minimo della precisione:", min_precision_svm_linear)
print("Massimo della precisione:", max_precision_svm_linear)
print("Intervallo di confidenza (95%) della precisione:", confidence_interval_precision_svm_linear)
print()
print("Media del tasso di misclassificazione:", mean_misclassification_rate_svm_linear)
print("Deviazione standard del tasso di misclassificazione:", std_misclassification_rate_svm_linear)
print("Errore standard della media del tasso di misclassificazione:", std_mean_misclassification_rate_svm_linear)
print("Minimo del tasso di misclassificazione:", min_misclassification_rate_svm_linear)
print("Massimo del tasso di misclassificazione:", max_misclassification_rate_svm_linear)
print("Intervallo di confidenza (95%) del tasso di misclassificazione:", confidence_interval_misclassification_rate_svm_linear)
print()

# Crea il grafico di matrice di confusione
plt.imshow(mean_confusion_matrix_svm_linear, cmap=plt.cm.Blues)
# Aggiungi etichette agli assi
plt.xticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
plt.yticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
# Aggiungi valore a ciascuna cella della matrice
thresh = mean_confusion_matrix_svm_linear.max() / 2.
for i in range(mean_confusion_matrix_svm_linear.shape[0]):
    for j in range(mean_confusion_matrix_svm_linear.shape[1]):
        plt.text(j, i, format(mean_confusion_matrix_svm_linear[i, j], '.2f'),
                 horizontalalignment="center",
                 color="white" if mean_confusion_matrix_svm_linear[i, j] > thresh else "black")
# Aggiungi una barra colorata per rappresentare la scala dei colori
plt.colorbar()
# Aggiungi titolo e etichette degli assi
plt.title("Matrice di Confusione SVM Lineare")
plt.xlabel("Valori Predetti")
plt.ylabel("Valori Veri")
# Mostra il grafico
plt.show()


# Calcolo delle statistiche descrittive per la SVM POLINOMIALE
mean_accuracy_svm_poly = np.mean(test_accuracy_listSVMP)
std_accuracy_svm_poly = np.std(test_accuracy_listSVMP)
std_mean_svm_poly = std_accuracy_svm_poly / np.sqrt(len(test_accuracy_listSVMP))
min_accuracy_svm_poly = np.min(test_accuracy_listSVMP)
max_accuracy_svm_poly = np.max(test_accuracy_listSVMP)
if std_accuracy_svm_poly == 0:
    confidence_interval_svm_poly = (mean_accuracy_svm_poly, mean_accuracy_svm_poly)
else:
    confidence_interval_svm_poly = stats.t.interval(0.95, len(test_accuracy_listSVMP) - 1, loc=mean_accuracy_svm_poly, scale=stats.sem(test_accuracy_listSVMP))

mean_precision_svm_poly = np.mean(test_precision_listSVMP)
std_precision_svm_poly = np.std(test_precision_listSVMP)
std_mean_precision_svm_poly = std_precision_svm_poly / np.sqrt(len(test_precision_listSVMP))
min_precision_svm_poly = np.min(test_precision_listSVMP)
max_precision_svm_poly = np.max(test_precision_listSVMP)
if std_precision_svm_poly == 0:
    confidence_interval_precision_svm_poly = (mean_precision_svm_poly, mean_precision_svm_poly)
else:
    confidence_interval_precision_svm_poly = stats.t.interval(0.95, len(test_precision_listSVMP) - 1, loc=mean_precision_svm_poly, scale=stats.sem(test_precision_listSVMP))

mean_misclassification_rate_svm_poly = np.mean(test_misclassification_rate_listSVMP)
std_misclassification_rate_svm_poly = np.std(test_misclassification_rate_listSVMP)
std_mean_misclassification_rate_svm_poly = std_misclassification_rate_svm_poly / np.sqrt(len(test_misclassification_rate_listSVMP))
min_misclassification_rate_svm_poly = np.min(test_misclassification_rate_listSVMP)
max_misclassification_rate_svm_poly = np.max(test_misclassification_rate_listSVMP)
if std_misclassification_rate_svm_poly == 0:
    confidence_interval_misclassification_rate_svm_poly = (mean_misclassification_rate_svm_poly, mean_misclassification_rate_svm_poly)
else:
    confidence_interval_misclassification_rate_svm_poly = stats.t.interval(0.95, len(test_misclassification_rate_listSVMP) - 1, loc=mean_misclassification_rate_svm_poly, scale=stats.sem(test_misclassification_rate_listSVMP))

mean_confusion_matrix_svm_poly = np.mean(confusion_matrix_listSVMP, axis=0)

# Stampa delle statistiche descrittive per la SVM polinomiale
print("Statistiche descrittive per la SVM Polinomiale:")
print("Media dell'accuratezza:", mean_accuracy_svm_poly)
print("Deviazione standard dell'accuratezza:", std_accuracy_svm_poly)
print("Errore standard della media dell'accuratezza:", std_mean_svm_poly)
print("Minimo dell'accuratezza:", min_accuracy_svm_poly)
print("Massimo dell'accuratezza:", max_accuracy_svm_poly)
print("Intervallo di confidenza (95%) dell'accuratezza:", confidence_interval_svm_poly)
print()
print("Media della precisione:", mean_precision_svm_poly)
print("Deviazione standard della precisione:", std_precision_svm_poly)
print("Errore standard della media della precisione:", std_mean_precision_svm_poly)
print("Minimo della precisione:", min_precision_svm_poly)
print("Massimo della precisione:", max_precision_svm_poly)
print("Intervallo di confidenza (95%) della precisione:", confidence_interval_precision_svm_poly)
print()
print("Media del tasso di misclassificazione:", mean_misclassification_rate_svm_poly)
print("Deviazione standard del tasso di misclassificazione:", std_misclassification_rate_svm_poly)
print("Errore standard della media del tasso di misclassificazione:", std_mean_misclassification_rate_svm_poly)
print("Minimo del tasso di misclassificazione:", min_misclassification_rate_svm_poly)
print("Massimo del tasso di misclassificazione:", max_misclassification_rate_svm_poly)
print("Intervallo di confidenza (95%) del tasso di misclassificazione:", confidence_interval_misclassification_rate_svm_poly)
print()

# Crea il grafico di matrice di confusione
plt.imshow(mean_confusion_matrix_svm_poly, cmap=plt.cm.Blues)
# Aggiungi etichette agli assi
plt.xticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
plt.yticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
# Aggiungi valore a ciascuna cella della matrice
thresh = mean_confusion_matrix_svm_poly.max() / 2.
for i in range(mean_confusion_matrix_svm_poly.shape[0]):
    for j in range(mean_confusion_matrix_svm_poly.shape[1]):
        plt.text(j, i, format(mean_confusion_matrix_svm_poly[i, j], '.2f'),
                 horizontalalignment="center",
                 color="white" if mean_confusion_matrix_svm_poly[i, j] > thresh else "black")
# Aggiungi una barra colorata per rappresentare la scala dei colori
plt.colorbar()
# Aggiungi titolo e etichette degli assi
plt.title("Matrice di Confusione SVM Polinomiale")
plt.xlabel("Valori Predetti")
plt.ylabel("Valori Veri")
# Mostra il grafico
plt.show()


# Calcolo delle statistiche descrittive per la SVM RADIALE
mean_accuracy_svm_rbf = np.mean(test_accuracy_listSVMR)
std_accuracy_svm_rbf = np.std(test_accuracy_listSVMR)
std_mean_svm_rbf = std_accuracy_svm_rbf / np.sqrt(len(test_accuracy_listSVMR))
min_accuracy_svm_rbf = np.min(test_accuracy_listSVMR)
max_accuracy_svm_rbf = np.max(test_accuracy_listSVMR)
if std_accuracy_svm_rbf == 0:
    confidence_interval_svm_rbf = (mean_accuracy_svm_rbf, mean_accuracy_svm_rbf)
else:
    confidence_interval_svm_rbf = stats.t.interval(0.95, len(test_accuracy_listSVMR) - 1, loc=mean_accuracy_svm_rbf, scale=stats.sem(test_accuracy_listSVMR))

mean_precision_svm_rbf = np.mean(test_precision_listSVMR)
std_precision_svm_rbf = np.std(test_precision_listSVMR)
std_mean_precision_svm_rbf = std_precision_svm_rbf / np.sqrt(len(test_precision_listSVMR))
min_precision_svm_rbf = np.min(test_precision_listSVMR)
max_precision_svm_rbf = np.max(test_precision_listSVMR)
if std_precision_svm_rbf == 0:
    confidence_interval_precision_svm_rbf = (mean_precision_svm_rbf, mean_precision_svm_rbf)
else:
    confidence_interval_precision_svm_rbf = stats.t.interval(0.95, len(test_precision_listSVMR) - 1, loc=mean_precision_svm_rbf, scale=stats.sem(test_precision_listSVMR))

mean_misclassification_rate_svm_rbf = np.mean(test_misclassification_rate_listSVMR)
std_misclassification_rate_svm_rbf = np.std(test_misclassification_rate_listSVMR)
std_mean_misclassification_rate_svm_rbf = std_misclassification_rate_svm_rbf / np.sqrt(len(test_misclassification_rate_listSVMR))
min_misclassification_rate_svm_rbf = np.min(test_misclassification_rate_listSVMR)
max_misclassification_rate_svm_rbf = np.max(test_misclassification_rate_listSVMR)
if std_misclassification_rate_svm_rbf == 0:
    confidence_interval_misclassification_rate_svm_rbf = (mean_misclassification_rate_svm_rbf, mean_misclassification_rate_svm_rbf)
else:
    confidence_interval_misclassification_rate_svm_rbf = stats.t.interval(0.95, len(test_misclassification_rate_listSVMR) - 1, loc=mean_misclassification_rate_svm_rbf, scale=stats.sem(test_misclassification_rate_listSVMR))

mean_confusion_matrix_svm_rbf = np.mean(confusion_matrix_listSVMR, axis=0)

# Stampa delle statistiche descrittive per la SVM radiale
print("Statistiche descrittive per la SVM radiale:")
print("Media dell'accuratezza:", mean_accuracy_svm_rbf)
print("Deviazione standard dell'accuratezza:", std_accuracy_svm_rbf)
print("Errore standard della media dell'accuratezza:", std_mean_svm_rbf)
print("Minimo dell'accuratezza:", min_accuracy_svm_rbf)
print("Massimo dell'accuratezza:", max_accuracy_svm_rbf)
print("Intervallo di confidenza (95%) dell'accuratezza:", confidence_interval_svm_rbf)
print()
print("Media della precisione:", mean_precision_svm_rbf)
print("Deviazione standard della precisione:", std_precision_svm_rbf)
print("Errore standard della media della precisione:", std_mean_precision_svm_rbf)
print("Minimo della precisione:", min_precision_svm_rbf)
print("Massimo della precisione:", max_precision_svm_rbf)
print("Intervallo di confidenza (95%) della precisione:", confidence_interval_precision_svm_rbf)
print()
print("Media del tasso di misclassificazione:", mean_misclassification_rate_svm_rbf)
print("Deviazione standard del tasso di misclassificazione:", std_misclassification_rate_svm_rbf)
print("Errore standard della media del tasso di misclassificazione:", std_mean_misclassification_rate_svm_rbf)
print("Minimo del tasso di misclassificazione:", min_misclassification_rate_svm_rbf)
print("Massimo del tasso di misclassificazione:", max_misclassification_rate_svm_rbf)
print("Intervallo di confidenza (95%) del tasso di misclassificazione:", confidence_interval_misclassification_rate_svm_rbf)
print()

# Crea il grafico di matrice di confusione
plt.imshow(mean_confusion_matrix_svm_rbf, cmap=plt.cm.Blues)
# Aggiungi etichette agli assi
plt.xticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
plt.yticks([0, 1], ['Classe Positiva', 'Classe Negativa'])
# Aggiungi valore a ciascuna cella della matrice
thresh = mean_confusion_matrix_svm_rbf.max() / 2.
for i in range(mean_confusion_matrix_svm_rbf.shape[0]):
    for j in range(mean_confusion_matrix_svm_rbf.shape[1]):
        plt.text(j, i, format(mean_confusion_matrix_svm_rbf[i, j], '.2f'),
                 horizontalalignment="center",
                 color="white" if mean_confusion_matrix_svm_rbf[i, j] > thresh else "black")
# Aggiungi una barra colorata per rappresentare la scala dei colori
plt.colorbar()
# Aggiungi titolo e etichette degli assi
plt.title("Matrice di Confusione SVM Radiale")
plt.xlabel("Valori Predetti")
plt.ylabel("Valori Veri")
# Mostra il grafico
plt.show()

#%% Inferenze sul campione 
# Test di Shapiro-Wilk, strumento statistico utilizzato per valutare se 
# una variabile casuale segue una distribuzione normale
# Valore p < 0.05 si rigetta l'ipotesi nulla quindi la distribuzione non è normale
stat, p_value = stats.shapiro(y_train)
print("")
print("Statistiche del test di Shapiro-Wilk:")
print("Statistiche del test:", stat)
print("Valore p:", p_value)

# Verifico l'ipotesi nulla
alpha = 0.05
if p_value > alpha:
    print("Il campione segue una distribuzione normale (non si può rifiutare l'ipotesi nulla)")
else:
    print("Il campione non segue una distribuzione normale (si può rifiutare l'ipotesi nulla)")

# Creazione del boxplot, per studiarlo statisticamente
# Il boxplot è un grafico che visualizza la distribuzione dei dati attraverso
# quartili, mediana, valori massimi e minimi, nonché eventuali outlier. Può fornire
# informazioni sulle misure di posizione, dispersione e forma della distribuzione
# del campione. Questo ti aiuterà a identificare eventuali caratteristiche salienti
# dei dati, come la presenza di outlier o la simmetria della distribuzione.
plt.boxplot(y_train)
plt.xlabel('Campione')
plt.ylabel('Valore')
plt.title("BoxPlot")
plt.show()

#QQplot per vedere se il campione appartiene a una distribuzione normale
# Il QQ-plot (Quantile-Quantile plot) è un grafico che confronta i quantili
# osservati del campione con i quantili teorici di una distribuzione di riferimento
# (come la distribuzione normale). Se il campione segue una distribuzione normale,
# i punti nel QQ-plot saranno allineati lungo una retta diagonale. Se i punti si
# discostano dalla retta diagonale, potrebbe indicare una deviazione dalla
# distribuzione normale.

# Calcolo i quantili teorici dalla distribuzione normale
theoretical_quantiles = stats.norm.ppf([0.25, 0.5, 0.75])
# Calcolo i quantili empirici dal tuo campione di training
empirical_quantiles = stats.mstats.mquantiles(y_train, [0.25, 0.5, 0.75])
# Disegno il QQ plot
plt.scatter(theoretical_quantiles, empirical_quantiles)
plt.plot([min(theoretical_quantiles), max(theoretical_quantiles)], [min(theoretical_quantiles), max(theoretical_quantiles)], color='red', linestyle='--')
plt.xlabel('Quantili teorici')
plt.ylabel('Quantili empirici')
plt.title('QQ Plot')
plt.show()
