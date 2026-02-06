# Chatbot documentaire - Gustave
### Chatbot documentaire capable de lire des documents et de repondres aux questions en langage naturel

Le but de ce projet etait d'utiliser LlamaIndex et FastAPI pour creer un chatbot documentaire,puis creer une API pour celui-ci

## Features :
- Small talk possible
- Recherche documentaire
- Routing entre deux chatbots avec une memoire commune -> Differenciation entre small talk et recherche documentaire
- Rechargement d'index persistant
- Embedding local (HuggingFace) et modele local (llama3:8b via Ollama)

## Tech :
- LlamaIndex framework (Backend)
- FastAPI (Backend)
- Python 3.11.9

## Installation - Utilisation

Prerequisites python dans le fichier requirements.txt :
pip install -r requirements.txt (dans un environnement virtuel si necessaire)

Il faut avoir Ollama installé.Le modele est changeable;vous pouvez pull le modele que vous voulez via :

Ollama pull "nom_du_modele",

puis changez le nom du modele dans chatbot.py,ligne 20.

Le modele predefini est llama3:8b.
Si vous n'avez pas un ordinateur avec une carte graphique decente,ne changez pas.Si vous avez un doute,ne changez pas non plus.

Une fois que tout est pret,mettez vous dans votre dossier ou vous avez rangé ce projet,et lancez Ollama,puis lancez :

fastapi run main.py

Le premier lancement peut-etre lent.
Puis ouvrez votre navigateur a localhost:8000 (ou 127.0.0.1:8000).
Et c'est parti ! Profitez !

Les logs pour voir les decisions de routing de messages et les temps de reponse sont dans logs/log.txt

Pour rajouter des documents a l'analyse,mettez le/les document dans /data et lancez la reconstruction de l'index via le bouton en bas a gauche.

Pour l'experience,vous pouvez jongler ente le pdf sur la mucoviscidose et le document pour preparer mon entretien pour lui poser des questions dessus.Ils se trouvent dans le dossier Exemples_documents

->Warning : Rebuild l'index efface la memoire de chat actuel.

->Warning : Pour chaque document rajouté,les performances pour le chatbot affecté au document vont baisser.

->IMPORTANT: Les demandes qui vont au chatbot documentaires prennet TOUJOURS un temps consequent pour la reponse.C'est normal(En tout cas pour un environnement local et le temps de travail mis.)

## API Endpoints :
Voici les principaux endpoints :

/POST en /chat -> requete au chat

/POST en /index -> rebuild l'index


Fait par Gavriel Myara