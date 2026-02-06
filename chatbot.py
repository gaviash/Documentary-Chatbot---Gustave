
from llama_index.core import Settings,VectorStoreIndex,PromptTemplate,SimpleDirectoryReader,StorageContext,load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.retrievers import BaseRetriever
from llama_index.llms.ollama import Ollama
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.chat_engine.simple import SimpleChatEngine
from llama_index.core.chat_engine.context import ContextChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from pathlib import Path
from logging.handlers import RotatingFileHandler
import time
import logging


def at_start(first : bool,new_docs : bool)-> tuple[BaseRetriever,ContextChatEngine,SimpleChatEngine]:
    if first :
        initiate_logger()
        Settings.llm=Ollama(
        model="llama3:8b", #Modele Changeable,mais faire attention aux temps de reponse,ca monte tres vite
        request_timeout=300.0,
        context_window=4096,
        temperature=0.1,
        additional_kwargs={"num_predict" : 200}
    )
        Settings.embed_model = HuggingFaceEmbedding(model_name="intfloat/multilingual-e5-base")
        Settings.node_parser = SentenceSplitter(
            chunk_size=496, #Apres tests,taille de deocupage la plus appropriée pour mon systeme
            chunk_overlap=96
        )
    index = load_or_create(new_docs)
    retriever = index.as_retriever(similarity_top_k=2) #Pas besoin de plus.Si jamais vous avez un meilleur PC/endroit ou envoyer les requetes
    #vous pouvez augmenter,mais en dehors,le temps de reponse va juste exploser

    system_prompt = (
    "Tu es Gustave,un chatbot spécialisé dans l'analyse de documents.\n"
    "Ta mission est de répondre aux questions en utilisant le contexte fourni.\n"
    "N'invente jamais d'informations.\n"
    "Réponds toujours en français.\n"
    "Ne parle de toi que si on te le demande.(Exemple : ne dis jamais : 'en tant que chatbot')"
    "N'ajoute jamais l'environnement contextuel avant de repondre"
) #Prompts faits au tatonnement,peuvent etre améliorés
    response_prompt = PromptTemplate(
       """\
        Tu réponds de façon directe et complete,et sans trop de reflexion.

        Règles :
        - Utilise les informations présentes dans le CONTEXTE ci-dessous sans rien inventer.
        - Ne mentionne pas "contexte", "chunks", ni de détails techniques.
        - Ne parle pas de toi, sauf si la question te le demande explicitement.
        - Si l'utilisateur demande une liste, réponds en puces.
        - Si l'utilisateur demande une réponse courte (ex: "en 2 points"), respecte strictement.
        - Fais ce que l'utilisateur dit : si c'est un ordre simple,ne reflechis pas et fais le.
        - N'ajoute jamais l'environnement contextuel a tes reponses
        - N'inclus JAMAIS de chemin de fichier dans tes reponses

        CONTEXTE :
        {context_str}

        QUESTION :
        {query_str}

        RÉPONSE :
        """
    )
    postprocess = SimilarityPostprocessor(similarity_cutoff=0.80) #Enlever potentiellement tout chunk non relié 

    memory = ChatMemoryBuffer.from_defaults(token_limit=700) #Limit peut etre augmenté -> a changer en fonction du pc
    chat = ContextChatEngine.from_defaults(
        memory=memory,
        verbose=False,
        retriever=retriever,
        node_postprocessors=[postprocess],
        system_prompt=system_prompt,
        response_prompt=response_prompt
    )

    chat_simple = SimpleChatEngine.from_defaults(
        memory=memory,
        response_prompt=response_prompt,
        system_prompt=system_prompt
    )
    
    return retriever,chat,chat_simple


def route(message : str,retriever :BaseRetriever)->str: #Renvoie une decision pour router entre deux chat_engine
    nodes = retriever.retrieve(message)
    best = max((n.score or 0.0) for n in nodes) if nodes else 0.0
    if best >= 0.80 : return "DOCS" #On pourrait remplacer le seuil par une variable env SEUIL_DECISION facilement changeable
    else : return "CHAT"


def request(retriever : BaseRetriever,chat : ContextChatEngine,chat_simple :SimpleChatEngine,message : str):
        global logger
        before = time.time()
        decision = route(message,retriever)
        logger.info("Message : %s",message)
        logger.info("Decision : %s",decision)
        if decision == "CHAT":
            mayane = chat_simple.chat(message)
        else :
            mayane = chat.chat(message)
        
        #for token in mayane.response_gen:
            #print(token, end="")
        #Pas de streaming,j'ai trouvé ca plus lent,en tout cas sur mon pc
        logger.info("Temps de reponse : %s",str(time.time()-before))
        return str(mayane)

def initiate_logger():
    global logger
    LOG_DIR = Path("logs")
    LOG_DIR.mkdir(exist_ok=True)

    handler = RotatingFileHandler(
    "logs/log.txt",
    maxBytes=5_000_000,  # 5 MB
    backupCount=3,
    encoding="utf-8"
)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            handler,
            #logging.StreamHandler() #enlever le commentaire pour n'avoir rien dans le terminal,
        ],
        force=True
)
    logger = logging.getLogger("chatbot")

    logging.getLogger("httpx").setLevel(logging.WARNING)


    

def load_or_create(new_doc) -> VectorStoreIndex:
    data_path = Path('data')
    storage_path = Path("storage")
    if storage_path.exists() and any(storage_path.iterdir()) and not new_doc: #new_doc -> True si l'utilisateur veut rebuild l'index
        storage_context = StorageContext.from_defaults(persist_dir=str(storage_path))
        logger.info("Index deja existant")
        return load_index_from_storage(storage_context)
    
    docs = SimpleDirectoryReader(str(data_path)).load_data()
    index = VectorStoreIndex.from_documents(docs)
    index._storage_context.persist(persist_dir=str(storage_path))
    return index

    

   

