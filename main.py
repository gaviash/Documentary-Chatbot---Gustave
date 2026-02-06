#Python 3.11.9
from chatbot import request,at_start
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from pathlib import Path

#Modeles pydantic
class ChatRequest(BaseModel):
    message : str

class ChatResponse(BaseModel):
    answer : str


app = FastAPI()

#Endpoints de l'API
#Charger modele,embedding,construire index et initialiser deux chatengine
@app.on_event("startup")
def startup():
    global retriever,chat,chat_simple
    retriever,chat,chat_simple = at_start(True,False)

#Afficher le front
@app.get("/",response_class=HTMLResponse)
def root():
    return Path("front/index.html").read_text(encoding="utf-8")

#POST /chat -> Poser une question au chatbot
@app.post("/chat",response_model=ChatResponse)
def discuss(query : ChatRequest):
    prompt = query.message
    return ChatResponse(answer=request(retriever,chat,chat_simple,prompt))

#POST /index -> rebuild l'index si on y met plusieurs documents
@app.post("/index")
def rebuild():
    global retriever,chat,chat_simple
    retriever,chat,chat_simple = at_start(False,True)
    return True
