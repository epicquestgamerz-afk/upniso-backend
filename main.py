from fastapi import FastAPI
import firebase_admin
from firebase_admin import credentials, firestore
from algorithm import UpnisoAlgorithmPipeline

app = FastAPI()

# ---------------------------
#  FIREBASE INITIALIZATION
# ---------------------------
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

# ---------------------------
#  TEST ROUTES
# ---------------------------
@app.get("/")
def root():
    return {"status": "Upniso Backend Running 🔥"}

@app.get("/test-write")
def write_test():
    doc_ref = db.collection("test").document("demo")
    doc_ref.set({"msg": "Hello from Upniso backend"})
    return {"status": "Write OK"}

@app.get("/test-read")
def read_test():
    doc = db.collection("test").document("demo").get()
    if doc.exists:
        return {"data": doc.to_dict()}
    return {"error": "Document not found"}

@app.post("/run-algo")
def run_algo():
    return {"result": "Algorithm connected successfully"}