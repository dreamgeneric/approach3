# token_api.py
import os, time, jwt
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

# Load env from .env first, then override with .local.env if present
load_dotenv(dotenv_path=".env", override=False)
load_dotenv(dotenv_path=".local.env", override=True)

app = FastAPI()

class TokenReq(BaseModel):
    identity: str
    room: str

@app.post("/token")
def token(req: TokenReq):
    now = int(time.time())
    payload = {
        "iss": os.environ["LIVEKIT_API_KEY"],
        "sub": req.identity,
        "nbf": now,
        "exp": now + 3600,
        "video": {"room": req.room, "roomCreate": True},
    }
    tok = jwt.encode(payload, os.environ["LIVEKIT_API_SECRET"], algorithm="HS256")
    return {"accessToken": tok}


