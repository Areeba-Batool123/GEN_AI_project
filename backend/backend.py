import os
import base64
import traceback
import json
import re
import httpx
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from google import genai
from google.genai import types
from dotenv import load_dotenv
from pathlib import Path

# ================= ENV =================
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL      = "gemini-2.5-flash"
EDIT_MODEL = "gemini-2.0-flash-exp-image-generation"  # ✅ FIXED: correct image editing model

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= PERSISTENT MEMORY =================
MEMORY_FILE = Path(__file__).parent / "session_memory.json"
IMAGE_FILE  = Path(__file__).parent / "session_image.jpg"

def save_memory(image_prompt: str, budget: str):
    with open(MEMORY_FILE, "w") as f:
        json.dump({"image_prompt": image_prompt, "budget": budget}, f)

def load_memory():
    if MEMORY_FILE.exists():
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
                return data.get("image_prompt"), data.get("budget")
        except:
            pass
    return None, None

def save_image_bytes(data: bytes):
    with open(IMAGE_FILE, "wb") as f:
        f.write(data)

def load_image_bytes() -> Optional[bytes]:
    if IMAGE_FILE.exists():
        with open(IMAGE_FILE, "rb") as f:
            return f.read()
    return None

last_image_prompt, last_budget = load_memory()

# ================= SYSTEM PROMPT =================
SYSTEM_PROMPT = """You are a professional AI interior designer.

RULES:
- Keep room layout SAME
- Do NOT move furniture unless asked
- Apply ONLY requested changes

SMART COMMANDS:
- "luxury" -> premium materials, warm lighting
- "clean/minimal" -> declutter, neutral tones
- "cozy" -> soft lighting, textures

BUDGET RULE:
- Respect user budget strictly
- Suggest affordable items

OUTPUT FORMAT:

🏠 summary
🛋️ furniture
🎨 palette
💰 budget breakdown (if budget given)
📐 tips
✨ vibe

IMAGE_PROMPT: <single line detailed prompt>
"""

# ================= REQUEST =================
class ChatRequest(BaseModel):
    message:   str
    style:     str
    color:     str
    room_type: str
    budget:    Optional[int] = None

# ================= HELPERS =================
def extract_image_prompt(text: str) -> str:
    for line in text.split("\n"):
        clean = re.sub(r'\*+', '', line).strip()
        clean = re.sub(r'^[^\x00-\x7F]+', '', clean).strip()
        if "IMAGE_PROMPT:" in clean:
            after = clean.split("IMAGE_PROMPT:")[1].strip()
            if after:
                return after
    match = re.search(r'IMAGE_PROMPT:\s*(.+)', text)
    if match:
        return match.group(1).strip()
    return ""

def clean_response(text: str) -> str:
    return "\n".join(
        line for line in text.split("\n")
        if "IMAGE_PROMPT:" not in line
    ).strip()

def generate_image_from_prompt(prompt: str) -> Optional[str]:
    """Fallback: text-to-image via Pollinations with retry."""
    if not prompt:
        return None
    # Trim prompt to avoid URL too long errors
    trimmed = prompt[:300]
    full_prompt = trimmed + ", photorealistic, 4k, interior photography, professional lighting"
    
    for attempt in range(3):  # retry up to 3 times
        try:
            print(f"[Pollinations] Attempt {attempt+1}...")
            response = httpx.get(
                f"https://image.pollinations.ai/prompt/{full_prompt}",
                params={"width": 800, "height": 500, "nologo": "true", "seed": 42},
                timeout=90.0,
                follow_redirects=True
            )
            if response.status_code == 200:
                print(f"[Pollinations] Success! {len(response.content)} bytes")
                return base64.b64encode(response.content).decode()
            print(f"[Pollinations] HTTP {response.status_code}")
        except httpx.TimeoutException:
            print(f"[Pollinations] Timeout on attempt {attempt+1}, retrying...")
        except Exception as e:
            print(f"[Pollinations ERROR] {e}")
            break
    return None

def edit_image_with_gemini(image_bytes: bytes, edit_prompt: str) -> Optional[str]:
    """
    ✅ FIXED: Use gemini-2.0-flash-exp-image-generation to edit the original room image.
    Returns base64 string of edited image.
    """
    if not image_bytes or not edit_prompt:
        return None
    try:
        print(f"[edit_image] Editing with prompt: {edit_prompt[:80]}...")

        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/jpeg"
        )

        instruction = (
            f"Edit this room interior photo. Apply ONLY this change: {edit_prompt}. "
            f"Keep everything else exactly the same — same layout, same furniture positions, same room. "
            f"Return a photorealistic edited version of this room."
        )

        # ✅ FIXED: types.Part(text=...) correct syntax
        res = client.models.generate_content(
            model=EDIT_MODEL,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(text=instruction),
                        image_part,
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE", "TEXT"],
            )
        )

        for part in res.candidates[0].content.parts:
            if hasattr(part, 'inline_data') and part.inline_data:
                print(f"[edit_image] Gemini returned image! {len(part.inline_data.data)} bytes")
                return base64.b64encode(part.inline_data.data).decode()

        print("[edit_image] No image in Gemini response — falling back to Pollinations")
        return None

    except Exception as e:
        print(f"[edit_image ERROR] {e}")
        traceback.print_exc()
        return None

def smart_enhance(msg: str) -> str:
    msg   = msg.lower()
    extra = ""
    if "luxury" in msg:
        extra += "luxury materials, premium furniture, warm lighting, "
    if "clean" in msg or "minimal" in msg:
        extra += "minimal design, decluttered space, neutral palette, "
    if "cozy" in msg:
        extra += "soft lighting, cozy textures, warm tones, "
    return extra

def object_enforce(msg: str) -> str:
    msg = msg.lower()
    if "dustbin" in msg or "bin" in msg:
        obj = "white dustbin"
        if "left"  in msg: obj += " on left side"
        if "right" in msg: obj += " on right side"
        if "under" in msg: obj += " under desk"
        return f"{obj}, {obj}, clearly visible {obj}"
    return ""

# ================= ROOT =================
@app.get("/")
def root():
    return {"status": "running 🚀"}

@app.get("/status")
def status():
    img_prompt, budget = load_memory()
    has_image = IMAGE_FILE.exists()
    return {
        "has_room":   bool(img_prompt),
        "has_image":  has_image,
        "budget":     budget,
        "preview":    (img_prompt[:80] + "...") if img_prompt else None
    }

# ================= ANALYZE =================
@app.post("/analyze")
async def analyze(
    image:     UploadFile    = File(...),
    style:     str           = Form(...),
    color:     str           = Form(...),
    room_type: str           = Form(...),
    budget:    Optional[str] = Form(None)
):
    global last_image_prompt, last_budget

    try:
        image_bytes = await image.read()

        # Save original image to disk for later edits
        save_image_bytes(image_bytes)
        print(f"[analyze] Saved original image: {len(image_bytes)} bytes")

        prompt = f"""{SYSTEM_PROMPT}

Room: {room_type}
Style: {style}
Color: {color}
Budget: {budget}

Analyze and redesign carefully. Keep layout same.
IMPORTANT: End your response with IMAGE_PROMPT: on its own line.
"""
        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/jpeg"
        )

        res = client.models.generate_content(
            model=MODEL,
            contents=[prompt, image_part]
        )

        text         = res.text
        image_prompt = extract_image_prompt(text)
        clean_text   = clean_response(text)

        print(f"[analyze] Extracted prompt: '{image_prompt[:80] if image_prompt else 'EMPTY'}'")

        last_image_prompt = image_prompt
        last_budget       = budget
        save_memory(image_prompt, budget or "")

        # For analyze: use Pollinations (full styled redesign)
        img = generate_image_from_prompt(image_prompt)

        return {
            "response":     clean_text,
            "image":        img,
            "image_prompt": image_prompt
        }

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# ================= CHAT =================
@app.post("/chat")
async def chat(req: ChatRequest):
    global last_image_prompt, last_budget

    if not last_image_prompt:
        last_image_prompt, last_budget = load_memory()

    try:
        if not last_image_prompt:
            raise HTTPException(
                status_code=400,
                detail="Pehle image upload karo aur Analyze karo"
            )

        smart = smart_enhance(req.message)
        obj   = object_enforce(req.message)

        extras = ", ".join(filter(None, [smart.strip(", "), obj.strip(", ")]))
        edit_description = req.message + (", " + extras if extras else "")

        context = f"Existing room style: {last_image_prompt}"

        prompt = f"""{SYSTEM_PROMPT}

Room: {req.room_type}
Style: {req.style}
Color: {req.color}
Budget: {req.budget or last_budget}

{context}

User Request: {req.message}

IMPORTANT: End your response with IMAGE_PROMPT: on its own line.
"""
        res = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        text         = res.text
        image_prompt = extract_image_prompt(text)
        clean_text   = clean_response(text)

        if image_prompt:
            last_image_prompt = image_prompt
            save_memory(last_image_prompt, str(last_budget or ""))

        # ✅ FIXED: Try Gemini image editing on original room image first
        original_image_bytes = load_image_bytes()

        if original_image_bytes:
            img = edit_image_with_gemini(original_image_bytes, edit_description)
            if not img:
                print("[chat] Gemini edit failed, falling back to Pollinations")
                img = generate_image_from_prompt(last_image_prompt)
        else:
            img = generate_image_from_prompt(last_image_prompt)

        return {
            "response":     clean_text,
            "image":        img,
            "image_prompt": last_image_prompt
        }

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))