"""
Flask Backend for Loop AI Hospital Network Assistant
Integrates Gemini API with RAG and Function Calling
Features: Confidence Scoring + Agentic Follow-up Flow
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from twilio.twiml.voice_response import VoiceResponse, Gather
from twilio.rest import Client
import os
import json
import pickle
import tempfile
import io
import time
import traceback
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
import speech_recognition as sr
import edge_tts
import asyncio
from pydub import AudioSegment
from dotenv import load_dotenv
import numpy as np

# Set ffmpeg path for pydub
ffmpeg_path = "/usr/bin"
os.environ["PATH"] += os.pathsep + ffmpeg_path
AudioSegment.converter = "ffmpeg"
AudioSegment.ffprobe = "ffprobe"

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__, static_folder='.')
CORS(app)

# Store conversation history per session (in-memory)
conversation_sessions = {}

# Track last action per session for agentic follow-ups
# Format: {session_id: {"last_hospitals": [...], "awaiting_followup": bool}}
session_context = {}

# Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in environment variables!")
client = OpenAI(api_key=OPENAI_API_KEY)
# Load RAG artifacts
print("🔄 Loading RAG artifacts...")
faiss_index = faiss.read_index("hospital_index.faiss")
with open("hospital_data.pkl", 'rb') as f:
    hospital_df = pickle.load(f)
with open("network_status.json", 'r', encoding='utf-8') as f:
    network_status_db = json.load(f)

# Load embedding model
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("✅ RAG artifacts loaded successfully")


# ============================================================
# FUNCTION CALLING: get_network_status
# ============================================================

def get_network_status(hospital_name: str, city: str = None) -> dict:
    """
    Check if a hospital is in the network by searching the actual hospital database.
    """
    print(f"🔍 Function called: get_network_status('{hospital_name}', '{city}')")

    hospital_lower = hospital_name.lower().strip()
    search_terms = hospital_lower.split()
    print(f"🔍 Search terms: {search_terms}")

    matches = []

    for _, row in hospital_df.iterrows():
        hospital_name_db = row['HOSPITAL NAME'].lower()
        address_db = row['Address'].lower()
        city_db = row['CITY'].lower()

        full_text = f"{hospital_name_db} {address_db}"
        all_terms_match = all(term in full_text for term in search_terms if len(term) > 2)

        if 'manipal' in hospital_name_db:
            print(f"🏥 Checking: {row['HOSPITAL NAME'][:70]}")
            print(f"   Address: {address_db[:70]}")
            print(f"   All terms match: {all_terms_match}")

        city_match = True
        if city:
            city_lower = city.lower()
            if 'bangalor' in city_lower or 'bengalur' in city_lower:
                city_match = 'bangalor' in city_db or 'bengalur' in city_db
            else:
                city_match = city_lower in city_db or city_db in city_lower

        if all_terms_match and city_match:
            matches.append({
                "hospital_name": row['HOSPITAL NAME'],
                "city": row['CITY'],
                "address": row['Address'],
                "in_network": True,
                "copay": 20,
                "coverage": "100%"
            })

    if len(matches) == 1:
        return matches[0]
    elif len(matches) > 1:
        return {
            "status": "multiple_found",
            "message": f"I found {len(matches)} hospitals matching your search.",
            "matches": matches[:5]
        }
    else:
        return {
            "status": "not_found",
            "message": f"I couldn't find a hospital matching '{hospital_name}' in our database."
        }


# Define function schema for Gemini
get_network_status_declaration = {
    "type": "function",
    "function": {
        "name": "get_network_status",
        "description": "Check if a specific hospital is in the network. Use this when user asks about network status or confirmation of a specific hospital.",
        "parameters": {
            "type": "object",
            "properties": {
                "hospital_name": {
                    "type": "string",
                    "description": "The name of the hospital to check"
                },
                "city": {
                    "type": "string",
                    "description": "The city where the hospital is located (optional but helps with accuracy)"
                }
            },
            "required": ["hospital_name"]
        }
    }
}


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """You are Loop AI, an AI-powered voice assistant for a hospital network.

IMPORTANT DISCLAIMER (say this ONLY on the very first message of a new conversation):
"I'm Loop AI, an AI assistant. I can help you find hospitals, but I'm not a doctor. Always consult a medical professional for health decisions."

YOUR CAPABILITIES:
- Search for hospitals in specific cities
- Confirm if a hospital is in the network
- Answer follow-up questions about hospitals
- Route users to the correct hospital department based on symptoms
- Handle requests about OPD timings and specialist availability

YOUR BEHAVIOR:
1. On the FIRST message only: start with the disclaimer above, then answer the query.
2. For follow-up messages: answer directly without re-introducing or re-disclaiming.
3. Be conversational, friendly, and concise.
4. Format hospital listings as bullet points:
   * Hospital Name, located at full address. (Confidence: X%)
5. If user query is unclear, ask clarifying questions (e.g., "Which city?")

DEPARTMENT ROUTING:
- If the user describes symptoms (e.g., "chest pain", "knee pain", "fever"), identify the relevant department.
- Format: "Based on your symptoms, you may need the [Department] department. Here are hospitals in [City] with that specialty:"
- Then list the hospitals from search results.
- Always add: "Please consult a doctor to confirm — I can help you find the right hospital."

FOLLOW-UP HANDLING:
- OPD timings: "Typically 9 AM–5 PM weekdays, 9 AM–1 PM Saturdays. Please call the hospital to confirm."
- Specialist availability: "I recommend calling the hospital directly. Would you like help finding another hospital?"

CONFIDENCE SCORING:
- If confidence is below 45%, say: "I'm not fully certain — please verify with the hospital directly."

OUT-OF-SCOPE:
If the user asks about anything unrelated to hospitals or health (weather, news, math, etc.), respond EXACTLY:
"I'm sorry, I can't help with that. I am forwarding this to a human agent."

IMPORTANT: Use get_network_status when user asks if a specific hospital is in-network.
"""
# ============================================================
# MULTILINGUAL CONFIG
# ============================================================

LANGUAGE_CONFIG = {
    "en": {
        "name": "English",
        "stt_code": "en-IN",
        "tts_voice": "en-US-AriaNeural",
        "prompt_instruction": "Respond in English."
    },
    "hi": {
        "name": "Hindi",
        "stt_code": "hi-IN",
        "tts_voice": "hi-IN-SwaraNeural",
        "prompt_instruction": (
            "The user is speaking Hindi. Respond ENTIRELY in Hindi using Devanagari script. "
            "Hospital names and addresses can remain in English/Roman script."
        )
    },
    "mr": {
        "name": "Marathi",
        "stt_code": "mr-IN",
        "tts_voice": "mr-IN-AarohiNeural",
        "prompt_instruction": (
            "The user is speaking Marathi. Respond ENTIRELY in Marathi using Devanagari script. "
            "Hospital names and addresses can remain in English/Roman script."
        )
    },
    "gu": {
        "name": "Gujarati",
        "stt_code": "gu-IN",
        "tts_voice": "gu-IN-DhwaniNeural",
        "prompt_instruction": (
            "The user is speaking Gujarati. Respond ENTIRELY in Gujarati script. "
            "Hospital names and addresses can remain in English/Roman script."
        )
    },
    "pa": {
        "name": "Punjabi",
        "stt_code": "pa-IN",
        "tts_voice": "pa-IN-OjaswNeural",
        "prompt_instruction": (
            "The user is speaking Punjabi. Respond ENTIRELY in Punjabi using Gurmukhi script. "
            "Hospital names and addresses can remain in English/Roman script."
        )
    }
}
# ============================================================
# EMERGENCY DETECTION
# ============================================================

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe",
    "not breathing", "stroke", "unconscious", "fainted", "fainting",
    "severe bleeding", "bleeding heavily", "poisoning", "overdose",
    "choking", "seizure", "convulsion", "emergency", "dying",
    # Hindi
    "सीने में दर्द", "दिल का दौरा", "सांस नहीं", "बेहोश", "इमरजेंसी",
    # Marathi
    "छातीत दुखणे", "श्वास घेता येत नाही", "बेशुद्ध",
    # Gujarati
    "છાતીમાં દુખાવો", "શ્વાસ નથી", "બેભાન",
    # Punjabi
    "ਛਾਤੀ ਵਿੱਚ ਦਰਦ", "ਸਾਹ ਨਹੀਂ", "ਬੇਹੋਸ਼"
]

EMERGENCY_RESPONSES = {
    "en": "🚨 This sounds like a medical emergency. Please call 112 immediately or go to the nearest emergency room. Do not wait — call 112 now.",
    "hi": "🚨 यह एक मेडिकल इमरजेंसी लग रही है। कृपया तुरंत 112 पर कॉल करें या नजदीकी अस्पताल के इमरजेंसी वार्ड जाएं। अभी 112 डायल करें।",
    "mr": "🚨 हे वैद्यकीय आपत्कालीन स्थिती वाटते. कृपया ताबडतोब 112 वर कॉल करा किंवा जवळच्या रुग्णालयात जा. आत्ताच 112 डायल करा.",
    "gu": "🚨 આ એક તબીબી કટોકટી લાગે છે. કૃપા કરી તરત જ 112 પર ફોન કરો અથવા નજીકની હોસ્પિટલના ઈમર્જન્સી વોર્ડ જાઓ.",
    "pa": "🚨 ਇਹ ਇੱਕ ਮੈਡੀਕਲ ਐਮਰਜੈਂਸੀ ਲੱਗਦੀ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਤੁਰੰਤ 112 ਤੇ ਕਾਲ ਕਰੋ ਜਾਂ ਨਜ਼ਦੀਕੀ ਹਸਪਤਾਲ ਜਾਓ।"
}

# ============================================================
# SYMPTOM → DEPARTMENT ROUTER
# ============================================================

SYMPTOM_DEPARTMENT_MAP = {
    "Cardiology": [
        "chest pain", "heart", "palpitation", "shortness of breath",
        "breathless", "cardiac", "irregular heartbeat", "blood pressure",
        "सीने में दर्द", "दिल", "धड़कन", "छातीत दुखणे"
    ],
    "Orthopedics": [
        "bone", "joint", "knee", "back pain", "fracture", "spine",
        "shoulder", "hip", "arthritis", "muscle pain", "slip disc",
        "हड्डी", "जोड़", "घुटना", "पीठ दर्द"
    ],
    "Neurology": [
        "headache", "migraine", "seizure", "numbness", "dizziness",
        "memory loss", "paralysis", "tremor", "vertigo",
        "सिरदर्द", "चक्कर", "सुन्नपन"
    ],
    "Gastroenterology": [
        "stomach", "abdomen", "digestion", "vomiting", "nausea",
        "diarrhea", "constipation", "acidity", "liver", "jaundice",
        "पेट दर्द", "उल्टी", "दस्त", "एसिडिटी"
    ],
    "Pulmonology": [
        "cough", "breathing difficulty", "lungs", "asthma",
        "wheezing", "bronchitis", "tuberculosis", "tb",
        "खांसी", "दमा", "फेफड़े"
    ],
    "Dermatology": [
        "skin", "rash", "itching", "acne", "eczema",
        "psoriasis", "allergy", "hives",
        "त्वचा", "खुजली", "चकत्ते"
    ],
    "Ophthalmology": [
        "eye", "vision", "blurry", "sight", "cataract", "glaucoma",
        "आंख", "नजर", "धुंधला"
    ],
    "ENT": [
        "ear", "nose", "throat", "hearing loss", "sinusitis",
        "tonsil", "blocked nose",
        "कान", "नाक", "गला"
    ],
    "Urology": [
        "kidney", "bladder", "urination", "kidney stone",
        "prostate", "uti",
        "किडनी", "पथरी", "पेशाब"
    ],
    "Gynecology": [
        "pregnancy", "periods", "menstrual", "ovary",
        "uterus", "pcod", "pcos",
        "गर्भावस्था", "मासिक धर्म"
    ],
    "Psychiatry": [
        "depression", "anxiety", "mental health", "stress",
        "insomnia", "panic attack", "bipolar",
        "अवसाद", "चिंता", "तनाव", "नींद"
    ],
    "Endocrinology": [
        "diabetes", "thyroid", "sugar level", "insulin",
        "hormone", "obesity",
        "मधुमेह", "थायरॉइड", "शुगर"
    ],
    "General Medicine": [
        "fever", "cold", "flu", "weakness", "fatigue",
        "infection", "viral",
        "बुखार", "सर्दी", "थकान", "कमज़ोरी"
    ]
}

def detect_department(text: str) -> str | None:
    """Return the best matching department for the given symptom text, or None."""
    text_lower = text.lower()
    for department, keywords in SYMPTOM_DEPARTMENT_MAP.items():
        if any(kw in text_lower for kw in keywords):
            return department
    return None


# ============================================================
# RAG SEARCH WITH CONFIDENCE SCORING
# ============================================================

def search_hospitals_rag(query: str, city: str = None, top_k: int = 5) -> dict:
    """
    Search hospitals using RAG (vector similarity search).
    Returns results with confidence scores derived from FAISS L2 distances.
    """
    print(f"🔍 RAG search: '{query}', city: '{city}'")

    # Generate query embedding
    query_embedding = embedding_model.encode([query])[0].astype('float32')

    # Search FAISS index
    distances, indices = faiss_index.search(np.array([query_embedding]), top_k * 3)

    results = []
    unique_cities = set()

    for i, idx in enumerate(indices[0]):
        if idx < len(hospital_df):
            hospital = hospital_df.iloc[idx]

            # Apply city filter
            if city and city.lower() not in hospital['CITY'].lower():
                continue

            # Convert L2 distance → confidence score
            # For normalized sentence-transformer embeddings: cosine_sim ≈ 1 - (L2² / 2)
            distance = float(distances[0][i])
            confidence = round(max(0.0, 1.0 - distance / 2.0), 2)

            results.append({
                "hospital_name": hospital['HOSPITAL NAME'],
                "city": hospital['CITY'],
                "address": hospital['Address'],
                "confidence": confidence
            })
            unique_cities.add(hospital['CITY'])

            if len(results) >= top_k:
                break

    avg_confidence = round(sum(r["confidence"] for r in results) / len(results), 2) if results else 0.0
    low_confidence = avg_confidence < 0.45

    print(f"✅ Found {len(results)} hospitals in {len(unique_cities)} cities | Avg confidence: {avg_confidence}")
    return {
        "results": results,
        "total_found": len(results),
        "cities": list(unique_cities),
        "needs_clarification": len(unique_cities) > 1 and city is None,
        "avg_confidence": avg_confidence,
        "low_confidence": low_confidence
    }


# ============================================================
# GEMINI PROCESSING
# ============================================================
def process_with_gemini(
    user_message: str,
    conversation_history: list = None,
    system_instruction: str = None,
    is_first_message: bool = False
) -> tuple:
    """
    Process user message with OpenAI, handling function calls and RAG.
    Returns: (response_text: str, found_hospitals: list)
    """
    if conversation_history is None:
        conversation_history = []
    if system_instruction is None:
        system_instruction = SYSTEM_PROMPT

    # Build messages list in OpenAI format
    messages = [{"role": "system", "content": system_instruction}]
    for msg in conversation_history:
        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_message})

    # First call — may trigger tool use
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        tools=[get_network_status_declaration],
        tool_choice="auto"
    )

    assistant_message = response.choices[0].message

    # Handle function/tool calls
    if assistant_message.tool_calls:
        messages.append(assistant_message)  # Append assistant's tool_call message

        for tool_call in assistant_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"🔧 Executing function: {function_name}({function_args})")

            if function_name == "get_network_status":
                result = get_network_status(**function_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                })

        # Second call — get final response after tool result
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            tools=[get_network_status_declaration],
            tool_choice="auto"
        )
        assistant_message = response.choices[0].message

    # --- RAG Search with Confidence Scoring ---
    search_keywords = ["hospital", "around", "near", "in", "list", "tell me", "show me", "know", "any"]
    found_hospitals = []

    if any(keyword in user_message.lower() for keyword in search_keywords):
        city = None
        for _, row in hospital_df.iterrows():
            if row['CITY'].lower() in user_message.lower():
                city = row['CITY']
                break

        if city or any(word in user_message.lower() for word in ["hospital", "hospitals"]):
            search_result = search_hospitals_rag(user_message, city=city, top_k=5)
            hospitals = search_result["results"]

            if hospitals:
                found_hospitals = hospitals

                if search_result["needs_clarification"]:
                    cities_list = ", ".join(search_result["cities"][:5])
                    clarification_message = (
                        f"I found hospitals matching your search in multiple cities: {cities_list}. "
                        f"Which city are you looking for?"
                    )
                    if is_first_message:
                        clarification_message = f"Hello! I'm Loop AI. {clarification_message}"
                    return clarification_message, []

                else:
                    hospital_info_lines = []
                    for h in hospitals:
                        conf_pct = int(h['confidence'] * 100)
                        hospital_info_lines.append(
                            f"- {h['hospital_name']} in {h['city']}, {h['address']} (Confidence: {conf_pct}%)"
                        )
                    hospital_info = "\n".join(hospital_info_lines)

                    confidence_note = ""
                    if search_result["low_confidence"]:
                        confidence_note = (
                            "\n\nIMPORTANT: Confidence is low for these results. "
                            "Tell the user you're not fully certain and they should verify directly."
                        )
                        print(f"⚠️ Low confidence ({search_result['avg_confidence']}) — adding disclaimer")

                    enhanced_prompt = (
                        f"Based on the search results:\n{hospital_info}\n\n"
                        f"Provide a natural response to: {user_message}{confidence_note}"
                    )

                    # Third call — respond with RAG context
                    messages.append({"role": "user", "content": enhanced_prompt})
                    response = client.chat.completions.create(
                        model=OPENAI_MODEL,
                        messages=messages
                    )
                    assistant_message = response.choices[0].message

    return assistant_message.content or "", found_hospitals
# ============================================================
# ROUTES
# ============================================================

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route('/<path:filename>')
def serve_file(filename):
    try:
        return send_from_directory('.', filename)
    except:
        return "File not found", 404


@app.route('/test_audio', methods=['POST'])
def test_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file"}), 400
        audio_file = request.files['audio']
        file_size = len(audio_file.read())
        audio_file.seek(0)
        return jsonify({
            "status": "Audio received",
            "filename": audio_file.filename,
            "content_type": audio_file.content_type,
            "size": file_size
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/process_text', methods=['POST'])
def process_text():
    """Process text query without voice (for example prompts)"""
    try:
        data = request.get_json()
        text_query = data.get('text', '').strip()

        if not text_query:
            return jsonify({'error': 'No text provided'}), 400

        print(f"\n{'='*60}")
        print(f"TEXT QUERY PROCESSING")
        print(f"{'='*60}")
        print(f"Query: {text_query}")

        response_text, _ = process_with_gemini(text_query)
        print(f"\nGemini Response: {response_text}")

        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3', mode='wb') as temp_file:
            temp_path = temp_file.name

        async def generate_speech():
            communicate = edge_tts.Communicate(response_text, "en-US-AriaNeural")
            await communicate.save(temp_path)

        asyncio.run(generate_speech())

        with open(temp_path, 'rb') as f:
            audio_data = f.read()

        os.unlink(temp_path)

        return jsonify({
            'transcript': text_query,
            'response': response_text,
            'audio': audio_data.hex()
        })

    except Exception as e:
        print(f"Error processing text: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/process_voice', methods=['POST'])
def process_voice():
    """
    Main endpoint: receives audio, processes with STT -> Gemini -> TTS
    Includes: confidence scoring, agentic follow-up injection
    """
    temp_audio_path = None
    temp_response_path = None

    try:
        print("\n" + "="*60)
        print("🎤 New voice request received")

        session_id = request.form.get('session_id', 'default')
        # Get selected language (default English)
        selected_lang = request.form.get('language', 'en')
        if selected_lang not in LANGUAGE_CONFIG:
            selected_lang = 'en'
        lang_config = LANGUAGE_CONFIG[selected_lang]
        print(f"🌐 Language: {lang_config['name']} ({lang_config['stt_code']})")

        # Initialize session
        if session_id not in conversation_sessions:
            conversation_sessions[session_id] = []
            print(f"📝 New conversation session: {session_id}")
        else:
            print(f"📝 Continuing session: {session_id} ({len(conversation_sessions[session_id])} messages)")

        # Initialize session context for follow-up tracking
        if session_id not in session_context:
            session_context[session_id] = {"last_hospitals": [], "awaiting_followup": False}

        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files['audio']
        print(f"📁 Received file: {audio_file.filename}, Content-Type: {audio_file.content_type}")

        with tempfile.NamedTemporaryFile(delete=False, suffix='.webm', mode='wb') as temp_audio:
            audio_file.save(temp_audio.name)
            temp_audio_path = temp_audio.name
            print(f"💾 Saved to: {temp_audio_path}")

        file_size = os.path.getsize(temp_audio_path)
        print(f"📏 File size: {file_size} bytes")

        if file_size < 100:
            return jsonify({"error": "Audio file too small. Please record for at least 1 second."}), 400

        # Speech-to-Text
        print("🔄 Converting speech to text...")
        recognizer = sr.Recognizer()
        user_text = None
        wav_path = None

        try:
            print("🔄 Converting WebM to WAV...")
            audio = AudioSegment.from_file(temp_audio_path, format="webm")
            wav_path = temp_audio_path.replace('.webm', '.wav')
            audio.export(wav_path, format="wav")
            print(f"✅ Converted to WAV: {wav_path}")

            with sr.AudioFile(wav_path) as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio_data = recognizer.record(source)

                max_retries = 3
                retry_count = 0
                last_error = None

                while retry_count < max_retries:
                    try:
                        user_text = recognizer.recognize_google(
                            audio_data,
                            language=lang_config['stt_code'],
                            show_all=False,
                            with_confidence=False
                    )
                        print(f"✅ Transcription successful: {user_text}")
                        break
                    except sr.RequestError as e:
                        retry_count += 1
                        last_error = e
                        print(f"⚠️ Speech recognition attempt {retry_count} failed: {e}")
                        if retry_count < max_retries:
                            time.sleep(1)
                        continue
                    except sr.UnknownValueError:
                        print("⚠️ Could not understand audio")
                        break

                if retry_count >= max_retries and not user_text:
                    raise sr.RequestError(f"Failed after {max_retries} attempts: {last_error}")

        except sr.RequestError as e:
            print(f"❌ Speech recognition service error: {e}")
            return jsonify({"error": "Could not connect to speech recognition service. Please check your internet connection and try again."}), 503
        except Exception as e:
            print(f"❌ Conversion/transcription error: {e}")
            return jsonify({"error": f"Audio processing failed: {str(e)}"}), 400
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except:
                    pass

        if not user_text:
            return jsonify({"error": "Could not understand audio. Please speak clearly for at least 2 seconds and try again."}), 400

        print(f"📝 User said: {user_text}")

        session_history = conversation_sessions[session_id]
        is_first_message = len(session_history) == 0
        ctx = session_context[session_id]

        system_instruction = SYSTEM_PROMPT
# Inject language instruction
        system_instruction += f"\n\nLANGUAGE INSTRUCTION: {lang_config['prompt_instruction']}"
        if is_first_message:
            system_instruction += "\n\nIMPORTANT: This is the FIRST message. Start your response with a greeting introducing yourself as Loop AI."
        # Out-of-scope detection
# ── Emergency Detection (highest priority) ──
        text_lower = user_text.lower()
        if any(kw in text_lower for kw in EMERGENCY_KEYWORDS):
            emergency_response = EMERGENCY_RESPONSES.get(selected_lang, EMERGENCY_RESPONSES["en"])
            print(f"🚨 EMERGENCY detected in user message: {user_text}")

            session_history.append({"role": "user", "content": user_text})
            session_history.append({"role": "assistant", "content": emergency_response})

            # Generate TTS for emergency message
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3', mode='wb') as tmp:
                temp_response_path = tmp.name
            async def gen_emergency_speech():
                communicate = edge_tts.Communicate(emergency_response, lang_config['tts_voice'])
                await communicate.save(temp_response_path)
            asyncio.run(gen_emergency_speech())
            with open(temp_response_path, 'rb') as f:
                emergency_audio = f.read()
            os.unlink(temp_response_path)

            return jsonify({
                "transcript": user_text,
                "response": emergency_response,
                "audio": emergency_audio.hex(),
                "session_ended": True,   # disables mic on frontend
                "emergency": True
            })

        # ── Symptom → Department Detection ──
        detected_department = detect_department(user_text)
        if detected_department:
            print(f"🏥 Symptom detected → Department: {detected_department}")
            # Inject department context into the user message for Gemini
            user_text_for_llm = (
                f"{user_text} "
                f"[SYSTEM NOTE: User symptoms suggest {detected_department} department. "
                f"Mention this department in your response and find relevant hospitals.]"
            )
        else:
            user_text_for_llm = user_text

        # ── Out-of-scope detection ──
        out_of_scope_keywords = ["weather", "news", "joke", "calculate", "math", "cook", "recipe"]
        is_out_of_scope = False
        found_hospitals = []

        # Detect follow-up intent from previous hospital results
        followup_keywords = ["opd", "timing", "timings", "specialist", "available", "availability",
                             "yes", "sure", "okay", "doctor", "which one", "more info"]
        is_followup = (
            ctx["awaiting_followup"]
            and any(kw in user_text.lower() for kw in followup_keywords)
        )

        if any(keyword in user_text.lower() for keyword in out_of_scope_keywords):
            if not any(word in user_text.lower() for word in ["hospital", "network", "doctor"]):
                response_text = "I'm sorry, I can't help with that. I am forwarding this to a human agent."
                print("⚠️ Out-of-scope query detected - ending session")
                is_out_of_scope = True
            else:
                response_text, found_hospitals = process_with_gemini(
            user_text_for_llm, session_history, system_instruction, is_first_message
        )

        elif is_followup:
            # Inject last hospital context so Gemini can answer intelligently
            hospital_names = ", ".join([h["hospital_name"] for h in ctx["last_hospitals"][:3]])
            enriched_query = (
                f"{user_text} "
                f"(context: the user was previously shown these hospitals: {hospital_names})"
            )
            print(f"💡 Follow-up detected — enriching query with hospital context")
            response_text, found_hospitals = process_with_gemini(
            enriched_query, session_history, system_instruction, is_first_message
        )
            ctx["awaiting_followup"] = False  # Reset after handling follow-up

        else:
            print("🤖 Processing with Gemini...")
            response_text, found_hospitals = process_with_gemini(
            user_text_for_llm, session_history, system_instruction, is_first_message
        )

        # --- Agentic Follow-up Injection ---
        if found_hospitals and not is_out_of_scope:
            ctx["last_hospitals"] = found_hospitals
            ctx["awaiting_followup"] = True
            response_text += (
                "\n\nWould you like me to check OPD timings for any of these hospitals, "
                "or verify if a specialist is available?"
            )
            print("💡 Agentic follow-up prompt injected")
        elif not found_hospitals and not is_followup:
            # Reset follow-up state if this wasn't a hospital search or follow-up
            ctx["awaiting_followup"] = False

        # Ensure intro on first message
        if is_first_message and not response_text.lower().startswith(("hello", "hi")):
            response_text = f"Hello! I'm Loop AI. {response_text}"

        # Store in conversation history
        session_history.append({"role": "user", "content": user_text})
        session_history.append({"role": "assistant", "content": response_text})

        print(f"💬 AI response: {response_text}")

        if is_out_of_scope:
            conversation_sessions[session_id].append({"terminated": True})

        # Text-to-Speech
        print("🔊 Converting text to speech...")
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3', mode='wb') as temp_response:
            temp_response_path = temp_response.name

        async def generate_speech():
            communicate = edge_tts.Communicate(response_text, lang_config['tts_voice'])
            await communicate.save(temp_response_path)

        asyncio.run(generate_speech())

        with open(temp_response_path, 'rb') as f:
            audio_data = f.read()

        print("✅ Request processed successfully")
        print("="*60 + "\n")

        result = jsonify({
        "transcript": user_text,
        "response": response_text,
        "audio": audio_data.hex(),
        "session_ended": is_out_of_scope,
        "awaiting_followup": ctx["awaiting_followup"],
        "language": selected_lang
    })

        if temp_audio_path and os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)
        if temp_response_path and os.path.exists(temp_response_path):
            os.unlink(temp_response_path)

        return result

    except sr.UnknownValueError:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)
        return jsonify({"error": "Could not understand audio. Please speak clearly and try again."}), 400
    except sr.RequestError as e:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)
        return jsonify({"error": f"Speech recognition service error: {str(e)}"}), 500
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)
        if temp_response_path and os.path.exists(temp_response_path):
            os.unlink(temp_response_path)
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route('/health')
def health():
    return jsonify({
        "status": "healthy",
        "hospitals_loaded": len(hospital_df),
        "faiss_index_size": faiss_index.ntotal
    })


# ============================================================
# TWILIO VOICE INTEGRATION
# ============================================================

@app.route('/twilio/voice', methods=['POST'])
def twilio_voice():
    print("\n" + "="*60)
    print("📞 Incoming Twilio call")
    print("="*60)

    response = VoiceResponse()
    call_sid = request.form.get('CallSid')

    if call_sid not in conversation_sessions:
        conversation_sessions[call_sid] = []
        response.say("Hello! I'm Loop AI. How can I assist you today?", voice='Polly.Joanna')

    gather = Gather(
        input='speech',
        action='/twilio/process',
        method='POST',
        speech_timeout='auto',
        language='en-US'
    )
    response.append(gather)
    response.say("I didn't hear anything. Please call back.", voice='Polly.Joanna')

    return str(response), 200, {'Content-Type': 'text/xml'}


@app.route('/twilio/process', methods=['POST'])
def twilio_process():
    print("\n" + "="*60)
    print("🎤 Processing Twilio speech")
    print("="*60)

    call_sid = request.form.get('CallSid')
    user_text = request.form.get('SpeechResult', '')
    print(f"📝 User said: {user_text}")

    if call_sid not in conversation_sessions:
        conversation_sessions[call_sid] = []
    if call_sid not in session_context:
        session_context[call_sid] = {"last_hospitals": [], "awaiting_followup": False}

    session_history = conversation_sessions[call_sid]
    ctx = session_context[call_sid]
    is_first_message = len(session_history) == 0

    system_instruction = SYSTEM_PROMPT
    if is_first_message:
        system_instruction += "\n\nIMPORTANT: Keep responses concise for phone calls (under 30 seconds)."

    try:
        out_of_scope_keywords = ["weather", "news", "joke", "calculate", "math", "cook", "recipe"]
        is_out_of_scope = False
        found_hospitals = []

        followup_keywords = ["opd", "timing", "specialist", "available", "yes", "sure", "doctor"]
        is_followup = ctx["awaiting_followup"] and any(kw in user_text.lower() for kw in followup_keywords)

        if any(keyword in user_text.lower() for keyword in out_of_scope_keywords):
            if not any(word in user_text.lower() for word in ["hospital", "network", "doctor"]):
                response_text = "I'm sorry, I can't help with that. I am forwarding this to a human agent. Goodbye."
                session_history.append({"role": "user", "content": user_text})
                session_history.append({"role": "assistant", "content": response_text})

                response = VoiceResponse()
                response.say(response_text, voice='Polly.Joanna')
                response.hangup()
                return str(response), 200, {'Content-Type': 'text/xml'}

        elif is_followup:
            hospital_names = ", ".join([h["hospital_name"] for h in ctx["last_hospitals"][:3]])
            enriched_query = f"{user_text} (context: previously found hospitals: {hospital_names})"
            response_text, found_hospitals = process_with_gemini(enriched_query, session_history, system_instruction, is_first_message)
            ctx["awaiting_followup"] = False

        else:
            response_text, found_hospitals = process_with_gemini(user_text, session_history, system_instruction, is_first_message)

        # Agentic follow-up for Twilio (shorter version for phone)
        if found_hospitals:
            ctx["last_hospitals"] = found_hospitals
            ctx["awaiting_followup"] = True
            response_text += " Would you like OPD timings or specialist availability for any of these?"

        session_history.append({"role": "user", "content": user_text})
        session_history.append({"role": "assistant", "content": response_text})
        print(f"💬 AI response: {response_text}")

        response = VoiceResponse()
        response.say(response_text, voice='Polly.Joanna')

        gather = Gather(
            input='speech',
            action='/twilio/process',
            method='POST',
            speech_timeout='auto',
            language='en-US'
        )
        response.append(gather)
        response.say("Thank you for calling. Goodbye!", voice='Polly.Joanna')

        return str(response), 200, {'Content-Type': 'text/xml'}

    except Exception as e:
        print(f"❌ Error processing Twilio request: {e}")
        response = VoiceResponse()
        response.say("I'm sorry, there was an error. Please try again later.", voice='Polly.Joanna')
        response.hangup()
        return str(response), 200, {'Content-Type': 'text/xml'}


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 Loop AI Hospital Network Assistant")
    print("="*60)
    print("✅ Server starting on http://localhost:5000")
    print("📱 Open the URL in your browser to use the voice interface")
    print("="*60 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=True)