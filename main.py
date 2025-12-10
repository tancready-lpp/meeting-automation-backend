import base64
import io
import os
import tempfile
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from pydub import AudioSegment
from openai import AsyncOpenAI
import httpx

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

class NotesResponse(BaseModel):
    detailed_notes: str
    executive_summary: str
    action_items: List[str]
    key_decisions: List[str]
    participants_mentioned: List[str]

class MeetingWorkflowRequest(BaseModel):
    audio_base64: str
    meeting_title: str
    meeting_date: str
    recipients: List[str]

class WorkflowResponse(BaseModel):
    google_doc_url: str
    action_items: List[str]
    transcript_preview: str

def convert_audio_sync(raw_bytes: bytes) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as inp:
        inp.write(raw_bytes)
        input_path = inp.name
    output = io.BytesIO()
    audio = AudioSegment.from_file(input_path)
    audio.export(output, format="mp3", bitrate="192k")
    os.unlink(input_path)
    return output.getvalue()

async def transcribe_audio(mp3_bytes: bytes) -> str:
    result = await client.audio.transcriptions.create(
        model="whisper-1",
        file=("meeting.mp3", mp3_bytes, "audio/mpeg"),
        response_format="text"
    )
    return result.text

async def generate_notes(transcript: str) -> NotesResponse:
    response = await client.beta.chat.completions.parse(
        model="gpt-5-mini",
        response_format=NotesResponse,
        messages=[
            {"role": "system","content":"You are an executive assistant. Generate structured notes from this transcript."},
            {"role": "user","content": transcript}
        ],
        max_completion_tokens=2500
    )
    return response.choices[0].message.parsed

async def create_google_doc(title: str, html: str) -> str:
    endpoint = os.getenv("PIPEDREAM_GOOGLE_DOCS_WEBHOOK")
    payload = {"title": title, "html": html}
    async with httpx.AsyncClient() as http:
        r = await http.post(endpoint, json=payload)
        r.raise_for_status()
        return f'https://docs.google.com/document/d/{r.json().get("documentId")}/edit'

async def send_email(recipients: List[str], subject: str, body: str):
    webhook = os.getenv("PIPEDREAM_GMAIL_WEBHOOK")
    async with httpx.AsyncClient() as http:
        await http.post(webhook, json={"to": recipients, "subject": subject, "html": body})

@app.post("/workflow", response_model=WorkflowResponse)
async def run_meeting_workflow(req: MeetingWorkflowRequest):
    raw_bytes = base64.b64decode(req.audio_base64)
    mp3_bytes = convert_audio_sync(raw_bytes)
    transcript = await transcribe_audio(mp3_bytes)
    notes = await generate_notes(transcript)
    html_doc = f"""
    <h1>Meeting Notes – {req.meeting_title}</h1>
    <h3>Date: {req.meeting_date}</h3>
    <h2>Executive Summary</h2>
    {notes.executive_summary}
    <h2>Action Items</h2>
    <ul>{''.join(f'<li>{a}</li>' for a in notes.action_items)}</ul>
    <h2>Detailed Notes</h2>
    {notes.detailed_notes}
    """
    doc_url = await create_google_doc(req.meeting_title, html_doc)
    await send_email(req.recipients, f"Meeting Notes – {req.meeting_title}", html_doc)
    return WorkflowResponse(
        google_doc_url=doc_url,
        action_items=notes.action_items,
        transcript_preview=transcript[:500]
    )
