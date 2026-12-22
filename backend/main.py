import json
import os
import asyncio
from email import policy
from email.parser import BytesParser
from pathlib import Path
from difflib import SequenceMatcher

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DEFAULT_RESUME = Path(__file__).resolve().parent / "Shashi_Resume.pdf"
RESUME_PATH = Path(os.getenv("RESUME_PATH", str(DEFAULT_RESUME))).expanduser()
QA = [
    ("Tell me about Shashi.", "Shashikant Tiwari is a pre-final year B.Tech student in Electronics and Communication Engineering at NIT Arunachal Pradesh (CGPA 7.93, class of 2028). Shashi builds full-stack web applications, is focused on AI, especially agentic AI, and is looking for software development internships."),
    ("Why should we hire Shashi?", "Shashi brings practical building experience and solid fundamentals: full-stack MERN projects, an AI-powered resume analyzer, a focus on agentic AI, and 450+ LeetCode problems solved."),
    ("What are Shashi's strengths?", "Problem solving, data structures and algorithms, and building complete applications from database to user interface, such as the restaurant booking platform."),
    ("What is Shashi's weakness?", "Shashi can spend too long trying to solve a problem alone before asking for help. Shashi is working on this by setting a time limit and then asking, with notes on what has already been tried."),
    ("What are Shashi's technical skills?", "C, C++, Python and JavaScript; React, Node.js, Express and MongoDB; AI integration in web apps; plus DSA, OOP, OS and DBMS."),
    ("What did Shashi do at IIT Patna?", "Shashi was a research intern in 2026 on a project to detect faults in electric vehicles, including building Python pipelines to clean and process sensor data."),
    ("What is Shashi's best project?", "A multi-restaurant table booking platform with owner, customer and admin dashboards, live availability checks, role-based access using JWT, and cloud deployment."),
    ("Has Shashi built anything with AI?", "Yes, a resume analyzer that compares resumes with job descriptions, finds skill gaps, generates interview questions and creates ATS-optimized resumes."),
    ("What does Shashi know about AI?", "Shashi is learning AI engineering with a focus on agentic AI, and has covered LLM basics, LLM API calls, prompt engineering, structured outputs and RAG foundations. Shashi has also integrated AI features into a resume analyzer."),
    ("How good is Shashi at coding?", "Shashi has solved 450+ problems on LeetCode and participated in 25+ contests, achieving a highest rating of 1558. Shashi has also solved 150+ additional problems on GeeksforGeeks."),
    ("Does Shashi have leadership or teamwork experience?", "Shashi is a coordinator of the Media Club at NIT AP and placed 5th in the college's TechFest Hackathon in 2025."),
    ("What is Shashi currently learning?", "Shashi is following the AI Engineer course by Padho with Pratyush and has completed 14 lectures, covering LLM fundamentals, prompt engineering and retrieval-augmented generation (RAG)."),
    ("Does Shashi understand LLMs?", "Shashi has studied tokens, context windows, temperature, why hallucinations happen, streaming, error handling and getting structured output from LLMs."),
    ("What does Shashi know about prompt engineering?", "Shashi has studied system prompts, few-shot and chain-of-thought prompting, prompt chaining and defending against prompt injection."),
    ("Does Shashi know RAG?", "Shashi has studied the foundations: chunking documents, embeddings, vector databases, and retrieving relevant text to ground an LLM's answer."),
    ("Has Shashi built AI agents?", "Agents are Shashi's next stage of learning: tool calling, the ReAct pattern, LangGraph, agent memory, MCP and multi-agent workflows."),
    ("What will Shashi learn next?", "Advanced RAG and evaluation, then AI agents and multi-agent systems, followed by monitoring, guardrails and deployment."),
    ("How can I contact Shashi?", "You can email shashikant.ece.24@nitap.ac.in."),
]
FALLBACK = "I don't have that information. Please email Shashi at shashikant.ece.24@nitap.ac.in."
app = FastAPI(title="Shashi AI Portfolio")


class ChatRequest(BaseModel):
    question: str
    history: list[dict[str, str]] = []


def read_resume(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    except Exception:
        return ""


def answer_from_qa(question: str) -> str:
    q = question.lower().strip()
    if any(term in q for term in ("machine learning", "deep learning", " ml", " dl", "ml expert", "dl expert")):
        return "Shashi's exposure to machine learning comes from a research internship, and it is not Shashi's main focus. Shashi is focused on AI engineering, especially agentic AI."
    best = max(QA, key=lambda pair: SequenceMatcher(None, q, pair[0].lower()).ratio())
    # Use the known answers for direct questions and never fabricate an answer.
    ratio = SequenceMatcher(None, q, best[0].lower()).ratio()
    tokens = set(q.replace("?", "").split())
    key_terms = set(best[0].lower().replace("?", "").replace("'s", "").split()) - {"what", "is", "are", "does", "did", "has", "how", "can", "i", "we", "you", "tell", "about", "the", "a", "an", "of", "to", "for", "shashi", "shashi's"}
    if ratio >= 0.72 or (key_terms and len(tokens & key_terms) >= min(2, len(key_terms))):
        return best[1]
    resume = read_resume(RESUME_PATH)
    terms = [t for t in tokens if len(t) > 3]
    if resume and terms:
        lines = [line.strip() for line in resume.splitlines() if line.strip() and sum(t in line.lower() for t in terms) >= min(2, len(terms))]
        if lines:
            return "From the current resume: " + " ".join(lines[:3])
    return FALLBACK


@app.get("/api/health")
def health():
    return {"ok": True, "resume_available": RESUME_PATH.exists()}


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")
    # Optional Groq generation stays grounded in the supplied Q&A and active resume.
    key = os.getenv("GROQ_API_KEY")
    if key:
        try:
            from groq import Groq
            context = "\n".join(f"Q: {q}\nA: {a}" for q, a in QA) + "\n\nResume text:\n" + read_resume(RESUME_PATH)
            result = Groq(api_key=key).chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                messages=[{"role": "system", "content": "Answer recruiter questions only from the provided candidate facts. Never infer or invent. Present Shashi's AI interest as agentic AI. Do not describe Shashi as an ML or deep learning expert. If asked directly about ML or DL, say the exposure comes from a research internship and it is not Shashi's main focus. Distinguish studied knowledge from planned learning. Do not claim agent-building experience. Write in concise, natural prose using plain text only. Do not use markdown, bullets, headings, emojis, or decorative symbols. If absent, reply exactly: " + FALLBACK + "\n\nFacts:\n" + context}, *request.history[-10:], {"role": "user", "content": question}],
            )
            return {"answer": result.choices[0].message.content or FALLBACK}
        except Exception:
            pass
    return {"answer": answer_from_qa(question)}


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")

    async def generate():
        key = os.getenv("GROQ_API_KEY")
        if key:
            try:
                from groq import Groq
                context = "\n".join(f"Q: {q}\nA: {a}" for q, a in QA) + "\n\nResume text:\n" + read_resume(RESUME_PATH)
                stream = Groq(api_key=key).chat.completions.create(
                    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                    messages=[{"role": "system", "content": "Answer recruiter questions only from the provided candidate facts. Never infer or invent. Present Shashi's AI interest as agentic AI. Do not describe Shashi as an ML or deep learning expert. If asked directly about ML or DL, say the exposure comes from a research internship and it is not Shashi's main focus. Distinguish studied knowledge from planned learning. Do not claim agent-building experience. Write in concise, natural prose using plain text only. Do not use markdown, bullets, headings, emojis, or decorative symbols. If absent, reply exactly: " + FALLBACK + "\n\nFacts:\n" + context}, *request.history[-10:], {"role": "user", "content": question}],
                    stream=True,
                )
                for chunk in stream:
                    content = chunk.choices[0].delta.content
                    if content:
                        yield content
                return
            except Exception:
                # If generation is unavailable, still return the grounded local answer.
                pass
        answer = answer_from_qa(question)
        for start in range(0, len(answer), 16):
            yield answer[start:start + 16]
            await asyncio.sleep(0.015)

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/resume")
def download_resume():
    if not RESUME_PATH.exists():
        raise HTTPException(404, "No resume is available yet.")
    return FileResponse(RESUME_PATH, filename="Shashi_Resume.pdf", media_type="application/pdf")


@app.post("/api/resume")
async def upload_resume(request: Request):
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type:
        raise HTTPException(415, "Upload a PDF using the file picker.")
    raw = await request.body()
    message = BytesParser(policy=policy.default).parsebytes((f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode() + raw)
    file_name, data = None, None
    for part in message.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            file_name = part.get_filename()
            data = part.get_payload(decode=True)
            break
    if not file_name or data is None:
        raise HTTPException(400, "Choose a resume PDF to upload.")
    if Path(file_name).suffix.lower() != ".pdf":
        raise HTTPException(415, "Please upload a PDF resume.")
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(413, "Resume must be 12 MB or smaller.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "The uploaded file is not a valid PDF.")
    RESUME_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESUME_PATH.write_bytes(data)
    return {"ok": True, "filename": file_name}


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
