import os
import asyncio
import re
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
from backend.resume_knowledge import RESUME_KNOWLEDGE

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


STOP_WORDS = {"a", "an", "and", "are", "about", "can", "did", "do", "does", "for", "from", "he", "her", "his", "how", "i", "in", "is", "it", "me", "of", "on", "please", "shashi", "shashikant", "tell", "that", "the", "their", "there", "they", "this", "to", "was", "what", "when", "where", "which", "who", "why", "with", "would", "you", "your", "has", "have", "had"}


def terms(text: str) -> set[str]:
    words = {word for word in re.findall(r"[a-z0-9]+(?:\+[a-z0-9]+)?", text.lower()) if word not in STOP_WORDS and len(word) > 1}
    normalized = set()
    for word in words:
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and not word.endswith(("ss", "us")) and len(word) > 3:
            word = word[:-1]
        normalized.add(word)
    return normalized


def parse_resume_lines(path: Path) -> list[str]:
    """Extract searchable text from the active PDF; packaged facts cover deployments without the private PDF."""
    if not path.is_file():
        return []
    try:
        text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    except Exception:
        return []
    return [re.sub(r"\s+", " ", line).strip(" •–-\t") for line in text.splitlines() if len(line.strip()) >= 8]


def answer_from_qa(question: str) -> str:
    q = question.lower().strip()
    normalized_q = re.sub(r"[^a-z0-9 ]", "", q)
    query = terms(q)
    if re.search(r"\bshashi\s*\.?\s*ai\b", q):
        return next(fact["text"] for fact in RESUME_KNOWLEDGE if "Project SHASHI.AI" in fact["text"])
    profile_question = normalized_q in {"who is he", "who is shashi", "who is shashikant", "tell me about him", "tell me about shashi", "tell me about shashikant"} or bool(re.fullmatch(r"(?:please )?(?:can you )?tell me about (?:shashi|shashikant|him)", normalized_q))
    if profile_question:
        return QA[0][1]
    if any(term in q for term in ("machine learning", "deep learning", " ml", " dl", "ml expert", "dl expert")):
        return "Shashi's exposure to machine learning comes from a research internship, and it is not Shashi's main focus. Shashi is focused on AI engineering, especially agentic AI."

    aliases = {"12": {"12th", "senior", "secondary"}, "twelve": {"12th", "senior", "secondary"}, "10": {"10th", "secondary"}, "tenth": {"10th", "secondary"}, "gpa": {"cgpa"}, "college": {"institute", "nit", "university"}, "university": {"institute", "college", "nit"}, "phone": {"mobile", "contact"}, "languages": {"programming", "language"}, "language": {"programming"}, "role": {"internship", "experience"}, "work": {"experience", "project", "internship"}, "technologies": {"skills", "technology"}, "core": {"cs", "subject", "dsa", "algorithms", "oop", "operating", "database", "complexity", "fundamentals"}, "cs": {"subject", "dsa", "algorithms", "oop", "operating", "database", "complexity", "fundamentals"}, "subject": {"dsa", "algorithms", "oop", "operating", "database", "complexity", "fundamentals"}, "fundamental": {"dsa", "algorithms", "oop", "operating", "database", "complexity", "problem"}}
    query |= set().union(*(aliases.get(word, set()) for word in query))
    if not query:
        return FALLBACK
    if "project" in query and (query.intersection({"all", "three", "each", "list"}) or re.search(r"\bprojects\b", q)):
        return "Shashikant's three resume projects are SHASHI.AI, an AI recruiter chatbot that answers questions from a structured knowledge base; a multi-restaurant table booking platform with owner, customer and admin dashboards, live availability, JWT role-based access, REST APIs, MongoDB and cloud deployment; and an AI-powered resume analyzer that compares resumes with job descriptions, detects skill gaps, and generates interview questions and ATS-optimized resumes."
    if query.intersection({"cs", "subject", "dsa", "algorithms", "oop", "operating", "database", "complexity", "fundamentals"}) and query.intersection({"core", "cs", "subject", "knowledge", "fundamental", "know", "study"}):
        return "The resume lists data structures and algorithms, complexity analysis, object-oriented programming (OOP), operating systems (OS), database management systems (DBMS), and problem solving as Shashikant's computer science fundamentals."
    if query.intersection({"skill", "skills", "technology", "technologies"}):
        skill_answers = [QA[4][1]]
        skill_answers.extend(fact["text"] for fact in RESUME_KNOWLEDGE if "skills" in fact["keywords"])
        return " ".join(dict.fromkeys(skill_answers))
    candidates: list[tuple[float, str, int]] = []
    for question_text, answer in QA:
        searchable = terms(question_text) | terms(answer)
        overlap = query & searchable
        if overlap:
            coverage = len(overlap) / len(query)
            exact_question = SequenceMatcher(None, normalized_q, re.sub(r"[^a-z0-9 ]", "", question_text.lower())).ratio()
            candidates.append((coverage * 0.75 + exact_question * 0.25, answer, len(overlap)))
    for fact in RESUME_KNOWLEDGE:
        searchable = terms(fact["text"] + " " + " ".join(fact["keywords"]))
        overlap = query & searchable
        if overlap:
            coverage = len(overlap) / len(query)
            specificity = len(overlap) / max(1, len(searchable))
            candidates.append((coverage * 0.85 + specificity * 0.15, fact["text"], len(overlap)))
    for line in parse_resume_lines(RESUME_PATH):
        overlap = query & terms(line)
        if overlap:
            coverage = len(overlap) / len(query)
            specificity = len(overlap) / max(1, len(terms(line)))
            candidates.append((coverage * 0.85 + specificity * 0.15, line, len(overlap)))
    if not candidates:
        return FALLBACK
    candidates.sort(key=lambda item: (item[0], item[2]), reverse=True)
    best_score = candidates[0][0]
    if best_score < 0.30:
        return FALLBACK
    # Return multiple sourced facts only when the question clearly asks about a broad topic.
    selected = [candidates[0][1]]
    if len(query & {"skills", "skill", "project", "projects", "experience", "education", "course", "courses", "internship", "internships", "contact"}) > 0:
        selected.extend(item[1] for item in candidates[1:4] if item[0] >= max(0.32, best_score - 0.18))
    else:
        selected.extend(item[1] for item in candidates[1:3] if item[2] >= 2 and item[0] >= max(0.45, best_score - 0.16))
    return " ".join(dict.fromkeys(selected))


@app.get("/api/health")
def health():
    return {"ok": True, "resume_available": RESUME_PATH.exists()}


@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")
    return {"answer": answer_from_qa(question)}


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(400, "Please enter a question.")

    async def generate():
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
