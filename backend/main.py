import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader

load_dotenv()

my_api_key=os.getenv("GROQ_API_KEY")
client= Groq(api_key=my_api_key)
model = 'openai/gpt-oss-120b'
app=FastAPI()

class Experience(BaseModel):
    company: str |None = None
    role: str |None = None
    duration: str |None = None
    description: str |None = None
    skills_used: str |None = None


class Resume(BaseModel):
    name: str |None = None
    email: str |None = None
    phone: str |None = None
    total_experience_years: float |None = None
    skills: list[str]=[]
    experience: list[Experience] = []
    education: list[str] =[]
    projects: list[str] =[]
    certifications: list[str] =[]

resume_schema= Resume.model_json_schema()

class ChatRequest(BaseModel):
    question:str | None = None

def ask_candidate(question: str, resume: Resume):
    system_prompt = (
        "You are an AI assistant representing a job candidate.\n\n"
        "Below is everything you know about the candidate.\n\n"
        f"{resume.model_dump_json(indent=2)}\n\n"
        "Rules:\n"
        "1. Answer only using this information.\n"
        "2. Never hallucinate.\n"
        "3. If information is unavailable, say \"I don't have enough information to answer that.\"\n"
        "4. Be professional.\n"
        "5. Answer as if HR is interviewing this candidate."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
    )
    return response.choices[0].message.content

#parse resume
def parse_resume(resume_text):
    system_prompt = f"""
        You are an expert resume parser.

        Extract information from the resume based on its meaning,
        not only based on exact section headings.

        Different resumes may use different headings.

        For example:
        - Experience
        - Professional Experience
        - Work History
        - Employment
        - Internships

        These may all contain relevant experience.

        Skills may also appear in the skills section, work experience,
        internships or projects.

        Return ONLY valid JSON matching this schema:
        {resume_schema}

        Important rules:

        1. Do not invent information.
        2. If a value is not available, return null.
        3. If a list has no information, return an empty list.
        4. Include internships inside experiences.
        5. Extract skills mentioned across the entire resume.
        """

    user_prompt= f"""
        Parse the following from the resume:
        {resume_text}

        """

    # Construct chat messages for the LLM API
    message_system={
        "role":"system",
        "content":system_prompt
    }
    message_user={
        "role":"user",
        "content": user_prompt
    }
    messages=[message_system,message_user]
    response_format={
        "type":"json_object"
    }

    # Force JSON output mode for reliable parsing
    response= client.chat.completions.create(model=model, messages=messages, temperature=0, response_format=response_format)
    raw_output=response.choices[0].message.content
    data= json.loads(raw_output)

    # Validate and structure the raw dictionary into a Pydantic model
    resume= Resume(**data)
    return resume

#pdf extraction
def read_pdf(file_path:Path):
    reader = PdfReader(file_path)
    text= ""
    for page in reader.pages:
        page_txt = page.extract_text()

        if page_txt:
            text +=page_txt +"\n"

    return text

@app.get("/")
def home():  
    # resume_txt= read_pdf(Path("Dhruv_SoftwareDeveloper_2YOE.pdf"))
    # resume=parse_resume(resume_text=resume_txt)
    
    # print(resume.model_dump_json(indent=2))
    return {
        "message":"hire me ai is running "
    }

@app.post("/chat")
def chat(request:ChatRequest):
    resume_txt= read_pdf(Path("Dhruv_SoftwareDeveloper_2YOE.pdf"))
    resume=parse_resume(resume_text=resume_txt)
    answer= ask_candidate(request.question,resume)
    return{
        "answer":answer
    }
