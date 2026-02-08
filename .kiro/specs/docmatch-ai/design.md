# DocMatch AI - Design Document

## Project Overview

**Project Name:** DocMatch AI  
**Version:** 1.0  
**Target:** AI for Bharat Hackathon  
**Last Updated:** February 8, 2026

## Executive Summary

This document provides the complete technical design for DocMatch AI, an AI-powered multilingual doctor recommendation system. The design follows a 7-phase pipeline architecture with dual-AI processing (Gemini + MedGemma), hybrid ML safety triage, and a transparent 4-dimension scoring system.

---

## 1. SYSTEM ARCHITECTURE

### 1.0 Requirements Traceability

This design document addresses all functional requirements (FR-2.1 through FR-2.9) and non-functional requirements (NFR-3.1 through NFR-3.6) specified in the requirements document. The following table maps major requirement sections to design components:

| Requirement Section | Design Component(s) |
|---------------------|---------------------|
| FR-2.1 Multilingual Intake | Section 2.1 Mobile Application, Section 2.3 Gemini Integration |
| FR-2.2 Clinical Analysis | Section 2.4 MedGemma Integration, Section 2.5 CaseCard |
| FR-2.3 Safety Triage | Section 2.6 Safety Triage System |
| FR-2.4 Doctor Data Management | Section 4 Data Acquisition Pipeline, Section 3 Database Design |
| FR-2.5 Semantic Matching | Section 2.7 Vector Embedding and Search |
| FR-2.6 Doctor Scoring | Section 2.8 Doctor Scoring Engine |
| FR-2.7 Explanation Generation | Section 2.3 Gemini Integration |
| FR-2.8 User Interface | Section 2.1 Mobile Application |
| FR-2.9 Data Logging | Section 3 Database Design |
| NFR-3.1 Performance | Section 5 Deployment Architecture, Section 7 Testing Strategy |
| NFR-3.2 Security | Section 6 Security Design |
| NFR-3.3 Usability | Section 2.1 Mobile Application |
| NFR-3.4 Reliability | Section 8 Monitoring and Observability |
| NFR-3.5 Maintainability | All sections (code structure and documentation) |
| NFR-3.6 Cost | Section 5 Deployment Architecture |

### 1.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                              │
│                  React Native App (Expo)                         │
│           iOS + Android + Web (single codebase)                  │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTPS REST API calls
┌──────────────────────────▼──────────────────────────────────────┐
│                       BACKEND LAYER                              │
│                FastAPI (Python 3.11+)                            │
│              Hosted on Google Cloud Run                          │
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │
│  │ /intake  │  │ /triage  │  │ /match   │  │ /explain       │  │
│  │ endpoint │  │ endpoint │  │ endpoint │  │ endpoint       │  │
│  └──────────┘  └──────────┘  └──────────┘  └────────────────┘  │
└───────┬──────────────┬──────────────┬──────────────┬───────────┘
        │              │              │              │
┌───────▼──────┐ ┌─────▼──────┐ ┌────▼─────┐ ┌─────▼──────────┐
│ Gemini 1.5   │ │ MedGemma   │ │ Pinecone │ │ Supabase       │
│ Flash        │ │ 4B         │ │ Vector   │ │ PostgreSQL     │
│ Google AI    │ │ HuggingFace│ │ Database │ │ + Auth         │
│ Studio API   │ │ Endpoints  │ │          │ │                │
└──────────────┘ └────────────┘ └──────────┘ └────────────────┘
                                     │              │
                              ┌──────▼──────┐       │
                              │ OpenAI      │       │
                              │ Embeddings  │       │
                              │ API         │       │
                              └─────────────┘       │
                                              ┌─────▼──────────┐
                                              │ PubMed API     │
                                              │ (Data Source)  │
                                              └────────────────┘
```

### 1.2 Data Flow Pipeline

![DocMatch AI System Flow Diagram](../../../assets/system-flow-diagram.png)

**Detailed Flow Description:**

```
Patient Input (Hindi/Tamil/EN)
    │
    ▼
Gemini 1.5 Flash ──── Clarify + Extract + Translate to English
    │
    ▼
MedGemma ──── Normalize symptoms + Map specialties + Detect red flags
    │
    ▼
CaseCard (canonical merged record)
    │
    ├──► Safety Triage (Hard Rules + XGBoost ML Classifier)
    │       │
    │       ├── EMERGENCY → Show 112/108 + Nearest Hospital (STOP)
    │       ├── URGENT → Proceed with availability priority
    │       └── ROUTINE → Proceed normally
    │
    ▼
Case Embedding (via OpenAI text-embedding-3-large, 3072 dimensions)
    │
    ▼
Pinecone Vector Search (top 100 candidates with metadata filters)
    │
    ▼
Supabase Full Profile Fetch (for 100 candidates)
    │
    ▼
4-Dimension MCDA Scoring (17 sub-factors)
    │
    ▼
Top 5 Doctors (sorted by final score)
    │
    ▼
Gemini 1.5 Flash ──── Generate "Why this doctor?" in patient's language
    │
    ▼
Patient sees results + explanations + books appointment
    │
    ▼
Feedback logged to Supabase (for future weight optimization)
```

---

## 2. COMPONENT DESIGN

### 2.1 Mobile Application (React Native / Expo)


**Technology Stack:**
- Framework: React Native with Expo SDK 51+
- Language: TypeScript
- State Management: React Context API / Redux
- Navigation: React Navigation
- HTTP Client: Axios
- UI Components: React Native Paper / Native Base

**Screen Components:**

1. **LanguageSelectionScreen**
   - Displays 3 language buttons (English, Hindi, Tamil)
   - Stores selection in AsyncStorage
   - Navigates to SymptomInputScreen

2. **SymptomInputScreen**
   - Text input field with multilingual keyboard support
   - Voice input button (uses device microphone)
   - Photo upload button (camera/gallery access)
   - Optional context form (age, gender, city, preferences)
   - Submit button

3. **ConversationScreen**
   - Chat interface for AI clarification questions
   - Message bubbles (patient vs AI)
   - Loading indicator during AI processing
   - Auto-scroll to latest message

4. **LoadingScreen**
   - Progress indicator
   - Status messages ("Analyzing symptoms...", "Finding doctors...")
   - Estimated time remaining

5. **EmergencyScreen**
   - Red alert banner
   - Emergency contact numbers (112, 108)
   - Nearest hospital map integration
   - First aid instructions in patient's language
   - Call button for direct dialing

6. **ResultsScreen**
   - Urgency banner (if URGENT)
   - Top 5 doctor cards in ranked order
   - Each card shows: photo, name, specialty, city, rating, match tags
   - "Book" and "Why?" buttons per card
   - Filter/sort options

7. **DoctorDetailScreen**
   - Full explanation in patient's language
   - Audio playback button
   - Score breakdown visualization (radar chart)
   - Publication highlights
   - Languages, availability, fee information
   - Action buttons: Book, Visit Website, Save, Share

8. **FeedbackScreen**
   - Star rating (1-5)
   - Yes/No relevance question
   - Optional comments text area
   - Submit button

**State Management:**
```typescript
interface AppState {
  language: 'en' | 'hi' | 'ta';
  conversationId: string | null;
  caseCard: CaseCard | null;
  recommendations: Doctor[];
  loading: boolean;
  error: string | null;
}
```

### 2.2 Backend API (FastAPI)

**Technology Stack:**
- Framework: FastAPI 0.100+
- Language: Python 3.11+
- ASGI Server: Uvicorn
- Validation: Pydantic
- HTTP Client: httpx
- Async Support: asyncio

**API Endpoints:**

**POST /api/intake**
```python
@app.post("/api/intake")
async def intake_conversation(request: IntakeRequest) -> IntakeResponse:
    """
    Handles conversational symptom intake with Gemini.
    
    Request:
        - message: str (patient's message)
        - language: str (en/hi/ta)
        - conversation_id: Optional[str]
        - image_urls: List[str]
        - context: Optional[PatientContext]
    
    Response:
        - conversation_id: str
        - response_text: str (AI response in patient's language)
        - is_complete: bool
        - extracted_data: Optional[ExtractedData]
    """
    pass
```

**POST /api/triage**
```python
@app.post("/api/triage")
async def triage_case(request: TriageRequest) -> TriageResponse:
    """
    Performs safety triage on completed CaseCard.
    
    Request:
        - case_id: str
    
    Response:
        - triage_level: str (EMERGENCY/URGENT/ROUTINE)
        - confidence: float
        - hard_rule_triggered: bool
        - ml_probabilities: Dict[str, float]
        - emergency_info: Optional[EmergencyInfo]
    """
    pass
```

**POST /api/match**
```python
@app.post("/api/match")
async def match_doctors(request: MatchRequest) -> MatchResponse:
    """
    Performs doctor matching and scoring.
    
    Request:
        - case_id: str
        - triage_level: str
        - top_k: int (default 5)
    
    Response:
        - recommendations: List[DoctorRecommendation]
        - total_candidates_evaluated: int
        - triage_level: str
    """
    pass
```

**POST /api/explain**
```python
@app.post("/api/explain")
async def generate_explanations(request: ExplainRequest) -> ExplainResponse:
    """
    Generates "Why this doctor?" explanations.
    
    Request:
        - case_id: str
        - doctor_ids: List[str]
        - language: str
    
    Response:
        - explanations: List[DoctorExplanation]
    """
    pass
```

**POST /api/feedback**
```python
@app.post("/api/feedback")
async def submit_feedback(request: FeedbackRequest) -> FeedbackResponse:
    """
    Collects user feedback on recommendations.
    
    Request:
        - case_id: str
        - doctor_id: str
        - helpfulness_rating: int (1-5)
        - was_relevant: bool
        - comments: Optional[str]
    
    Response:
        - success: bool
        - message: str
    """
    pass
```


### 2.3 Gemini 1.5 Flash Integration

**Purpose:** Patient-facing conversational AI for symptom intake and explanation generation

**Configuration:**
```python
import google.generativeai as genai

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config={
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 40,
        "max_output_tokens": 1024,
    }
)
```

**System Prompts:**

1. **Intake Mode Prompt** (See requirements.md Section 7.2)
2. **Translation Prompt** (See requirements.md Section 7.4)
3. **Explanation Mode Prompt** (See requirements.md Section 12.2)

**Implementation:**
```python
class GeminiService:
    def __init__(self):
        self.model = genai.GenerativeModel("gemini-1.5-flash")
    
    async def intake_conversation(
        self, 
        message: str, 
        language: str, 
        conversation_history: List[Dict]
    ) -> Dict:
        """Conducts intake conversation in patient's language."""
        system_prompt = self._get_intake_prompt(language)
        chat = self.model.start_chat(history=conversation_history)
        response = await chat.send_message_async(message)
        return self._parse_response(response.text)
    
    async def translate_to_english(self, text: str, source_lang: str) -> str:
        """Translates clinical summary to English."""
        prompt = self._get_translation_prompt(text, source_lang)
        response = await self.model.generate_content_async(prompt)
        return response.text
    
    async def generate_explanation(
        self, 
        case_card: Dict, 
        doctor: Dict, 
        language: str
    ) -> str:
        """Generates 'Why this doctor?' explanation."""
        prompt = self._get_explanation_prompt(case_card, doctor, language)
        response = await self.model.generate_content_async(prompt)
        return response.text
```

### 2.4 MedGemma Integration

**Purpose:** Server-side clinical NLP for medical entity extraction and condition identification

**Hosting:** HuggingFace Inference Endpoints with NVIDIA T4 GPU

**Configuration:**
```python
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="google/medgemma-4b",
    token=os.getenv("HF_API_TOKEN")
)
```

**System Prompt:** (See requirements.md Section 8.3)

**Implementation:**
```python
class MedGemmaService:
    def __init__(self):
        self.client = InferenceClient(model="google/medgemma-4b")
    
    async def analyze_symptoms(self, clinical_summary: str) -> Dict:
        """
        Performs clinical NLP analysis.
        
        Returns:
            - normalized_symptoms: List[NormalizedSymptom]
            - suspected_conditions: List[Condition]
            - recommended_specialties: List[Specialty]
            - red_flags: List[str]
            - red_flag_score: float
            - recommended_urgency: str
        """
        system_prompt = self._get_clinical_analysis_prompt()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": clinical_summary}
        ]
        
        response = await self.client.chat_completion_async(
            messages=messages,
            max_tokens=2048,
            temperature=0.3
        )
        
        return json.loads(response.choices[0].message.content)
```

### 2.5 CaseCard Data Structure

**Purpose:** Canonical merged record combining Gemini and MedGemma outputs

```python
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class PatientInfo(BaseModel):
    age: Optional[int]
    gender: Optional[str]
    city: Optional[str]
    state: Optional[str]
    language: str
    mode_pref: str  # teleconsult/in_person/either
    fee_range_min: Optional[int]
    fee_range_max: Optional[int]

class GeminiOutput(BaseModel):
    raw_text_original: str
    raw_text_english: str
    symptoms_described: List[str]
    duration: str
    severity: str
    current_medications: List[str]
    known_conditions: List[str]
    urgent_flag: bool
    confidence: str

class NormalizedSymptom(BaseModel):
    lay_term: str
    clinical_term: str
    snomed_code: str
    body_system: str

class Condition(BaseModel):
    condition: str
    icd10: str
    probability: float
    reasoning: str

class Specialty(BaseModel):
    specialty: str
    confidence: float
    reasoning: str

class MedGemmaOutput(BaseModel):
    normalized_symptoms: List[NormalizedSymptom]
    suspected_conditions: List[Condition]
    recommended_specialties: List[Specialty]
    red_flags: List[str]
    red_flag_score: float
    recommended_urgency: str
    additional_notes: Optional[str]

class CaseCard(BaseModel):
    case_id: str
    timestamp: datetime
    patient: PatientInfo
    gemini_output: GeminiOutput
    medgemma_output: MedGemmaOutput
    case_summary_english: str
```

### 2.6 Safety Triage System

**Layer 1: Hard Rule Emergency Detection**

```python
class EmergencyRules:
    RULES = [
        {
            "name": "Suspected MI",
            "keywords": ["chest_pain", "diaphoresis", "arm_radiation", "jaw_pain"],
            "logic": "chest_pain AND (diaphoresis OR arm_radiation OR jaw_pain)",
            "action": "EMERGENCY"
        },
        {
            "name": "Suspected Stroke",
            "keywords": ["sudden_unilateral_weakness", "speech_slur", "facial_droop"],
            "logic": "sudden_unilateral_weakness AND (speech_slur OR facial_droop)",
            "action": "EMERGENCY"
        },
        # ... 8 more rules
    ]
    
    @staticmethod
    def check_emergency(case_card: CaseCard) -> Optional[str]:
        """
        Checks if any hard rule fires.
        Returns emergency rule name if triggered, None otherwise.
        """
        symptoms = set(case_card.medgemma_output.normalized_symptoms)
        red_flags = set(case_card.medgemma_output.red_flags)
        
        for rule in EmergencyRules.RULES:
            if EmergencyRules._evaluate_rule(rule, symptoms, red_flags):
                return rule["name"]
        
        return None
```

**Layer 2: ML Classifier**

```python
import xgboost as xgb
from sklearn.decomposition import PCA

class TriageClassifier:
    def __init__(self):
        self.model = xgb.XGBClassifier()
        self.pca = PCA(n_components=128)
        self.load_model()
    
    def extract_features(self, case_card: CaseCard) -> np.ndarray:
        """
        Extracts feature vector for classification.
        
        Features:
            - case_embedding_pca: 128-dim (PCA-reduced from 3072)
            - symptom_count: int
            - red_flag_count: int
            - red_flag_score: float
            - duration_hours: float
            - age_risk_factor: float
            - has_comorbidity: int
            - max_condition_probability: float
            - num_body_systems_involved: int
            - severity_self_reported: int
        """
        features = []
        
        # PCA-reduced embedding
        embedding_pca = self.pca.transform([case_card.embedding])
        features.extend(embedding_pca[0])
        
        # Scalar features
        features.append(len(case_card.gemini_output.symptoms_described))
        features.append(len(case_card.medgemma_output.red_flags))
        features.append(case_card.medgemma_output.red_flag_score)
        features.append(self._duration_to_hours(case_card.gemini_output.duration))
        features.append(case_card.patient.age / 100 if case_card.patient.age else 0.5)
        features.append(1 if case_card.gemini_output.known_conditions else 0)
        features.append(max([c.probability for c in case_card.medgemma_output.suspected_conditions]))
        features.append(len(set([s.body_system for s in case_card.medgemma_output.normalized_symptoms])))
        features.append(self._severity_to_int(case_card.gemini_output.severity))
        
        return np.array(features)
    
    def classify(self, case_card: CaseCard) -> Dict[str, float]:
        """
        Returns probability distribution over triage levels.
        
        Returns:
            {
                "EMERGENCY": float,
                "URGENT": float,
                "ROUTINE": float
            }
        """
        features = self.extract_features(case_card)
        probabilities = self.model.predict_proba([features])[0]
        
        return {
            "EMERGENCY": probabilities[0],
            "URGENT": probabilities[1],
            "ROUTINE": probabilities[2]
        }
```


### 2.7 Vector Embedding and Search

**OpenAI Embeddings:**

```python
import openai

class EmbeddingService:
    def __init__(self):
        openai.api_key = os.getenv("OPENAI_API_KEY")
    
    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generates 3072-dimensional embedding using text-embedding-3-large.
        """
        response = await openai.embeddings.create(
            model="text-embedding-3-large",
            input=text
        )
        return response.data[0].embedding
    
    def generate_case_summary(self, case_card: CaseCard) -> str:
        """
        Builds clinical summary text optimized for semantic matching.
        """
        specialties = [s.specialty for s in case_card.medgemma_output.recommended_specialties]
        conditions = [c.condition for c in case_card.medgemma_output.suspected_conditions]
        symptoms = [s.clinical_term for s in case_card.medgemma_output.normalized_symptoms]
        comorbidities = case_card.gemini_output.known_conditions
        
        summary = f"""
        Patient needs {specialties[0]} consultation for suspected
        {conditions[0]}. Symptoms include {', '.join(symptoms)}.
        Duration: {case_card.gemini_output.duration}.
        Severity: {case_card.gemini_output.severity}.
        Comorbidities: {', '.join(comorbidities)}.
        """
        
        return summary.strip()
```

**Pinecone Vector Search:**

```python
import pinecone

class VectorSearchService:
    def __init__(self):
        pinecone.init(
            api_key=os.getenv("PINECONE_API_KEY"),
            environment=os.getenv("PINECONE_ENV")
        )
        self.index = pinecone.Index("docmatch-doctors")
    
    async def search_doctors(
        self, 
        case_vector: List[float], 
        case_card: CaseCard,
        top_k: int = 100
    ) -> List[Dict]:
        """
        Queries Pinecone with case vector and metadata filters.
        
        Returns list of doctor IDs with similarity scores.
        """
        # Build metadata filters
        filters = self._build_filters(case_card)
        
        # Query Pinecone
        results = self.index.query(
            vector=case_vector,
            top_k=top_k,
            filter=filters,
            include_metadata=True
        )
        
        return [
            {
                "doctor_id": match.id,
                "similarity_score": match.score,
                "metadata": match.metadata
            }
            for match in results.matches
        ]
    
    def _build_filters(self, case_card: CaseCard) -> Dict:
        """Builds Pinecone metadata filters based on case requirements."""
        filters = {}
        
        # Specialty filter
        specialties = [s.specialty for s in case_card.medgemma_output.recommended_specialties]
        filters["primary_specialty"] = {"$in": specialties}
        
        # Location filter (if in-person preferred)
        if case_card.patient.mode_pref == "in_person" and case_card.patient.state:
            filters["state"] = {"$eq": case_card.patient.state}
        
        # Teleconsult filter
        if case_card.patient.mode_pref == "teleconsult":
            filters["teleconsult"] = {"$eq": True}
        
        # Language filter (soft)
        if case_card.patient.language:
            filters["languages"] = {"$in": [case_card.patient.language]}
        
        return filters
```

### 2.8 Doctor Scoring Engine

**Master Scoring Function:**

```python
import math
from typing import Dict, List

class ScoringEngine:
    # Dimension weights
    W_CLINICAL = 0.40
    W_PASTWORK = 0.25
    W_LOGISTICS = 0.25
    W_TRUST = 0.10
    
    def calculate_score(
        self, 
        doctor: Dict, 
        case_card: CaseCard, 
        triage_level: str
    ) -> Dict:
        """
        Calculates final score and all sub-scores for a doctor.
        
        Returns:
            {
                "final_score": float,
                "D1_clinical": float,
                "D2_pastwork": float,
                "D3_logistics": float,
                "D4_trust": float,
                "sub_scores": {...}
            }
        """
        # Calculate dimension scores
        D1 = self._calculate_clinical_match(doctor, case_card)
        D2 = self._calculate_past_work_index(doctor, case_card)
        D3 = self._calculate_logistics(doctor, case_card, triage_level)
        D4 = self._calculate_trust(doctor)
        
        # Calculate final score
        final_score = (
            self.W_CLINICAL * D1 +
            self.W_PASTWORK * D2 +
            self.W_LOGISTICS * D3 +
            self.W_TRUST * D4
        )
        
        return {
            "final_score": round(final_score, 4),
            "D1_clinical": round(D1, 4),
            "D2_pastwork": round(D2, 4),
            "D3_logistics": round(D3, 4),
            "D4_trust": round(D4, 4),
            "sub_scores": self._get_all_subscores(doctor, case_card, triage_level)
        }
    
    def _calculate_clinical_match(self, doctor: Dict, case_card: CaseCard) -> float:
        """
        D1 = 0.55 * cosine_sim + 0.20 * specialty_bonus + 
             0.15 * subspecialty_bonus + 0.10 * keyword_overlap
        """
        cosine_sim = doctor["pinecone_score"]
        
        # Specialty bonus
        recommended_specialties = [s.specialty for s in case_card.medgemma_output.recommended_specialties]
        if doctor["primary_specialty"] == recommended_specialties[0]:
            specialty_bonus = 1.0
        elif doctor["primary_specialty"] in recommended_specialties:
            specialty_bonus = 0.5
        else:
            specialty_bonus = 0.0
        
        # Subspecialty bonus
        subspecialty_bonus = 0.0
        if doctor.get("subspecialties"):
            for sub in doctor["subspecialties"]:
                for condition in case_card.medgemma_output.suspected_conditions:
                    if sub.lower() in condition.condition.lower():
                        subspecialty_bonus = 1.0
                        break
        
        # Keyword overlap
        case_keywords = set(self._extract_condition_keywords(case_card))
        doc_topics = set(doctor.get("pub_topics", []))
        keyword_overlap = len(case_keywords & doc_topics) / max(len(case_keywords), 1) if case_keywords else 0.5
        
        D1 = 0.55 * cosine_sim + 0.20 * specialty_bonus + 0.15 * subspecialty_bonus + 0.10 * keyword_overlap
        return D1
    
    def _calculate_past_work_index(self, doctor: Dict, case_card: CaseCard) -> float:
        """
        D2 = 0.30 * pub_impact + 0.20 * topic_relevance + 
             0.15 * exp_score + 0.20 * platform_perf + 0.15 * external_rep
        """
        # Publication impact (logarithmic scale)
        num_pubs = doctor.get("num_publications", 0)
        pub_impact = min(math.log(1 + num_pubs) / math.log(51), 1.0)
        
        # Topic relevance
        case_topics = set(self._extract_condition_keywords(case_card))
        doc_topics = set(doctor.get("pub_topics", []))
        topic_relevance = len(case_topics & doc_topics) / max(len(case_topics), 1) if case_topics else 0.5
        
        # Experience score
        years_exp = doctor.get("years_experience", 0)
        exp_score = min(years_exp / 30, 1.0)
        
        # Platform performance (default 0.5 for new doctors)
        platform_perf = doctor.get("platform_performance", 0.5)
        
        # External reputation
        ext_rating = doctor.get("external_rating", 4.0)
        external_rep = max(min((ext_rating - 3.0) / 2.0, 1.0), 0.0)
        
        D2 = 0.30 * pub_impact + 0.20 * topic_relevance + 0.15 * exp_score + 0.20 * platform_perf + 0.15 * external_rep
        return D2
    
    def _calculate_logistics(self, doctor: Dict, case_card: CaseCard, triage_level: str) -> float:
        """
        D3 = 0.30 * availability + 0.25 * language_match + 
             0.20 * proximity + 0.15 * fee_match + 0.10 * mode_match
        
        For URGENT: D3 = 0.50 * availability + 0.18 * language_match + 
                         0.14 * proximity + 0.11 * fee_match + 0.07 * mode_match
        """
        # Availability
        availability = doctor.get("availability_score", 0.5)
        
        # Language match
        patient_lang = case_card.patient.language
        doc_langs = doctor.get("languages", [])
        if patient_lang in doc_langs:
            language_match = 1.0
        elif "English" in doc_langs:
            language_match = 0.5
        else:
            language_match = 0.0
        
        # Proximity
        if case_card.patient.mode_pref == "teleconsult":
            proximity = 1.0
        else:
            dist = self._haversine_distance(
                case_card.patient.get("lat"), case_card.patient.get("lng"),
                doctor.get("lat"), doctor.get("lng")
            )
            proximity = max(1.0 - dist / 100, 0.0) if dist else 0.5
        
        # Fee match
        patient_fee_max = case_card.patient.fee_range_max or float('inf')
        doc_fee_min = doctor.get("fee_min", 0)
        if doc_fee_min <= patient_fee_max:
            fee_match = 1.0
        elif doc_fee_min <= patient_fee_max * 1.5:
            fee_match = 0.5
        else:
            fee_match = 0.0
        
        # Mode match
        mode_pref = case_card.patient.mode_pref
        if mode_pref == "either":
            mode_match = 1.0
        elif mode_pref == "teleconsult" and doctor.get("teleconsult"):
            mode_match = 1.0
        elif mode_pref == "in_person" and doctor.get("in_person"):
            mode_match = 1.0
        else:
            mode_match = 0.0
        
        # Apply weights based on triage level
        if triage_level == "URGENT":
            D3 = 0.50 * availability + 0.18 * language_match + 0.14 * proximity + 0.11 * fee_match + 0.07 * mode_match
        else:
            D3 = 0.30 * availability + 0.25 * language_match + 0.20 * proximity + 0.15 * fee_match + 0.10 * mode_match
        
        return D3
    
    def _calculate_trust(self, doctor: Dict) -> float:
        """
        D4 = 0.50 * verification + 0.25 * completeness + 0.25 * review_score
        """
        # Verification
        if doctor.get("nmc_verified"):
            verification = 1.0
        elif doctor.get("nmc_registration_number"):
            verification = 0.5
        else:
            verification = 0.0
        
        # Completeness
        completeness = doctor.get("profile_completeness", 0.5)
        
        # Review score (logarithmic)
        num_reviews = doctor.get("num_reviews", 0)
        review_score = min(math.log(1 + num_reviews) / math.log(501), 1.0) if num_reviews > 0 else 0.3
        
        D4 = 0.50 * verification + 0.25 * completeness + 0.25 * review_score
        return D4
    
    @staticmethod
    def _haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Calculates distance in km between two lat/lng points."""
        if not all([lat1, lon1, lat2, lon2]):
            return None
        
        R = 6371  # Earth radius in km
        
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))
        
        return R * c
```


---

## 3. DATABASE DESIGN

### 3.1 Supabase PostgreSQL Schema

**Doctors Table:**

```sql
CREATE TABLE doctors (
    doctor_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(255) NOT NULL,
    degrees TEXT[],
    primary_specialty VARCHAR(100) NOT NULL,
    subspecialties TEXT[],
    years_experience INTEGER,
    city VARCHAR(100),
    state VARCHAR(100),
    pincode VARCHAR(10),
    lat DECIMAL(10, 7),
    lng DECIMAL(10, 7),
    hospital_name VARCHAR(255),
    in_person BOOLEAN DEFAULT true,
    teleconsult BOOLEAN DEFAULT false,
    fee_min INTEGER,
    fee_max INTEGER,
    languages TEXT[],
    platform_rating DECIMAL(2, 1),
    num_reviews INTEGER DEFAULT 0,
    num_publications INTEGER DEFAULT 0,
    pub_topics TEXT[],
    latest_pub_year INTEGER,
    clinical_interests TEXT[],
    nmc_registration_number VARCHAR(50),
    nmc_verified BOOLEAN DEFAULT false,
    external_rating DECIMAL(2, 1),
    external_rating_source VARCHAR(50),
    expertise_summary TEXT,
    profile_completeness DECIMAL(3, 2),
    platform_performance DECIMAL(3, 2) DEFAULT 0.50,
    availability_score DECIMAL(3, 2) DEFAULT 0.50,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_doctors_specialty ON doctors(primary_specialty);
CREATE INDEX idx_doctors_state ON doctors(state);
CREATE INDEX idx_doctors_nmc ON doctors(nmc_registration_number);
```

**Cases Table:**

```sql
CREATE TABLE cases (
    case_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    patient_age INTEGER,
    patient_gender VARCHAR(20),
    patient_city VARCHAR(100),
    patient_state VARCHAR(100),
    patient_language VARCHAR(10),
    patient_mode_pref VARCHAR(20),
    patient_fee_min INTEGER,
    patient_fee_max INTEGER,
    raw_text_original TEXT,
    raw_text_english TEXT,
    gemini_output JSONB,
    medgemma_output JSONB,
    case_summary_english TEXT,
    triage_level VARCHAR(20),
    triage_confidence DECIMAL(3, 2),
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_cases_triage ON cases(triage_level);
CREATE INDEX idx_cases_created ON cases(created_at);
```

**Recommendations Table:**

```sql
CREATE TABLE recommendations (
    rec_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    case_id UUID REFERENCES cases(case_id),
    doctor_id UUID REFERENCES doctors(doctor_id),
    rank_position INTEGER,
    final_score DECIMAL(5, 4),
    d1_clinical DECIMAL(5, 4),
    d2_pastwork DECIMAL(5, 4),
    d3_logistics DECIMAL(5, 4),
    d4_trust DECIMAL(5, 4),
    sub_scores JSONB,
    explanation_text TEXT,
    explanation_language VARCHAR(10),
    match_tags TEXT[],
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_recommendations_case ON recommendations(case_id);
CREATE INDEX idx_recommendations_doctor ON recommendations(doctor_id);
```

**Feedback Table:**

```sql
CREATE TABLE feedback (
    feedback_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    case_id UUID REFERENCES cases(case_id),
    doctor_id UUID REFERENCES doctors(doctor_id),
    helpfulness_rating INTEGER CHECK (helpfulness_rating BETWEEN 1 AND 5),
    was_relevant BOOLEAN,
    comments TEXT,
    created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_feedback_case ON feedback(case_id);
CREATE INDEX idx_feedback_doctor ON feedback(doctor_id);
```

### 3.2 Pinecone Vector Index

**Index Configuration:**

```python
import pinecone

pinecone.init(
    api_key=os.getenv("PINECONE_API_KEY"),
    environment=os.getenv("PINECONE_ENV")
)

# Create index
pinecone.create_index(
    name="docmatch-doctors",
    dimension=3072,  # text-embedding-3-large dimension
    metric="cosine",
    pods=1,
    pod_type="p1.x1"
)
```

**Vector Metadata Schema:**

```python
{
    "id": "doc_001",
    "values": [0.123, -0.456, ...],  # 3072-dim vector
    "metadata": {
        "doctor_id": "doc_001",
        "name": "Dr. Rajesh Sharma",
        "primary_specialty": "Cardiology",
        "subspecialties": ["Interventional Cardiology"],
        "city": "Mumbai",
        "state": "Maharashtra",
        "lat": 19.076,
        "lng": 72.8777,
        "languages": ["Hindi", "English", "Marathi"],
        "teleconsult": True,
        "in_person": True,
        "fee_min": 800,
        "fee_max": 1200,
        "years_experience": 15,
        "num_publications": 7,
        "platform_rating": 4.6,
        "num_reviews": 156,
        "nmc_verified": True,
        "profile_completeness": 0.92
    }
}
```

---

## 4. DATA ACQUISITION PIPELINE

### 4.1 Web Scraping Architecture

**Scraper Components:**

```python
from bs4 import BeautifulSoup
from selenium import webdriver
import httpx

class DoctorDataScraper:
    def __init__(self):
        self.sources = [
            NMCScraper(),
            HospitalChainScraper(),
            MarketplaceScraper(),
            PubMedScraper(),
            OpenDataScraper()
        ]
    
    async def scrape_all_sources(self) -> List[Dict]:
        """Scrapes data from all sources and returns raw doctor records."""
        all_doctors = []
        
        for scraper in self.sources:
            try:
                doctors = await scraper.scrape()
                all_doctors.extend(doctors)
            except Exception as e:
                logger.error(f"Scraper {scraper.__class__.__name__} failed: {e}")
        
        return all_doctors
    
    def normalize_data(self, raw_doctors: List[Dict]) -> List[Dict]:
        """Normalizes and deduplicates doctor records."""
        normalizer = DataNormalizer()
        
        # Deduplicate by NMC registration number
        unique_doctors = normalizer.deduplicate(raw_doctors, key="nmc_registration_number")
        
        # Standardize fields
        for doctor in unique_doctors:
            doctor["primary_specialty"] = normalizer.standardize_specialty(doctor["specialty"])
            doctor["degrees"] = normalizer.standardize_degrees(doctor["degrees"])
            doctor["lat"], doctor["lng"] = normalizer.geocode_city(doctor["city"])
            doctor["profile_completeness"] = normalizer.calculate_completeness(doctor)
        
        return unique_doctors
    
    async def generate_expertise_summaries(self, doctors: List[Dict]) -> List[Dict]:
        """Generates natural language expertise summaries."""
        for doctor in doctors:
            doctor["expertise_summary"] = self._build_expertise_summary(doctor)
        
        return doctors
    
    async def generate_embeddings(self, doctors: List[Dict]) -> List[Dict]:
        """Generates vector embeddings for all doctors."""
        embedding_service = EmbeddingService()
        
        for doctor in doctors:
            doctor["embedding"] = await embedding_service.generate_embedding(
                doctor["expertise_summary"]
            )
        
        return doctors
    
    async def store_in_databases(self, doctors: List[Dict]):
        """Stores doctors in both Pinecone and Supabase."""
        # Store in Pinecone
        await self._store_in_pinecone(doctors)
        
        # Store in Supabase
        await self._store_in_supabase(doctors)
```

### 4.2 PubMed Integration

```python
from Bio import Entrez

class PubMedScraper:
    def __init__(self):
        Entrez.email = os.getenv("ENTREZ_EMAIL")
    
    async def fetch_publications(self, doctor_name: str, specialty: str) -> Dict:
        """
        Fetches publication data from PubMed for a doctor.
        
        Returns:
            {
                "num_publications": int,
                "pub_topics": List[str],
                "latest_pub_year": int
            }
        """
        # Build search query
        query = f'"{doctor_name}"[Author] AND "India"[Affiliation] AND "{specialty}"[MeSH]'
        
        # Search PubMed
        handle = Entrez.esearch(db="pubmed", term=query, retmax=100)
        record = Entrez.read(handle)
        handle.close()
        
        pub_ids = record["IdList"]
        
        if not pub_ids:
            return {"num_publications": 0, "pub_topics": [], "latest_pub_year": None}
        
        # Fetch publication details
        handle = Entrez.efetch(db="pubmed", id=pub_ids, rettype="medline", retmode="text")
        publications = Entrez.read(handle)
        handle.close()
        
        # Extract topics and years
        topics = set()
        years = []
        
        for pub in publications["PubmedArticle"]:
            # Extract MeSH terms
            mesh_terms = pub["MedlineCitation"]["MeshHeadingList"]
            topics.update([term["DescriptorName"] for term in mesh_terms])
            
            # Extract year
            year = pub["MedlineCitation"]["Article"]["Journal"]["JournalIssue"]["PubDate"]["Year"]
            years.append(int(year))
        
        return {
            "num_publications": len(pub_ids),
            "pub_topics": list(topics),
            "latest_pub_year": max(years) if years else None
        }
```

---

## 5. DEPLOYMENT ARCHITECTURE

### 5.1 Google Cloud Run Configuration

**Backend Deployment:**

```yaml
# cloud-run-config.yaml
apiVersion: serving.knative.dev/v1
kind: Service
metadata:
  name: docmatch-backend
spec:
  template:
    metadata:
      annotations:
        autoscaling.knative.dev/minScale: "0"
        autoscaling.knative.dev/maxScale: "10"
    spec:
      containers:
      - image: gcr.io/PROJECT_ID/docmatch-backend:latest
        ports:
        - containerPort: 8080
        env:
        - name: GEMINI_API_KEY
          valueFrom:
            secretKeyRef:
              name: gemini-api-key
              key: key
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: openai-api-key
              key: key
        - name: PINECONE_API_KEY
          valueFrom:
            secretKeyRef:
              name: pinecone-api-key
              key: key
        - name: SUPABASE_URL
          value: "https://PROJECT.supabase.co"
        - name: SUPABASE_KEY
          valueFrom:
            secretKeyRef:
              name: supabase-key
              key: key
        resources:
          limits:
            memory: "2Gi"
            cpu: "2"
```

**Dockerfile:**

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
```

### 5.2 Mobile App Deployment

**Expo Configuration:**

```json
{
  "expo": {
    "name": "DocMatch AI",
    "slug": "docmatch-ai",
    "version": "1.0.0",
    "orientation": "portrait",
    "icon": "./assets/icon.png",
    "splash": {
      "image": "./assets/splash.png",
      "resizeMode": "contain",
      "backgroundColor": "#ffffff"
    },
    "updates": {
      "fallbackToCacheTimeout": 0
    },
    "assetBundlePatterns": [
      "**/*"
    ],
    "ios": {
      "supportsTablet": true,
      "bundleIdentifier": "com.docmatch.ai"
    },
    "android": {
      "adaptiveIcon": {
        "foregroundImage": "./assets/adaptive-icon.png",
        "backgroundColor": "#FFFFFF"
      },
      "package": "com.docmatch.ai",
      "permissions": [
        "CAMERA",
        "RECORD_AUDIO",
        "READ_EXTERNAL_STORAGE"
      ]
    },
    "web": {
      "favicon": "./assets/favicon.png"
    }
  }
}
```

---

## 6. SECURITY DESIGN

### 6.1 Authentication Flow

```python
from supabase import create_client, Client

class AuthService:
    def __init__(self):
        self.supabase: Client = create_client(
            os.getenv("SUPABASE_URL"),
            os.getenv("SUPABASE_KEY")
        )
    
    async def send_otp(self, phone_number: str) -> Dict:
        """Sends OTP to phone number for authentication."""
        response = self.supabase.auth.sign_in_with_otp({
            "phone": phone_number
        })
        return {"success": True, "message": "OTP sent"}
    
    async def verify_otp(self, phone_number: str, otp: str) -> Dict:
        """Verifies OTP and returns session token."""
        response = self.supabase.auth.verify_otp({
            "phone": phone_number,
            "token": otp,
            "type": "sms"
        })
        return {
            "access_token": response.session.access_token,
            "refresh_token": response.session.refresh_token,
            "user_id": response.user.id
        }
```

### 6.2 Data Privacy

**PII Handling:**
- Never store patient names
- Use UUIDs for all identifiers
- Encrypt sensitive data at rest
- Use HTTPS for all communications
- Implement data retention policies

**Medical Compliance:**
- Clear disclaimers: "This is a recommendation tool, not medical advice"
- Never diagnose diseases
- Never prescribe medications
- Never provide treatment advice
- Log all interactions for audit trail

---

## 7. TESTING STRATEGY

### 7.1 Overview

DocMatch AI employs a dual testing approach combining unit tests for specific examples and edge cases with property-based tests for universal correctness guarantees. Both testing methodologies are complementary and necessary for comprehensive coverage.

**Testing Philosophy:**
- **Unit Tests**: Verify specific examples, edge cases, error conditions, and integration points
- **Property Tests**: Verify universal properties across all inputs through randomization
- **Balance**: Avoid writing too many unit tests; property-based tests handle comprehensive input coverage

### 7.2 Property-Based Testing

**Framework:** Hypothesis (Python)

**Configuration:**
- Minimum 100 iterations per property test (due to randomization)
- Each property test must reference its design document property
- Tag format: `# Feature: docmatch-ai, Property {number}: {property_text}`

**Example Property Test:**

```python
from hypothesis import given, strategies as st
import pytest

# Feature: docmatch-ai, Property 17: Score Bounds
@given(
    doctor=st.builds(generate_random_doctor),
    case_card=st.builds(generate_random_case_card),
    triage_level=st.sampled_from(["EMERGENCY", "URGENT", "ROUTINE"])
)
@pytest.mark.property_test
def test_all_scores_within_bounds(doctor, case_card, triage_level):
    """
    Property 17: For any doctor and case pair, all calculated scores 
    should be in the range [0.0, 1.0].
    """
    engine = ScoringEngine()
    result = engine.calculate_score(doctor, case_card, triage_level)
    
    # Check final score
    assert 0.0 <= result["final_score"] <= 1.0
    
    # Check dimension scores
    assert 0.0 <= result["D1_clinical"] <= 1.0
    assert 0.0 <= result["D2_pastwork"] <= 1.0
    assert 0.0 <= result["D3_logistics"] <= 1.0
    assert 0.0 <= result["D4_trust"] <= 1.0
    
    # Check all sub-scores
    for score_name, score_value in result["sub_scores"].items():
        assert 0.0 <= score_value <= 1.0, f"{score_name} out of bounds: {score_value}"

# Feature: docmatch-ai, Property 18: Ranking Consistency
@given(
    case_card=st.builds(generate_random_case_card),
    doctors=st.lists(st.builds(generate_random_doctor), min_size=5, max_size=100)
)
@pytest.mark.property_test
def test_recommendations_sorted_by_score(case_card, doctors):
    """
    Property 18: For any set of doctor recommendations, they should be 
    sorted in descending order by final score.
    """
    engine = ScoringEngine()
    
    # Calculate scores for all doctors
    scored_doctors = []
    for doctor in doctors:
        score_result = engine.calculate_score(doctor, case_card, "ROUTINE")
        scored_doctors.append({
            "doctor": doctor,
            "score": score_result["final_score"]
        })
    
    # Get top 5
    recommendations = sorted(scored_doctors, key=lambda x: x["score"], reverse=True)[:5]
    
    # Verify descending order
    for i in range(len(recommendations) - 1):
        assert recommendations[i]["score"] >= recommendations[i+1]["score"]

# Feature: docmatch-ai, Property 5: Language Consistency
@given(
    language=st.sampled_from(["en", "hi", "ta"]),
    message=st.text(min_size=10, max_size=200)
)
@pytest.mark.property_test
def test_language_consistency_across_system(language, message):
    """
    Property 5: For any patient interaction in a selected language, 
    all system responses should be in that same language.
    """
    # Test intake response
    intake_response = gemini_service.intake_conversation(message, language, [])
    assert detect_language(intake_response["response_text"]) == language
    
    # Test explanation generation (if case is complete)
    if intake_response["is_complete"]:
        case_card = intake_response["extracted_data"]
        doctor = generate_random_doctor()
        explanation = gemini_service.generate_explanation(case_card, doctor, language)
        assert detect_language(explanation) == language
```

**Data Generators:**

```python
from hypothesis import strategies as st

def generate_random_doctor():
    """Generates random but valid doctor profiles for property testing."""
    return {
        "doctor_id": st.uuids(),
        "name": st.text(min_size=5, max_size=50),
        "primary_specialty": st.sampled_from([
            "Cardiology", "Neurology", "Orthopedics", "Dermatology",
            "Gastroenterology", "Pediatrics", "Psychiatry"
        ]),
        "years_experience": st.integers(min_value=0, max_value=40),
        "pinecone_score": st.floats(min_value=0.0, max_value=1.0),
        "num_publications": st.integers(min_value=0, max_value=100),
        "platform_rating": st.floats(min_value=1.0, max_value=5.0),
        "nmc_verified": st.booleans(),
        "languages": st.lists(st.sampled_from(["English", "Hindi", "Tamil"]), min_size=1),
        "teleconsult": st.booleans(),
        "fee_min": st.integers(min_value=200, max_value=2000)
    }

def generate_random_case_card():
    """Generates random but valid case cards for property testing."""
    return CaseCard(
        case_id=str(uuid.uuid4()),
        timestamp=datetime.now(),
        patient=PatientInfo(
            age=st.integers(min_value=1, max_value=100).example(),
            gender=st.sampled_from(["Male", "Female", "Other"]).example(),
            language=st.sampled_from(["en", "hi", "ta"]).example(),
            mode_pref=st.sampled_from(["teleconsult", "in_person", "either"]).example()
        ),
        gemini_output=GeminiOutput(...),
        medgemma_output=MedGemmaOutput(...)
    )
```

### 7.3 Unit Tests

Unit tests focus on specific examples, edge cases, and integration points that are not easily covered by property tests.

**Example Unit Tests:**

```python
import pytest
from scoring_engine import ScoringEngine
from triage import EmergencyRules

class TestEmergencyDetection:
    """Test specific emergency scenarios."""
    
    def test_suspected_mi_detection(self):
        """AC 4.5.1: Test hard rule for suspected MI."""
        case_card = self._create_mi_case()
        rule_triggered = EmergencyRules.check_emergency(case_card)
        assert rule_triggered == "Suspected MI"
    
    def test_suspected_stroke_detection(self):
        """AC 4.5.1: Test hard rule for suspected stroke."""
        case_card = self._create_stroke_case()
        rule_triggered = EmergencyRules.check_emergency(case_card)
        assert rule_triggered == "Suspected Stroke"
    
    def test_emergency_screen_content(self):
        """AC 4.5.2: Emergency screen displays required information."""
        case_card = self._create_emergency_case()
        emergency_info = generate_emergency_screen(case_card)
        
        assert "112" in emergency_info["emergency_numbers"]
        assert "108" in emergency_info["emergency_numbers"]
        assert emergency_info["nearest_hospital"] is not None
        assert emergency_info["first_aid_instructions"] is not None

class TestScoringEngine:
    """Test specific scoring scenarios."""
    
    def test_urgent_case_availability_weight(self):
        """AC 4.5.4: URGENT cases adjust availability weight."""
        engine = ScoringEngine()
        doctor = self._create_sample_doctor()
        case_card = self._create_sample_case()
        
        # Test URGENT case
        result_urgent = engine.calculate_score(doctor, case_card, "URGENT")
        # Verify availability weight is 0.50 in D3 calculation
        
        # Test ROUTINE case
        result_routine = engine.calculate_score(doctor, case_card, "ROUTINE")
        # Verify availability weight is 0.30 in D3 calculation
    
    def test_specialty_match_bonus(self):
        """Test specialty bonus calculation in D1."""
        engine = ScoringEngine()
        
        # Exact specialty match
        doctor_exact = {"primary_specialty": "Cardiology", "pinecone_score": 0.8}
        case_card = self._create_cardiology_case()
        D1_exact = engine._calculate_clinical_match(doctor_exact, case_card)
        
        # Partial specialty match
        doctor_partial = {"primary_specialty": "Internal Medicine", "pinecone_score": 0.8}
        D1_partial = engine._calculate_clinical_match(doctor_partial, case_card)
        
        # Exact match should score higher
        assert D1_exact > D1_partial

class TestDataAcquisition:
    """Test data acquisition pipeline."""
    
    def test_scraper_returns_multiple_sources(self):
        """AC 4.1.1: Scraper returns data from at least 3 sources."""
        scraper = DoctorDataScraper()
        doctors = scraper.scrape_all_sources()
        
        sources = set(d["source"] for d in doctors)
        assert len(sources) >= 3
    
    def test_minimum_doctor_profiles(self):
        """AC 4.1.2: System stores at least 300 profiles with 80%+ completeness."""
        db = SupabaseClient()
        doctors = db.get_all_doctors()
        
        assert len(doctors) >= 300
        
        high_completeness = [d for d in doctors if d["profile_completeness"] >= 0.8]
        assert len(high_completeness) >= 300

class TestLanguageSupport:
    """Test multilingual functionality."""
    
    def test_language_selection_options(self):
        """AC 4.2.1: User can select from 3 languages."""
        app = create_test_app()
        response = app.get("/")
        
        assert "English" in response.text
        assert "हिन्दी" in response.text
        assert "தமிழ்" in response.text
    
    def test_input_modalities_available(self):
        """AC 4.2.2: User can input via text, voice, or photo."""
        app = create_test_app()
        response = app.get("/symptom-input")
        
        assert "text-input" in response.html
        assert "voice-button" in response.html
        assert "photo-upload" in response.html

### 7.4 Integration Tests

```python
class TestEndToEndFlow:
    """Test complete patient journeys."""
    
    @pytest.mark.asyncio
    async def test_complete_journey_english(self):
        """AC 4.9.1: Complete patient journey works in English."""
        # 1. Intake
        intake_response = await client.post("/api/intake", json={
            "message": "I have chest pain and shortness of breath",
            "language": "en"
        })
        assert intake_response.status_code == 200
        
        # 2. Triage
        case_id = intake_response.json()["case_id"]
        triage_response = await client.post("/api/triage", json={
            "case_id": case_id
        })
        assert triage_response.json()["triage_level"] in ["EMERGENCY", "URGENT", "ROUTINE"]
        
        # 3. Match
        match_response = await client.post("/api/match", json={
            "case_id": case_id,
            "triage_level": triage_response.json()["triage_level"]
        })
        assert len(match_response.json()["recommendations"]) == 5
        
        # 4. Explain
        explain_response = await client.post("/api/explain", json={
            "case_id": case_id,
            "doctor_ids": [r["doctor_id"] for r in match_response.json()["recommendations"]],
            "language": "en"
        })
        assert len(explain_response.json()["explanations"]) == 5
    
    @pytest.mark.asyncio
    async def test_complete_journey_hindi(self):
        """AC 4.9.2: Complete patient journey works in Hindi."""
        # Similar to English test but with Hindi input
        pass
    
    @pytest.mark.asyncio
    async def test_emergency_case_handling(self):
        """AC 4.9.4: Emergency cases are handled correctly."""
        intake_response = await client.post("/api/intake", json={
            "message": "Severe chest pain radiating to left arm, sweating profusely",
            "language": "en"
        })
        
        case_id = intake_response.json()["case_id"]
        triage_response = await client.post("/api/triage", json={
            "case_id": case_id
        })
        
        assert triage_response.json()["triage_level"] == "EMERGENCY"
        assert triage_response.json()["emergency_info"] is not None

### 7.5 Performance Tests

```python
import locust

class DocMatchUser(locust.HttpUser):
    wait_time = locust.between(1, 3)
    
    @locust.task
    def complete_journey(self):
        """Simulate complete patient journey for load testing."""
        response = self.client.post("/api/intake", json={
            "message": "I have chest pain",
            "language": "en"
        })
        
        case_id = response.json()["case_id"]
        
        self.client.post("/api/triage", json={"case_id": case_id})
        self.client.post("/api/match", json={"case_id": case_id})
```

### 7.6 Test Coverage Requirements

- **Unit Test Coverage**: Minimum 80% code coverage for core business logic
- **Property Test Coverage**: All 23 correctness properties must have corresponding property tests
- **Integration Test Coverage**: All 7 end-to-end scenarios (AC 4.9.1-4.9.7) must pass
- **Performance Test**: System must handle 100 concurrent users with <10s response time

---

## 8. MONITORING AND OBSERVABILITY

### 8.1 Logging Strategy

```python
import logging
from pythonjsonlogger import jsonlogger

# Configure structured logging
logger = logging.getLogger()
logHandler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
logHandler.setFormatter(formatter)
logger.addHandler(logHandler)
logger.setLevel(logging.INFO)

# Log all API requests
@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info("api_request", extra={
        "method": request.method,
        "path": request.url.path,
        "client_ip": request.client.host
    })
    
    response = await call_next(request)
    
    logger.info("api_response", extra={
        "status_code": response.status_code,
        "path": request.url.path
    })
    
    return response
```

### 8.2 Metrics Collection

```python
from prometheus_client import Counter, Histogram

# Define metrics
api_requests_total = Counter('api_requests_total', 'Total API requests', ['method', 'endpoint'])
api_request_duration = Histogram('api_request_duration_seconds', 'API request duration')
triage_level_counter = Counter('triage_level_total', 'Triage level distribution', ['level'])
recommendation_score_histogram = Histogram('recommendation_score', 'Distribution of recommendation scores')

# Instrument code
@api_request_duration.time()
async def match_doctors(request: MatchRequest):
    api_requests_total.labels(method='POST', endpoint='/match').inc()
    # ... matching logic
    triage_level_counter.labels(level=triage_level).inc()
```

---

## 9. CORRECTNESS PROPERTIES

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### 9.1 Data Acquisition and Storage Properties

**Property 1: Expertise Summary Generation**
*For any* doctor profile with required fields (name, specialty, experience), the system should successfully generate a natural language expertise summary.
**Validates: Requirements 4.1.3**

**Property 2: Embedding Generation and Dimensionality**
*For any* expertise summary text, the system should generate a 3072-dimensional embedding vector.
**Validates: Requirements 4.1.4, 4.6.1**

**Property 3: Doctor Profile Round-Trip Persistence**
*For any* doctor profile, storing it in Supabase and then retrieving it by ID should return an equivalent profile with all fields preserved.
**Validates: Requirements 4.1.5, 4.6.3**

**Property 4: Pinecone Vector Storage and Retrieval**
*For any* doctor embedding stored in Pinecone, querying with that same vector should return that doctor in the results with high similarity score (>0.99).
**Validates: Requirements 4.1.4**

### 9.2 Multilingual Intake Properties

**Property 5: Language Consistency Across System**
*For any* patient interaction in a selected language (Hindi, Tamil, or English), all system responses (Gemini questions, explanations, UI text) should be in that same language.
**Validates: Requirements 4.2.4, 4.3.1, 4.8.1**

**Property 6: Conversation Question Limit**
*For any* symptom intake conversation, Gemini should ask at most 4 clarifying questions before completing the intake.
**Validates: Requirements 4.3.2**

**Property 7: Structured Data Extraction Completeness**
*For any* completed intake conversation, the system should extract a CaseCard with all required fields populated (patient info, symptoms, Gemini output, MedGemma output).
**Validates: Requirements 4.3.3, 4.4.5**

**Property 8: Non-English Translation**
*For any* clinical summary in Hindi or Tamil, the system should produce an English translation for processing.
**Validates: Requirements 4.3.4**

### 9.3 Clinical Analysis Properties

**Property 9: Symptom Normalization**
*For any* lay symptom description, MedGemma should produce at least one normalized symptom with clinical term, SNOMED code, and body system.
**Validates: Requirements 4.4.1**

**Property 10: Condition Identification**
*For any* valid symptom set, MedGemma should identify at least 2 suspected conditions, each with an ICD-10 code and probability score.
**Validates: Requirements 4.4.2**

**Property 11: Specialty Recommendation**
*For any* set of suspected conditions, MedGemma should recommend at least one medical specialty with a confidence score.
**Validates: Requirements 4.4.3**

**Property 12: Red Flag Score Bounds**
*For any* symptom analysis, MedGemma should calculate a red flag score in the range [0.0, 1.0].
**Validates: Requirements 4.4.4**

### 9.4 Safety Triage Properties

**Property 13: URGENT Case Weight Adjustment**
*For any* case classified as URGENT, the availability weight in the D3 logistics dimension should be 0.50 (compared to 0.30 for ROUTINE cases).
**Validates: Requirements 4.5.4**

### 9.5 Semantic Matching Properties

**Property 14: Vector Search Result Bounds**
*For any* case embedding query to Pinecone, the system should return between 0 and 100 candidate doctors, each with a similarity score in range [0.0, 1.0].
**Validates: Requirements 4.6.2**

**Property 15: Metadata Filter Correctness**
*For any* Pinecone query with specialty filter, all returned doctors should have a primary specialty matching one of the requested specialties.
**Validates: Requirements 4.6.4**

### 9.6 Scoring System Properties

**Property 16: Score Calculation Completeness**
*For any* doctor and case pair, the scoring engine should calculate all 4 dimension scores (D1, D2, D3, D4) and all 17 sub-factor scores according to the specification formula.
**Validates: Requirements 4.7.1, 4.7.2, 4.7.5**

**Property 17: Score Bounds**
*For any* doctor and case pair, all calculated scores (final score, dimension scores, and sub-scores) should be in the range [0.0, 1.0].
**Validates: Requirements 4.7.3**

**Property 18: Ranking Consistency**
*For any* set of doctor recommendations, they should be sorted in descending order by final score (recommendations[i].score >= recommendations[i+1].score for all i).
**Validates: Requirements 4.7.4**

**Property 19: Specialty Alignment in Top Results**
*For any* case with recommended specialties, at least one doctor in the top 5 recommendations should have a primary specialty matching the top recommended specialty.
**Validates: Requirements 4.7.4 (implicit requirement for relevance)**

### 9.7 Explanation Generation Properties

**Property 20: Explanation Format Compliance**
*For any* doctor recommendation, the generated explanation should be 2-3 sentences and contain at least one specific numeric value (years of experience, number of publications, or rating).
**Validates: Requirements 4.8.2, 4.8.3**

**Property 21: Match Tag Generation**
*For any* doctor recommendation, the system should generate at least one match tag (e.g., "Specialty Match", "Language Match", "Researcher").
**Validates: Requirements 4.8.4**

**Property 22: Audio Generation for All Languages**
*For any* explanation text in any supported language (English, Hindi, Tamil), the system should successfully generate audio output.
**Validates: Requirements 4.8.5**

### 9.8 Feedback and Persistence Properties

**Property 23: Feedback Round-Trip Persistence**
*For any* feedback submission (case_id, doctor_id, rating, relevance, comments), storing it in Supabase and then querying by case_id should return the same feedback data.
**Validates: Requirements 4.8.8**

---

## 10. FUTURE ENHANCEMENTS

### 10.1 ML Weight Optimization

```python
from sklearn.linear_model import LogisticRegression

class WeightOptimizer:
    def __init__(self):
        self.model = LogisticRegression()
    
    def optimize_weights(self, feedback_data: List[Dict]) -> Dict:
        """
        Learns optimal scoring weights from user feedback.
        
        Requires 500-1000 labeled cases.
        """
        # Extract features (17 sub-scores) and labels (helpful/not helpful)
        X = np.array([case["sub_scores"] for case in feedback_data])
        y = np.array([case["was_helpful"] for case in feedback_data])
        
        # Train model
        self.model.fit(X, y)
        
        # Extract optimized weights
        optimized_weights = self.model.coef_[0]
        
        return {
            "dimension_weights": self._aggregate_to_dimensions(optimized_weights),
            "sub_weights": optimized_weights.tolist()
        }
```

### 10.2 Medical Image Analysis

```python
class MedicalImageAnalyzer:
    def __init__(self):
        self.medgemma_vision = MedGemmaVisionModel()
    
    async def analyze_image(self, image_url: str, image_type: str) -> Dict:
        """
        Analyzes medical images (skin conditions, X-rays, lab reports).
        
        Returns:
            - findings: List[str]
            - confidence: float
            - recommended_specialties: List[str]
        """
        image = await self._download_image(image_url)
        analysis = await self.medgemma_vision.analyze(image, image_type)
        return analysis
```

---

## DOCUMENT APPROVAL

**Design Author:** Development Team  
**Technical Reviewers:** TBD  
**Status:** Draft for Implementation  
**Next Review Date:** TBD
