# DocMatch AI - Requirements Document

## Project Overview

**Project Name:** DocMatch AI  
**Version:** 1.0  
**Target:** AI for Bharat Hackathon  
**Last Updated:** February 8, 2026

## Executive Summary

DocMatch AI is an AI-powered multilingual mobile application that intelligently matches Indian patients to the most suitable verified doctors by analyzing symptoms through dual-AI clinical reasoning, performing safety triage, and scoring doctors across clinical expertise, published research, logistics, and trust — all explained in the patient's own language.

---

## 1. USER STORIES

### 1.1 Patient User Stories

**US-1.1: Language Selection**
- **As a** non-English speaking patient
- **I want to** select my preferred language (Hindi, Tamil, or English) when I open the app
- **So that** I can communicate my symptoms in my native language

**US-1.2: Symptom Description**
- **As a** patient with health concerns
- **I want to** describe my symptoms using text, voice, or photos
- **So that** the system can understand my medical condition without requiring medical terminology

**US-1.3: Conversational Clarification**
- **As a** patient describing symptoms
- **I want to** answer natural follow-up questions in my language
- **So that** the AI can gather complete information about my condition

**US-1.4: Emergency Detection**
- **As a** patient with potentially life-threatening symptoms
- **I want to** be immediately alerted if my condition requires emergency care
- **So that** I can seek urgent medical attention without delay

**US-1.5: Doctor Recommendations**
- **As a** patient seeking medical care
- **I want to** see a ranked list of the top 5 most suitable doctors for my condition
- **So that** I can choose the best specialist for my needs

**US-1.6: Recommendation Explanation**
- **As a** patient viewing doctor recommendations
- **I want to** understand why each doctor was recommended in my language
- **So that** I can make an informed decision about which doctor to consult

**US-1.7: Audio Explanation**
- **As a** patient with low literacy
- **I want to** hear the doctor recommendations read aloud in my language
- **So that** I can understand the recommendations without reading

**US-1.8: Appointment Booking**
- **As a** patient who has selected a doctor
- **I want to** request an appointment or start a teleconsultation
- **So that** I can receive medical care from my chosen doctor

**US-1.9: Feedback Submission**
- **As a** patient who has consulted a recommended doctor
- **I want to** provide feedback on the recommendation quality
- **So that** the system can improve future recommendations

### 1.2 Doctor User Stories

**US-2.1: Profile Discovery**
- **As a** doctor with specialized expertise
- **I want to** be discovered by patients based on my research publications and clinical expertise
- **So that** I can reach patients who specifically need my subspecialty skills

**US-2.2: Fair Ranking**
- **As a** doctor who doesn't invest heavily in advertising
- **I want to** be ranked based on my actual clinical expertise and research
- **So that** I can compete fairly with doctors who have larger marketing budgets

---

## 2. FUNCTIONAL REQUIREMENTS

### 2.1 Multilingual Intake System

**FR-2.1.1: Language Selection**
- The system SHALL support English, Hindi, and Tamil languages
- The system SHALL persist the selected language throughout the user session
- The system SHALL display all UI elements in the selected language

**FR-2.1.2: Multi-Modal Input**
- The system SHALL accept symptom descriptions via text input
- The system SHALL accept symptom descriptions via voice input
- The system SHALL accept medical images (photos, lab reports, X-rays)
- The system SHALL process voice input in Hindi, Tamil, and English

**FR-2.1.3: Conversational AI Interaction**
- The system SHALL use Gemini 1.5 Flash for patient-facing conversations
- The system SHALL ask a maximum of 3-4 clarifying questions
- The system SHALL ask one question at a time
- The system SHALL use empathetic, culturally appropriate language
- The system SHALL avoid medical jargon in patient communications

**FR-2.1.4: Data Extraction**
- The system SHALL extract structured clinical data from conversations
- The system SHALL identify primary symptoms, duration, severity, and pattern
- The system SHALL collect patient age, gender, location, and preferences
- The system SHALL translate non-English summaries to English for processing

### 2.2 Clinical Analysis System

**FR-2.2.1: Medical Entity Recognition**
- The system SHALL use MedGemma for clinical NLP processing
- The system SHALL normalize lay symptom terms to medical terminology
- The system SHALL map symptoms to SNOMED codes
- The system SHALL identify body systems involved

**FR-2.2.2: Condition Identification**
- The system SHALL identify suspected medical conditions
- The system SHALL assign ICD-10 codes to suspected conditions
- The system SHALL provide probability estimates for each condition
- The system SHALL generate clinical reasoning for each hypothesis

**FR-2.2.3: Specialty Recommendation**
- The system SHALL recommend appropriate medical specialties
- The system SHALL provide confidence scores for specialty recommendations
- The system SHALL support at least 20 major medical specialties

**FR-2.2.4: Red Flag Detection**
- The system SHALL detect dangerous symptom combinations
- The system SHALL calculate a red flag score (0-1)
- The system SHALL recommend urgency level (EMERGENCY/URGENT/ROUTINE)

### 2.3 Safety Triage System

**FR-2.3.1: Hard Rule Emergency Detection**
- The system SHALL implement 10+ hard-coded emergency rules
- The system SHALL check for suspected MI, stroke, severe bleeding, etc.
- The system SHALL bypass all matching if emergency rules fire
- The system SHALL display emergency contact numbers (112, 108)
- The system SHALL show nearest hospital location
- The system SHALL generate first aid instructions in patient's language

**FR-2.3.2: ML-Based Triage Classification**
- The system SHALL use XGBoost classifier for ambiguous cases
- The system SHALL classify cases as EMERGENCY, URGENT, or ROUTINE
- The system SHALL use 10+ features including red flag score, age, comorbidities
- The system SHALL apply decision thresholds (P_emergency > 0.80, P_urgent > 0.60)

**FR-2.3.3: Urgency-Based Behavior**
- The system SHALL adjust matching behavior based on triage level
- For URGENT cases, the system SHALL double availability weight in scoring
- For URGENT cases, the system SHALL filter only doctors available today
- For EMERGENCY cases, the system SHALL skip doctor matching entirely

### 2.4 Doctor Data Management

**FR-2.4.1: Data Acquisition**
- The system SHALL scrape data from NMC/State Medical Councils
- The system SHALL scrape data from major hospital chain websites
- The system SHALL scrape data from healthcare marketplace platforms
- The system SHALL query PubMed API for research publications
- The system SHALL access Open Government Data sources

**FR-2.4.2: Data Normalization**
- The system SHALL deduplicate doctors by NMC registration number
- The system SHALL standardize specialty taxonomy (50+ specialties)
- The system SHALL normalize degree qualifications
- The system SHALL geocode city names to lat/lng coordinates
- The system SHALL calculate profile completeness scores

**FR-2.4.3: Expertise Summary Generation**
- The system SHALL generate natural language expertise summaries
- The system SHALL include specialty, experience, publications, languages, fees
- The system SHALL embed summaries using OpenAI text-embedding-3-large
- The system SHALL generate 3072-dimensional vectors

**FR-2.4.4: Vector Storage**
- The system SHALL store doctor vectors in Pinecone
- The system SHALL include rich metadata for pre-filtering
- The system SHALL support at least 500-1000 doctor profiles for MVP

**FR-2.4.5: Profile Storage**
- The system SHALL store complete doctor profiles in Supabase PostgreSQL
- The system SHALL include 30+ fields per doctor profile
- The system SHALL track NMC verification status
- The system SHALL store publication topics and counts

### 2.5 Semantic Matching System

**FR-2.5.1: Case Embedding**
- The system SHALL generate case embeddings from clinical summaries
- The system SHALL use OpenAI text-embedding-3-large model
- The system SHALL produce 3072-dimensional case vectors

**FR-2.5.2: Vector Search**
- The system SHALL query Pinecone with case vectors
- The system SHALL apply metadata filters (specialty, location, language)
- The system SHALL retrieve top 100 candidate doctors
- The system SHALL return cosine similarity scores

**FR-2.5.3: Profile Retrieval**
- The system SHALL fetch complete profiles from Supabase
- The system SHALL retrieve all 100 candidate profiles in one query

### 2.6 Doctor Scoring System

**FR-2.6.1: Multi-Dimensional Scoring**
- The system SHALL score doctors using 4 dimensions with 17 sub-factors
- The system SHALL apply weights: 40% Clinical, 25% Past Work, 25% Logistics, 10% Trust
- The system SHALL calculate scores in range 0.0 to 1.0

**FR-2.6.2: Clinical Match Dimension (D1)**
- The system SHALL calculate cosine similarity (55% weight)
- The system SHALL calculate specialty bonus (20% weight)
- The system SHALL calculate subspecialty bonus (15% weight)
- The system SHALL calculate keyword overlap (10% weight)

**FR-2.6.3: Past Work Index Dimension (D2)**
- The system SHALL calculate publication impact using logarithmic scale
- The system SHALL calculate topic relevance to patient condition
- The system SHALL calculate experience score (0-30 years normalized)
- The system SHALL calculate platform performance (default 0.5 for new doctors)
- The system SHALL calculate external reputation from ratings

**FR-2.6.4: Logistics Dimension (D3)**
- The system SHALL calculate availability score
- The system SHALL calculate language match score
- The system SHALL calculate proximity using haversine distance
- The system SHALL calculate fee match against patient budget
- The system SHALL calculate consultation mode match
- For URGENT cases, the system SHALL adjust weights (50% availability)

**FR-2.6.5: Trust Dimension (D4)**
- The system SHALL calculate NMC verification score
- The system SHALL calculate profile completeness score
- The system SHALL calculate review score using logarithmic scale

**FR-2.6.6: Ranking**
- The system SHALL sort all candidates by final score descending
- The system SHALL select top 5 doctors for display
- The system SHALL store all sub-scores for transparency

### 2.7 Explanation Generation System

**FR-2.7.1: Personalized Explanations**
- The system SHALL generate explanations using Gemini 1.5 Flash
- The system SHALL generate explanations in patient's selected language
- The system SHALL create 2-3 sentence warm, reassuring explanations
- The system SHALL mention specific numbers (years, papers, ratings)
- The system SHALL highlight research publications when relevant

**FR-2.7.2: Match Tags**
- The system SHALL generate match tags for each doctor
- Tags SHALL include: Specialty Match, Language Match, Researcher, Within Budget, etc.
- Tags SHALL be displayed in patient's language

**FR-2.7.3: Text-to-Speech**
- The system SHALL support audio playback of explanations
- The system SHALL use Gemini TTS in patient's language
- The system SHALL provide speaker icon for audio activation

### 2.8 User Interface Requirements

**FR-2.8.1: Welcome Screen**
- The system SHALL display language selection buttons
- The system SHALL show English, Hindi (हिन्दी), Tamil (தமிழ்) options

**FR-2.8.2: Symptom Input Screen**
- The system SHALL provide text input field
- The system SHALL provide voice input button
- The system SHALL provide photo upload button
- The system SHALL provide optional context questions (age, gender, city, etc.)

**FR-2.8.3: Results Screen**
- The system SHALL display triage urgency banner if applicable
- The system SHALL show top 5 doctors in ranked order
- The system SHALL display doctor cards with name, specialty, city, rating, tags
- The system SHALL provide "Book" and "Why?" buttons per doctor

**FR-2.8.4: Detail View**
- The system SHALL expand to show full explanation
- The system SHALL display score breakdown visualization
- The system SHALL show publication highlights
- The system SHALL display languages, availability, fee information

**FR-2.8.5: Booking Actions**
- The system SHALL provide "Request Appointment" button
- The system SHALL provide "Visit Hospital Website" link
- The system SHALL provide "Save to Favorites" option
- The system SHALL provide "Share via WhatsApp" option

**FR-2.8.6: Feedback Screen**
- The system SHALL request 1-5 star helpfulness rating
- The system SHALL ask "Was the recommendation relevant?" (Yes/No)
- The system SHALL provide optional comments field

### 2.9 Data Logging and Analytics

**FR-2.9.1: Interaction Logging**
- The system SHALL log every case to Supabase
- The system SHALL log all recommendations with scores
- The system SHALL log user feedback
- The system SHALL timestamp all interactions

**FR-2.9.2: Feedback Collection**
- The system SHALL collect post-consultation feedback
- The system SHALL store feedback linked to case and doctor IDs
- The system SHALL enable future weight optimization

---

## 3. NON-FUNCTIONAL REQUIREMENTS

### 3.1 Performance Requirements

**NFR-3.1.1: Response Time**
- The system SHALL return doctor recommendations within 10 seconds
- The system SHALL respond to chat messages within 2 seconds
- The system SHALL perform vector search within 1 second

**NFR-3.1.2: Scalability**
- The system SHALL support 100+ concurrent users for MVP
- The system SHALL scale to 10,000+ users/month in production
- The system SHALL handle 500-1000 doctor profiles for MVP

**NFR-3.1.3: Availability**
- The system SHALL maintain 99% uptime during hackathon demo
- The system SHALL target 99.9% uptime for production

### 3.2 Security Requirements

**NFR-3.2.1: Data Privacy**
- The system SHALL comply with Indian data protection regulations
- The system SHALL not store patient names or identifiable information
- The system SHALL encrypt all data in transit (HTTPS)
- The system SHALL encrypt sensitive data at rest

**NFR-3.2.2: Authentication**
- The system SHALL use Supabase Auth for user authentication
- The system SHALL support phone OTP login (India-first)
- The system SHALL maintain secure session management

**NFR-3.2.3: Medical Compliance**
- The system SHALL never diagnose diseases
- The system SHALL never prescribe medications
- The system SHALL never provide treatment advice
- The system SHALL clearly state it is a recommendation tool, not medical advice

### 3.3 Usability Requirements

**NFR-3.3.1: Accessibility**
- The system SHALL support low-literacy users with audio features
- The system SHALL use simple, everyday language
- The system SHALL avoid complex medical jargon
- The system SHALL provide clear visual hierarchy

**NFR-3.3.2: Cultural Appropriateness**
- The system SHALL use culturally respectful language
- The system SHALL support Indian naming conventions
- The system SHALL support Indian address formats
- The system SHALL use Indian currency (Rupees)

**NFR-3.3.3: Mobile Optimization**
- The system SHALL work on iOS and Android devices
- The system SHALL support screen sizes from 4" to 7"
- The system SHALL work on 3G/4G networks
- The system SHALL minimize data usage

### 3.4 Reliability Requirements

**NFR-3.4.1: Error Handling**
- The system SHALL gracefully handle API failures
- The system SHALL provide fallback mechanisms for AI services
- The system SHALL log all errors for debugging
- The system SHALL display user-friendly error messages

**NFR-3.4.2: Data Integrity**
- The system SHALL validate all user inputs
- The system SHALL prevent duplicate doctor records
- The system SHALL maintain referential integrity in database

### 3.5 Maintainability Requirements

**NFR-3.5.1: Code Quality**
- The system SHALL use Python 3.11+ for backend
- The system SHALL use React Native (Expo) for mobile app
- The system SHALL follow PEP 8 style guidelines
- The system SHALL include inline documentation

**NFR-3.5.2: Monitoring**
- The system SHALL log all API requests
- The system SHALL track error rates
- The system SHALL monitor AI model performance
- The system SHALL track user engagement metrics

### 3.6 Cost Requirements

**NFR-3.6.1: Budget Constraints**
- The system SHALL operate under $25 for hackathon demo
- The system SHALL target $65-175/month for MVP
- The system SHALL use free tiers where available

---

## 4. ACCEPTANCE CRITERIA

### 4.1 Phase 0: Data Acquisition

**AC-4.1.1:** System successfully scrapes and normalizes data from at least 3 sources
**AC-4.1.2:** System stores at least 300 doctor profiles with 80%+ completeness
**AC-4.1.3:** System generates expertise summaries for all doctors
**AC-4.1.4:** System creates and stores embeddings in Pinecone
**AC-4.1.5:** System stores complete profiles in Supabase

### 4.2 Phase 1: Multilingual Intake

**AC-4.2.1:** User can select from 3 languages (English, Hindi, Tamil)
**AC-4.2.2:** User can input symptoms via text, voice, or photo
**AC-4.2.3:** System collects optional context (age, gender, location, preferences)
**AC-4.2.4:** UI displays correctly in all 3 languages

### 4.3 Phase 2: Conversational Layer

**AC-4.3.1:** Gemini asks relevant clarifying questions in patient's language
**AC-4.3.2:** Gemini asks maximum 3-4 questions
**AC-4.3.3:** Gemini extracts structured data from conversation
**AC-4.3.4:** System translates non-English input to English

### 4.4 Phase 3: Clinical Analysis

**AC-4.4.1:** MedGemma normalizes symptoms to medical terms
**AC-4.4.2:** MedGemma identifies at least 2-3 suspected conditions with ICD-10 codes
**AC-4.4.3:** MedGemma recommends appropriate specialties with confidence scores
**AC-4.4.4:** MedGemma detects red flags and calculates red flag score
**AC-4.4.5:** System constructs complete CaseCard with merged data

### 4.5 Phase 4: Safety Triage

**AC-4.5.1:** Hard rules correctly identify emergency symptoms (tested with 10+ scenarios)
**AC-4.5.2:** Emergency screen displays 112/108 numbers and nearest hospital
**AC-4.5.3:** ML classifier assigns correct triage level for ambiguous cases (80%+ accuracy)
**AC-4.5.4:** URGENT cases adjust scoring weights appropriately

### 4.6 Phase 5: Semantic Matching

**AC-4.6.1:** System generates case embeddings successfully
**AC-4.6.2:** Pinecone returns 100 candidates with similarity scores
**AC-4.6.3:** System fetches complete profiles from Supabase
**AC-4.6.4:** Metadata filters work correctly (specialty, location, language)

### 4.7 Phase 6: Scoring

**AC-4.7.1:** System calculates all 4 dimension scores (D1, D2, D3, D4)
**AC-4.7.2:** System calculates all 17 sub-factor scores
**AC-4.7.3:** Final scores are in range 0.0 to 1.0
**AC-4.7.4:** Top 5 doctors are correctly ranked by final score
**AC-4.7.5:** Scoring formula matches specification exactly

### 4.8 Phase 7: Explanation & Display

**AC-4.8.1:** Gemini generates explanations in patient's language
**AC-4.8.2:** Explanations are 2-3 sentences, warm and reassuring
**AC-4.8.3:** Explanations mention specific numbers (years, papers, ratings)
**AC-4.8.4:** Match tags are displayed correctly
**AC-4.8.5:** Audio playback works in all 3 languages
**AC-4.8.6:** Results screen displays all required information
**AC-4.8.7:** Booking actions are functional
**AC-4.8.8:** Feedback is collected and stored

### 4.9 End-to-End Testing

**AC-4.9.1:** Complete patient journey works in English (symptom → recommendation → booking)
**AC-4.9.2:** Complete patient journey works in Hindi
**AC-4.9.3:** Complete patient journey works in Tamil
**AC-4.9.4:** Emergency cases are handled correctly
**AC-4.9.5:** Urgent cases are handled correctly
**AC-4.9.6:** Routine cases are handled correctly
**AC-4.9.7:** System handles at least 5 different medical conditions correctly

---

## 5. CONSTRAINTS

### 5.1 Technical Constraints

- Must use Google Cloud Run for backend hosting
- Must use Gemini 1.5 Flash for conversational AI
- Must use MedGemma for clinical NLP
- Must use OpenAI embeddings for vector generation
- Must use Pinecone for vector database
- Must use Supabase for relational database
- Must use React Native (Expo) for mobile app

### 5.2 Time Constraints

- MVP must be completed for hackathon deadline
- Data acquisition must be completed first (Phase 0)
- All 7 phases must be implemented sequentially

### 5.3 Resource Constraints

- Budget limited to $25 for hackathon demo
- Team size and expertise limitations
- API rate limits on free tiers

### 5.4 Regulatory Constraints

- Must comply with Indian medical regulations
- Must not provide medical diagnosis or treatment
- Must include appropriate disclaimers
- Must respect data privacy laws

---

## 6. ASSUMPTIONS

1. PubMed API will remain freely accessible
2. NMC and hospital websites will allow scraping (respecting ToS)
3. Gemini 1.5 Flash free tier will be sufficient for demo
4. MedGemma 4B model will provide adequate clinical accuracy
5. 300-1000 doctor profiles will be sufficient for compelling demo
6. Users will have smartphones with internet connectivity
7. Users will grant necessary permissions (microphone, camera)
8. Feedback data will be collected for future optimization

---

## 7. DEPENDENCIES

### 7.1 External Services

- Google AI Studio (Gemini API)
- HuggingFace Inference Endpoints (MedGemma)
- OpenAI API (Embeddings)
- Pinecone (Vector Database)
- Supabase (PostgreSQL + Auth)
- Google Cloud Run (Hosting)
- PubMed NCBI E-utilities API

### 7.2 Data Sources

- National Medical Commission (NMC)
- State Medical Councils
- Hospital chain websites
- Healthcare marketplace platforms
- Open Government Data (data.gov.in)

### 7.3 Libraries and Frameworks

- FastAPI (Backend)
- React Native / Expo (Mobile)
- BeautifulSoup / Selenium (Scraping)
- XGBoost / Scikit-learn (ML)
- Python 3.11+

---

## 8. RISKS AND MITIGATIONS

### 8.1 Technical Risks

**Risk:** AI models may provide inaccurate clinical analysis
**Mitigation:** Implement hard-coded safety rules, extensive testing, clear disclaimers

**Risk:** API rate limits may be exceeded
**Mitigation:** Implement caching, use free tier wisely, have fallback mechanisms

**Risk:** Data scraping may be blocked or fail
**Mitigation:** Use multiple data sources, implement retry logic, respect ToS

### 8.2 User Experience Risks

**Risk:** Users may not trust AI recommendations
**Mitigation:** Provide transparent explanations, show doctor credentials, include human oversight

**Risk:** Language translations may be inaccurate
**Mitigation:** Use native multilingual models (Gemini), test with native speakers

### 8.3 Regulatory Risks

**Risk:** System may be perceived as providing medical advice
**Mitigation:** Clear disclaimers, never diagnose/prescribe, position as recommendation tool

---

## 9. SUCCESS METRICS

### 9.1 Hackathon Demo Metrics

- Successfully demonstrate complete patient journey in all 3 languages
- Show at least 5 different medical condition scenarios
- Demonstrate emergency detection and handling
- Show transparent scoring and explanations
- Receive positive feedback from judges

### 9.2 MVP Metrics (Post-Hackathon)

- 100+ active users in first month
- 80%+ user satisfaction rating
- 70%+ recommendation relevance (user feedback)
- <10 second average response time
- 99%+ uptime

### 9.3 Long-Term Metrics

- 10,000+ monthly active users
- 75%+ recommendation acceptance rate
- 500+ doctors onboarded
- Positive patient outcomes (tracked via feedback)

---

## DOCUMENT APPROVAL

**Requirements Author:** Development Team  
**Stakeholders:** Hackathon Judges, End Users (Patients & Doctors)  
**Status:** Draft for Review  
**Next Review Date:** TBD
