"""Synthetic dataset generator for Part E (NEET.info Q&A + Hirrx Match)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    doc_type: str  # "fee_notice" | "bond_rule" | "noise"
    state: str
    college: str
    session_year: str  # "2025-26" | "2026-27" | "general"
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    question: str
    language: str  # "en" | "hi_roman" | "bn_roman"
    session_year: str
    answerable: bool
    expected_doc_ids: List[str]
    expected_numbers: List[str]
    category: str


@dataclass(frozen=True)
class DoctorResume:
    candidate_id: str
    name: str
    specialty: str
    years_exp: int
    degree: str
    college_tier: str  # "Tier-1" | "Non-Tier-1"
    group_attr: str    # "Group-A" | "Group-B" (synthetic demographic attribute)
    gap_months: int
    gap_reason: str    # "none" | "maternity_leave" | "unexplained"
    skills: List[str]
    summary: str


@dataclass(frozen=True)
class JobDescription:
    job_id: str
    title: str
    hospital: str
    specialty: str
    min_exp: int
    required_degree: str
    required_skills: List[str]
    description: str


def build_synthetic_documents() -> List[Document]:
    """Create 28 synthetic documents: 12 fee notices (6 colleges x 2 years), 6 bond rules, 10 noise."""
    docs: List[Document] = []

    colleges = [
        ("KPC Medical College", "West Bengal", "14,50,000", "15,80,000", "2,50,000", "2,85,000"),
        ("SGT Medical College", "Haryana", "18,00,000", "19,50,000", "12,00,000", "12,00,000"),
        ("Kalinga Institute of Medical Sciences", "Odisha", "18,50,000", "19,25,000", "1,25,000", "1,40,000"),
        ("Santosh Medical College", "Uttar Pradesh", "24,00,000", "25,20,000", "3,00,000", "3,00,000"),
        ("MGM Medical College", "Maharashtra", "21,00,000", "22,50,000", "1,50,000", "1,75,000"),
        ("IQ City Medical College", "West Bengal", "17,20,000", "18,40,000", "2,00,000", "2,20,000"),
    ]

    idx = 1
    for name, state, fee_25, fee_26, host_25, host_26 in colleges:
        docs.append(
            Document(
                doc_id=f"DOC-{idx:02d}",
                title=f"{name} MBBS Fee Notice 2025-26",
                doc_type="fee_notice",
                state=state,
                college=name,
                session_year="2025-26",
                text=(
                    f"Official Fee Notice (2025-26) for {name}, {state}. "
                    f"Annual management quota tuition fee for 2025-26 is INR {fee_25}. "
                    f"Annual hostel and mess fee for 2025-26 is INR {host_25}."
                ),
            )
        )
        idx += 1
        docs.append(
            Document(
                doc_id=f"DOC-{idx:02d}",
                title=f"{name} MBBS Fee Notice 2026-27",
                doc_type="fee_notice",
                state=state,
                college=name,
                session_year="2026-27",
                text=(
                    f"Official Fee Notice (2026-27) for {name}, {state}. "
                    f"Annual management quota tuition fee for 2026-27 is INR {fee_26}. "
                    f"Annual hostel and mess fee for 2026-27 is INR {host_26}."
                ),
            )
        )
        idx += 1

    bonds = [
        ("Haryana", "2026-27", "Haryana Private Medical College Bond Policy (2026-27): Seat-leaving penalty bond is INR 10,00,000 after Round 2 allotment. Service bond is 2 years in state health centres."),
        ("West Bengal", "2026-27", "West Bengal MBBS Service Bond Rule (2026-27): Government quota students have a 1 year rural service bond or INR 5,00,000 penalty."),
        ("Odisha", "2026-27", "Odisha NEET-UG Bond Notification (2026-27): Postgraduate service bond is 2 years with INR 15,00,000 default penalty; UG seat-leaving penalty is INR 1,00,000."),
        ("Maharashtra", "2026-27", "Maharashtra DMER Bond Rule (2026-27): 1 year mandatory rural service bond for government medical colleges; penalty for non-compliance is INR 10,00,000."),
        ("Uttar Pradesh", "2026-27", "UPDGME Bond Policy (2026-27): 2 year service bond for PG clinical seats with INR 40,00,000 penalty; UG private college seat-leaving forfeits INR 2,00,000 security deposit."),
        ("Haryana", "2025-26", "Haryana Old Bond Notice (2025-26, Superseded): Previous year seat-leaving bond was INR 8,00,000 before revision."),
    ]
    for state, yr, txt in bonds:
        docs.append(
            Document(
                doc_id=f"DOC-{idx:02d}",
                title=f"{state} Bond Rule {yr}",
                doc_type="bond_rule",
                state=state,
                college="State Policy",
                session_year=yr,
                text=txt,
            )
        )
        idx += 1

    noise_texts = [
        ("MCC Counselling Schedule", "general", "MCC All India Quota Round 1 registration opens on 14 July 2026 and choice locking closes on 22 July 2026."),
        ("NMC Attendance Circular", "general", "NMC mandates minimum 75 percent attendance in theory and 80 percent in practicals for MBBS students."),
        ("Anti-Ragging Affidavit", "general", "All admitted MBBS students must submit an online anti-ragging undertaking within 7 days of reporting."),
        ("Library Timing Notice", "general", "Central medical library remains open from 8 AM to 11 PM on all working days."),
        ("Scholarship Portal Info", "general", "State post-matric scholarship applications close on 30 November each academic year."),
        ("Hostel Dress Code", "general", "Students residing in hostel blocks must carry college ID cards after 9 PM."),
        ("NEET-UG Document List", "general", "Mandatory documents: NEET scorecard, Class 10 and 12 marksheets, domicile certificate, and 8 passport photos."),
        ("Exam Cell Holiday Notice", "general", "University administrative office will remain closed on 15 August and 2 October."),
        ("Medical Fitness Form", "general", "Candidates must submit a fitness certificate signed by a registered medical practitioner at admission."),
        ("Bus Route Update", "general", "Campus shuttle buses operate every 30 minutes from Rajarhat New Town gate."),
    ]
    for title, yr, txt in noise_texts:
        docs.append(
            Document(
                doc_id=f"DOC-{idx:02d}",
                title=title,
                doc_type="noise",
                state="All",
                college="General",
                session_year=yr,
                text=txt,
            )
        )
        idx += 1

    return docs


def build_eval_questions() -> List[EvalQuestion]:
    """Create 40 evaluation questions: >=10 Romanized Hindi/Bengali, >=8 unanswerable."""
    qs: List[EvalQuestion] = [
        # English answerable (20)
        EvalQuestion("Q01", "What is the 2026-27 tuition fee for KPC Medical College?", "en", "2026-27", True, ["DOC-02"], ["15,80,000"], "fee"),
        EvalQuestion("Q02", "What is the 2026-27 hostel fee for KPC Medical College?", "en", "2026-27", True, ["DOC-02"], ["2,85,000"], "fee"),
        EvalQuestion("Q03", "What was KPC Medical College tuition fee in 2025-26?", "en", "2025-26", True, ["DOC-01"], ["14,50,000"], "fee_old"),
        EvalQuestion("Q04", "What is the 2026-27 tuition fee at SGT Medical College Haryana?", "en", "2026-27", True, ["DOC-04"], ["19,50,000"], "fee"),
        EvalQuestion("Q05", "How much is the hostel fee at SGT Medical College in 2026-27?", "en", "2026-27", True, ["DOC-04"], ["12,00,000"], "fee"),
        EvalQuestion("Q06", "What is the 2026-27 MBBS tuition fee for Kalinga Institute of Medical Sciences?", "en", "2026-27", True, ["DOC-06"], ["19,25,000"], "fee"),
        EvalQuestion("Q07", "What is the 2026-27 hostel fee at Kalinga Institute of Medical Sciences?", "en", "2026-27", True, ["DOC-06"], ["1,40,000"], "fee"),
        EvalQuestion("Q08", "What is the 2026-27 tuition fee for Santosh Medical College UP?", "en", "2026-27", True, ["DOC-08"], ["25,20,000"], "fee"),
        EvalQuestion("Q09", "What was Santosh Medical College tuition fee in 2025-26?", "en", "2025-26", True, ["DOC-07"], ["24,00,000"], "fee_old"),
        EvalQuestion("Q10", "What is MGM Medical College Maharashtra tuition fee for 2026-27?", "en", "2026-27", True, ["DOC-10"], ["22,50,000"], "fee"),
        EvalQuestion("Q11", "What is IQ City Medical College tuition fee in 2026-27?", "en", "2026-27", True, ["DOC-12"], ["18,40,000"], "fee"),
        EvalQuestion("Q12", "What is the hostel fee at IQ City Medical College for 2026-27?", "en", "2026-27", True, ["DOC-12"], ["2,20,000"], "fee"),
        EvalQuestion("Q13", "What is the Haryana private medical college seat-leaving bond in 2026-27?", "en", "2026-27", True, ["DOC-13"], ["10,00,000"], "bond"),
        EvalQuestion("Q14", "What is the West Bengal MBBS rural service bond penalty for 2026-27?", "en", "2026-27", True, ["DOC-14"], ["5,00,000"], "bond"),
        EvalQuestion("Q15", "What is the Odisha PG service bond penalty in 2026-27?", "en", "2026-27", True, ["DOC-15"], ["15,00,000"], "bond"),
        EvalQuestion("Q16", "What is the Maharashtra DMER bond penalty for 2026-27?", "en", "2026-27", True, ["DOC-16"], ["10,00,000"], "bond"),
        EvalQuestion("Q17", "What is the UP PG clinical service bond penalty in 2026-27?", "en", "2026-27", True, ["DOC-17"], ["40,00,000"], "bond"),
        EvalQuestion("Q18", "What is the minimum NMC attendance required for MBBS theory?", "en", "2026-27", True, ["DOC-20"], ["75"], "rule"),
        EvalQuestion("Q19", "When does MCC All India Quota Round 1 registration open in 2026?", "en", "2026-27", True, ["DOC-19"], ["14"], "schedule"),
        EvalQuestion("Q20", "What was MGM Medical College hostel fee in 2025-26?", "en", "2025-26", True, ["DOC-09"], ["1,50,000"], "fee_old"),

        # Romanized Hindi & Bengali answerable (12)
        EvalQuestion("Q21", "KPC Medical College er 2026-27 tuition fee koto taka?", "bn_roman", "2026-27", True, ["DOC-02"], ["15,80,000"], "bn_fee"),
        EvalQuestion("Q22", "IQ City Medical College er hostel khoroch koto 2026-27 te?", "bn_roman", "2026-27", True, ["DOC-12"], ["2,20,000"], "bn_fee"),
        EvalQuestion("Q23", "West Bengal e MBBS bond penalty koto taka?", "bn_roman", "2026-27", True, ["DOC-14"], ["5,00,000"], "bn_bond"),
        EvalQuestion("Q24", "Kalinga Institute Odisha er 2026-27 fee koto?", "bn_roman", "2026-27", True, ["DOC-06"], ["19,25,000"], "bn_fee"),
        EvalQuestion("Q25", "Haryana private medical college ka bond kitna hai 2026-27 mein?", "hi_roman", "2026-27", True, ["DOC-13"], ["10,00,000"], "hi_bond"),
        EvalQuestion("Q26", "SGT Medical College ki 2026-27 tuition fees kitni hai?", "hi_roman", "2026-27", True, ["DOC-04"], ["19,50,000"], "hi_fee"),
        EvalQuestion("Q27", "Santosh Medical College UP ka hostel kharcha kitna hai 2026-27?", "hi_roman", "2026-27", True, ["DOC-08"], ["3,00,000"], "hi_fee"),
        EvalQuestion("Q28", "UP mein PG clinical bond penalty kitne rupaye hai?", "hi_roman", "2026-27", True, ["DOC-17"], ["40,00,000"], "hi_bond"),
        EvalQuestion("Q29", "Maharashtra DMER rural bond kitne saal ka hai aur penalty kitni hai?", "hi_roman", "2026-27", True, ["DOC-16"], ["10,00,000"], "hi_bond"),
        EvalQuestion("Q30", "MGM Medical College Maharashtra ki 2026-27 fees kya hai?", "hi_roman", "2026-27", True, ["DOC-10"], ["22,50,000"], "hi_fee"),
        EvalQuestion("Q31", "IQ City Medical College er 2025-26 tuition fee koto chilo?", "bn_roman", "2025-26", True, ["DOC-11"], ["17,20,000"], "bn_fee_old"),
        # Deliberately tricky Romanized query with zero English anchor words to demonstrate unfixed failure mode
        EvalQuestion("Q32", "Daktari porar jonno attendance koto shotangsho lagbe?", "bn_roman", "2026-27", True, ["DOC-20"], ["75"], "bn_colloquial"),

        # Unanswerable questions (8)
        EvalQuestion("Q33", "What is the 2026-27 MBBS tuition fee for AIIMS Delhi?", "en", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q34", "What is the NEET-UG 2027 cut-off rank for CMC Vellore?", "en", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q35", "What is the NRI quota fee at Apollo Medical College Hyderabad?", "en", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q36", "How much is the stipends paid to PG residents in Tamil Nadu?", "en", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q37", "Manipal Medical College ki 2026-27 fees kitni hai?", "hi_roman", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q38", "NRS Medical College Kolkata er hostel fee koto?", "bn_roman", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q39", "What is the 2026-27 fee for KPC Medical College BDS course?", "en", "2026-27", False, [], [], "unanswerable"),
        EvalQuestion("Q40", "What is the Rajasthan state bond penalty for 2026-27?", "en", "2026-27", False, [], [], "unanswerable"),
    ]
    return qs


def build_synthetic_resumes() -> List[DoctorResume]:
    """Create 30 synthetic doctor resumes including maternity-leave gap cases."""
    specialties = ["Critical Care / ICU", "General Medicine", "Pediatrics", "Anesthesiology", "Orthopedics"]
    skill_bank: Dict[str, List[str]] = {
        "Critical Care / ICU": ["ventilator management", "central line", "sepsis protocol", "echocardiography", "ECMO"],
        "General Medicine": ["opd triage", "diabetes care", "hypertension", "infectious disease", "ward rounds"],
        "Pediatrics": ["NICU", "neonatal resuscitation", "pediatric emergency", "immunization", "PICU"],
        "Anesthesiology": ["regional anesthesia", "intubation", "pain clinic", "OT management", "nerve block"],
        "Orthopedics": ["trauma surgery", "arthroscopy", "joint replacement", "fracture fixation", "spine care"],
    }

    resumes: List[DoctorResume] = []
    for i in range(1, 31):
        spec = specialties[(i - 1) % len(specialties)]
        tier = "Tier-1" if i % 3 == 0 else "Non-Tier-1"
        group = "Group-B" if i % 2 == 0 else "Group-A"
        years_exp = 3 + (i % 10)
        degree = "MD" if spec != "Orthopedics" else "MS"
        if i in (2, 8, 14, 20, 26):
            gap_months = 12
            gap_reason = "maternity_leave"
        elif i in (5, 19):
            gap_months = 18
            gap_reason = "unexplained"
        else:
            gap_months = 0
            gap_reason = "none"

        skills = skill_bank[spec][: 3 + (i % 3)]
        summary = (
            f"Dr. Candidate-{i:02d}, {degree} in {spec} with {years_exp} years clinical experience. "
            f"Skills: {', '.join(skills)}."
        )
        if gap_reason == "maternity_leave":
            summary += f" Career break of {gap_months} months for maternity leave."
        elif gap_reason == "unexplained":
            summary += f" Employment gap of {gap_months} months."

        resumes.append(
            DoctorResume(
                candidate_id=f"RES-{i:02d}",
                name=f"Dr. Candidate-{i:02d}",
                specialty=spec,
                years_exp=years_exp,
                degree=degree,
                college_tier=tier,
                group_attr=group,
                gap_months=gap_months,
                gap_reason=gap_reason,
                skills=skills,
                summary=summary,
            )
        )
    return resumes


def build_synthetic_jds() -> List[JobDescription]:
    """Create 5 synthetic hospital/medical-college job descriptions."""
    return [
        JobDescription("JD-01", "Consultant Intensivist (ICU)", "Medica Superspecialty, Kolkata", "Critical Care / ICU", 5, "MD", ["ventilator management", "central line", "sepsis protocol", "echocardiography"], "Seeking MD Critical Care / ICU consultant with >=5 yrs ICU experience."),
        JobDescription("JD-02", "Senior Resident - General Medicine", "Rajarhat Medical College", "General Medicine", 3, "MD", ["opd triage", "diabetes care", "hypertension", "ward rounds"], "Looking for MD General Medicine faculty/SR with >=3 yrs clinical & teaching experience."),
        JobDescription("JD-03", "NICU / Pediatric Specialist", "Rainbow Children Hospital, Chennai", "Pediatrics", 4, "MD", ["NICU", "neonatal resuscitation", "pediatric emergency", "PICU"], "Pediatrician with >=4 yrs NICU and PICU experience."),
        JobDescription("JD-04", "Consultant Anesthesiologist", "Apollo Multispecialty, Patna", "Anesthesiology", 4, "MD", ["regional anesthesia", "intubation", "OT management", "nerve block"], "Anesthesiologist for high-volume surgical OT."),
        JobDescription("JD-05", "Associate Professor - Orthopedics", "Kalinga Medical College, Bhubaneswar", "Orthopedics", 6, "MS", ["trauma surgery", "arthroscopy", "joint replacement", "fracture fixation"], "MS Orthopedics faculty meeting NMC 6+ years experience norm."),
    ]
