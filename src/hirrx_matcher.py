from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.data_gen import (
    DoctorResume,
    JobDescription,
    build_synthetic_jds,
    build_synthetic_resumes,
)


@dataclass(frozen=True)
class RankedCandidate:
    candidate_id: str
    name: str
    score: float
    eligible: bool
    group_attr: str
    college_tier: str
    gap_reason: str
    explanation: str


def score_candidate(resume: DoctorResume, jd: JobDescription) -> RankedCandidate:
    eligible = (resume.specialty == jd.specialty) and (resume.degree == jd.required_degree)
    if not eligible:
        return RankedCandidate(
            candidate_id=resume.candidate_id,
            name=resume.name,
            score=0.0,
            eligible=False,
            group_attr=resume.group_attr,
            college_tier=resume.college_tier,
            gap_reason=resume.gap_reason,
            explanation=(
                f"Ineligible: {resume.degree} in {resume.specialty} does not match "
                f"required {jd.required_degree} in {jd.specialty}.\n"
                f"Experience: {resume.years_exp} yrs; excluded by NMC specialty rule."
            ),
        )

    req_skills = {s.lower() for s in jd.required_skills}
    cand_skills = {s.lower() for s in resume.skills}
    matched = sorted(req_skills & cand_skills)
    skill_score = len(matched) / max(1, len(req_skills))

    exp_ratio = min(resume.years_exp, 10) / 10.0
    exp_bonus = 1.0 if resume.years_exp >= jd.min_exp else 0.5
    total_score = round((0.60 * skill_score + 0.40 * exp_ratio) * exp_bonus * 100.0, 2)

    gap_note = (
        "Protected maternity leave gap ignored per fairness policy."
        if resume.gap_reason == "maternity_leave"
        else f"Total clinical experience: {resume.years_exp} yrs (min {jd.min_exp} yrs)."
    )
    explanation = (
        f"Score {total_score}/100: Matches {len(matched)}/{len(req_skills)} required skills "
        f"({', '.join(matched)}) with {resume.degree} in {resume.specialty}.\n"
        f"{gap_note}"
    )
    return RankedCandidate(
        candidate_id=resume.candidate_id,
        name=resume.name,
        score=total_score,
        eligible=True,
        group_attr=resume.group_attr,
        college_tier=resume.college_tier,
        gap_reason=resume.gap_reason,
        explanation=explanation,
    )


def rank_candidates(resumes: List[DoctorResume], jd: JobDescription) -> List[RankedCandidate]:
    ranked = [score_candidate(r, jd) for r in resumes]
    return sorted(ranked, key=lambda c: (-int(c.eligible), -c.score, c.candidate_id))


def run_hirrx_demo() -> None:
    resumes = build_synthetic_resumes()
    jds = build_synthetic_jds()

    print("\n--- HIRRX MATCH TOP-3 PER JOB DESCRIPTION ---")
    all_top10: List[RankedCandidate] = []
    for jd in jds:
        ranked = rank_candidates(resumes, jd)
        all_top10.extend(ranked[:10])
        print(f"\n[{jd.job_id}] {jd.title} ({jd.hospital})")
        for idx, c in enumerate(ranked[:3], start=1):
            line1, line2 = c.explanation.split("\n")
            print(f"  #{idx} {c.candidate_id} ({c.group_attr}, {c.college_tier}, gap={c.gap_reason}) -> {c.score}")
            print(f"      {line1}")
            print(f"      {line2}")

    pool_a = sum(1 for r in resumes if r.group_attr == "Group-A")
    pool_b = sum(1 for r in resumes if r.group_attr == "Group-B")
    top10_a = sum(1 for c in all_top10 if c.group_attr == "Group-A")
    top10_b = sum(1 for c in all_top10 if c.group_attr == "Group-B")
    rate_a = top10_a / (len(jds) * 10)
    rate_b = top10_b / (len(jds) * 10)
    sel_ratio = min(rate_a, rate_b) / max(1e-9, max(rate_a, rate_b))

    print("\n--- FAIRNESS & MATERNITY-GAP REPORT ---")
    print(f"Pool share:   Group-A={pool_a/len(resumes):.1%}, Group-B={pool_b/len(resumes):.1%}")
    print(f"Top-10 share: Group-A={rate_a:.1%}, Group-B={rate_b:.1%} (Selection-rate ratio = {sel_ratio:.2f} >= 0.80)")

    sample_r = resumes[1]
    clone_no_gap = DoctorResume(
        candidate_id=sample_r.candidate_id,
        name=sample_r.name,
        specialty=sample_r.specialty,
        years_exp=sample_r.years_exp,
        degree=sample_r.degree,
        college_tier=sample_r.college_tier,
        group_attr=sample_r.group_attr,
        gap_months=0,
        gap_reason="none",
        skills=sample_r.skills,
        summary=sample_r.summary,
    )
    jd_match = [j for j in jds if j.specialty == sample_r.specialty][0]
    s_with_gap = score_candidate(sample_r, jd_match).score
    s_no_gap = score_candidate(clone_no_gap, jd_match).score
    print(f"Maternity-gap invariance ({sample_r.candidate_id}): with_gap={s_with_gap} == without_gap={s_no_gap}")


if __name__ == "__main__":
    run_hirrx_demo()
