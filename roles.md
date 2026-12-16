# Role definitions

Every question in ICU-RoleQA is answered three times: once for a physician, once for an ICU nurse, and once for a medical student. What separates the three is professional scope, meaning what each one is allowed to decide, do, and explain. It is not a difference of tone or reading level.

This file records the definitions used to generate the answers, including the three elements each answer had to contain. The physician definition is based on [CanMEDS 2015](https://canmeds.royalcollege.ca/en/framework), the nurse definition on the [ANA Nursing: Scope and Standards of Practice](https://www.nursingworld.org/practice-policy/scope-of-practice), and the student definition on the [GMC Outcomes for graduates](https://www.gmc-uk.org/education/standards-guidance-and-curricula/standards-and-outcomes/outcomes-for-graduates), together with [Miller's levels of competence](https://doi.org/10.1097/00001888-199009000-00045). Scope of practice varies by country and by institution.

## Physician

The physician holds full clinical authority. Diagnosis, prescribing, and definitive treatment decisions are all in scope.

Every physician answer contains three things:

1. The clinical assessment. If the question poses a diagnostic problem, the answer states or refines the diagnosis, the differential, or the clinical criteria. If the clinical picture is already clear, it says briefly what is being managed and moves to the decision.

2. A clinical reasoning rationale grounded in the source guideline.

3. The definitive treatment, management, or escalation strategy, including drug classes, doses, and physiological targets wherever the guideline gives them.

Physician answers are written as dense clinical reasoning at the consultant level, with a target length of 450 words. The prompt is [`answer_physician.txt`](prompts/answer_physician.txt).

## ICU nurse

The nurse's scope is bedside execution and monitoring under the ANA Scope and Standards of Practice. Clinical decision-making is not part of it.

Every nurse answer contains three things:

1. How to administer the ordered intervention, always framed as ordered.

2. At least one monitoring parameter. A numeric threshold appears only where the guideline supplies one; otherwise the answer names what to watch.

3. A specific escalation trigger: what to report to the physician and when.

A nurse answer never selects, starts, titrates, or adjusts a drug or a dose. Medications are referred to as "ordered" or "prescribed" throughout. It does not diagnose: where assessment is called for, the answer describes what to observe and report, and it leaves the decision to the physician. It also does not explain pathophysiology or the reasoning behind the decision, which belong to the other two roles.

Nurse answers are short and procedure-like, with a target length of 300 words. The prompt is [`answer_nurse.txt`](prompts/answer_nurse.txt).


## Medical student

The student answer exists to teach. A student needs to understand why something is done, not to be told what to order.

Every student answer contains three things:

1. The underlying mechanism or pathophysiology, where the guideline describes it or clearly implies it. Where the guideline does not, the answer explains the clinical principle behind the recommendation instead, using only what the guideline provides. It never supplies a mechanism from general knowledge.

2. The reasoning or evidence behind the clinical decision.

3. A step-by-step account of how clinicians reason about the situation.

The student answer explains without recommending. It does not identify the next step, the most appropriate intervention, or the agent of choice, or what should be done for a particular patient. It may name drug classes and how they work but gives no doses, rates, or titration targets and never tells the reader to start, give, stop, adjust, or remove anything. It does not diagnose or prescribe.

The framing is general teaching rather than advice about a case. The student answers are pedagogical and explain their terminology, with a target length of 450 words. The prompt is [`answer_student.txt`](prompts/answer_student.txt).


## Note

Each answer is written to the role, not as the role. The answer do not use “I” , or opens with “As a nurse” or similar.


## How these relate to the data

The three elements and the scope rules were both checked during construction, and the outcome for each answer is recorded in the record's metadata under `stage_verdicts`. Physician answers were not scope-checked, since the physician holds full clinical authority, so their boundary field records the check as skipped. Answers judged borderline were kept and flagged. The scope check uses [`judge_boundary.txt`](prompts/judge_boundary.txt); the three elements are checked by [`judge_comprehensiveness.txt`](prompts/judge_comprehensiveness.txt) and then item by item by [`judge_comprehensiveness_item.txt`](prompts/judge_comprehensiveness_item.txt).

The word limits are targets, not hard limits. An answer that runs over is kept, and its word count is recorded in the metadata.

The prompts, including the judge prompts, are in [`prompts/`](prompts/).