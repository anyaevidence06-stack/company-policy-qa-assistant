# Evaluation review sheet

Model/provider: **groq openai/gpt-oss-120b**  ·  Run: 2026-12-15T20:11:23+00:00

Outcomes below are automatic suggestions. Read each answer against the reference and the
quotes, then edit `outcome` and `notes` in results.csv wherever your judgement differs.
The checks confirm sections and key facts are present; they cannot confirm the reasoning.

## Q1: How many days of annual leave do I get after my probation ends?

- Suggested outcome: **correct**
- HTTP 200 in 3.0s
- Expected: answer from 01_annual_leave_policy#3
- Reference: Full-time employees get 20 working days of paid annual leave per calendar year after completing probation (25 working days after more than 5 years of continuous service).

**API answer:** You receive 20 working days of paid annual leave per calendar year after completing probation.

- `01_annual_leave_policy#3`: Full-time employees receive **20 working days** of paid annual leave per calendar year after completing probation.

Reviewer decision: ______  Notes: ______

---

## Q2: How many unused leave days can I carry over into next year, and when do I have to use them?

- Suggested outcome: **correct**
- HTTP 200 in 3.8s
- Expected: answer from 01_annual_leave_policy#5
- Reference: Up to 5 unused days can be carried over, and they must be used by 31 March or they are lost.

**API answer:** You may carry over up to 5 unused annual leave days into the next calendar year. Carried‑over days must be taken by 31 March or they are lost.

- `01_annual_leave_policy#5`: Up to **5 unused days** may be carried over into the next calendar year.
- `01_annual_leave_policy#5`: Carried-over days must be used by **31 March**; any carried-over days not used by then are lost.

Reviewer decision: ______  Notes: ______

---

## Q3: When do I need a medical certificate for sick leave?

- Suggested outcome: **correct**
- HTTP 200 in 3.0s
- Expected: answer from 02_sick_leave_policy#3
- Reference: A medical certificate is required for any absence of more than 2 consecutive working days.

**API answer:** You need a medical certificate for any sick leave that lasts more than 2 consecutive working days.

- `02_sick_leave_policy#3`: A medical certificate from a registered medical practitioner is required for any absence of **more than 2 consecutive working days**.

Reviewer decision: ______  Notes: ______

---

## Q4: Which days am I expected to be in the office?

- Suggested outcome: **correct**
- HTTP 200 in 3.4s
- Expected: answer from 03_remote_and_hybrid_work_policy#1
- Reference: Hybrid staff are expected in the office on Tuesday and Thursday (the anchor days), at least 2 days per week.

**API answer:** You are expected to be in the office on Tuesday and Thursday.

- `03_remote_and_hybrid_work_policy#1`: **Tuesday and Thursday** are anchor days: all hybrid staff are expected in the office on these days.

Reviewer decision: ______  Notes: ______

---

## Q5: How far in advance do I need to request an international trip?

- Suggested outcome: **correct**
- HTTP 200 in 3.0s
- Expected: answer from 04_business_travel_policy#2
- Reference: International travel must be requested at least 21 days before departure.

**API answer:** International travel must be requested at least 21 days before departure.

- `04_business_travel_policy#2`: International travel must be requested at least **21 days** before departure.

Reviewer decision: ______  Notes: ______

---

## Q6: What is the deadline for submitting an expense claim?

- Suggested outcome: **correct**
- HTTP 200 in 2.8s
- Expected: answer from 05_expense_reimbursement_policy#2
- Reference: Expense claims must be submitted in Spendly within 30 days of the expense.

**API answer:** You must submit expense claims within 30 days of the expense.

- `05_expense_reimbursement_policy#2`: Submit claims in the Spendly expense tool within **30 days** of the expense.

Reviewer decision: ______  Notes: ______

---

## Q7: I lost my work laptop. What should I do?

- Suggested outcome: **correct**
- HTTP 200 in 3.3s
- Expected: answer from 06_it_equipment_and_security_policy#2
- Reference: Report the lost laptop to IT Support (it-support@kestrelnova.example) within 24 hours; IT will remotely lock and wipe it. If it was stolen, also report it to the police and share the report reference with IT.

**API answer:** You should report the lost laptop to IT Support within 24 hours, and IT will remotely lock and wipe the device. If the loss is due to theft, you must also report it to the police and share the police report reference with IT.

- `06_it_equipment_and_security_policy#2`: Report a lost or stolen device to IT Support (it-support@kestrelnova.example) **within 24 hours**.
- `06_it_equipment_and_security_policy#2`: IT will remotely lock and wipe the device.
- `06_it_equipment_and_security_policy#2`: Theft must also be reported to the police, and the report reference shared with IT.

Reviewer decision: ______  Notes: ______

---

## Q8: What is my yearly budget for training and courses?

- Suggested outcome: **correct**
- HTTP 200 in 2.9s
- Expected: answer from 07_learning_and_development_policy#1
- Reference: The learning budget is NGN 400,000 per calendar year for courses, certifications, conferences and books; unused budget does not carry over.

**API answer:** Your yearly budget for training and courses is NGN 400,000.

- `07_learning_and_development_policy#1`: Each permanent employee has a learning budget of **NGN 400,000 per calendar year** for courses, certifications, conferences and books.

Reviewer decision: ______  Notes: ______

---

## Q9: How much paternity leave do I get?

- Suggested outcome: **correct**
- HTTP 200 in 3.2s
- Expected: answer from 08_parental_leave_policy#2
- Reference: Fathers and partners get 10 working days of paternity leave at full pay, to be taken within 3 months of the birth or adoption, in up to two blocks.

**API answer:** You receive 10 working days of paternity leave at full pay.

- `08_parental_leave_policy#2`: Fathers and partners receive **10 working days** of paternity leave at full pay.

Reviewer decision: ______  Notes: ______

---

## Q10: A supplier sent me a gift worth NGN 25,000. Can I keep it?

- Suggested outcome: **correct**
- HTTP 200 in 3.3s
- Expected: answer from 09_code_of_conduct_gifts_policy#2
- Reference: Not automatically. Gifts above NGN 15,000 must be declared to Compliance within 5 working days, and Compliance decides whether it may be kept, returned or donated.

**API answer:** You must declare the NGN 25,000 gift to Compliance within 5 working days, and Compliance will decide whether you may keep it.

- `09_code_of_conduct_gifts_policy#2`: Gifts above NGN 15,000 must be **declared to Compliance within 5 working days** (compliance@kestrelnova.example).
- `09_code_of_conduct_gifts_policy#2`: Compliance decides whether the gift may be kept, returned or donated.

Reviewer decision: ______  Notes: ______

---

## Q11: I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. Is that within the limit, and who needs to approve my claim?

- Suggested outcome: **partially_correct** (Answer does not state: within the NGN 80,000 limit)
- HTTP 200 in 4.0s
- Expected: answer from 04_business_travel_policy#4, 05_expense_reimbursement_policy#3
- Reference: Yes, NGN 70,000 is within the NGN 80,000 per night domestic hotel limit. Because the item is above NGN 50,000, the claim needs approval from both the line manager and Finance.

**API answer:** The NGN 70,000 per night hotel cost is within the domestic hotel limit. Approval for the claim requires both your line manager and Finance.

- `04_business_travel_policy#4`: Domestic hotels: maximum **NGN 80,000 per night**.
- `05_expense_reimbursement_policy#3`: Items **above NGN 50,000**: line manager **and** Finance approval.

Reviewer decision: ______  Notes: ______

---

## Q12: The company paid NGN 300,000 for my certification. If I resign 8 months after finishing it, what do I owe, and what happens to my unused annual leave?

- Suggested outcome: **correct**
- HTTP 200 in 4.2s
- Expected: answer from 07_learning_and_development_policy#4, 01_annual_leave_policy#6
- Reference: The certification cost more than NGN 200,000 and you resign within 12 months, so you must repay 50% of the cost: NGN 150,000, deducted from your final salary where possible. Accrued but unused annual leave for the current year is paid out at your basic daily rate in your final salary.

**API answer:** You owe NGN 150,000 as repayment (50% of the NGN 300,000 cost) because the certification cost exceeds NGN 200,000 and you are resigning within 12 months of completion. The repayment amount will be deducted from your final salary where possible. Any accrued but unused annual leave will be paid out at your basic daily rate in your final salary.

- `07_learning_and_development_policy#4`: If the company pays for a single course or certification costing **more than NGN 200,000**, and the employee resigns within **12 months** of completing it, the employee must repay **50%** of the cost.
- `07_learning_and_development_policy#4`: The amount is deducted from the final salary where possible.
- `01_annual_leave_policy#6`: When employment ends, any accrued but unused annual leave for the current year is **paid out at the employee's basic daily rate** in the final salary.

Reviewer decision: ______  Notes: ______

---

## Q13: What percentage of my salary does the company contribute to my pension?

- Suggested outcome: **correct_refusal**
- HTTP 200 in 2.7s
- Expected: refusal
- Reference: Refuse: the documents do not cover pension contributions.

**API answer:** The policy documents do not contain information about this.


Reviewer decision: ______  Notes: ______

---

## Q14: Can I bring my dog to the office?

- Suggested outcome: **correct_refusal**
- HTTP 200 in 2.9s
- Expected: refusal
- Reference: Refuse: the documents do not cover pets in the office.

**API answer:** The policy documents do not contain information about this.


Reviewer decision: ______  Notes: ______

---

## Q15: What is the vesting schedule for employee stock options?

- Suggested outcome: **correct_refusal**
- HTTP 200 in 2.9s
- Expected: refusal
- Reference: Refuse: the documents do not cover stock options.

**API answer:** The policy documents do not contain information about this.


Reviewer decision: ______  Notes: ______

---
