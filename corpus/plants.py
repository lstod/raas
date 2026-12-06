"""Planted documents and the evaluation questions that depend on them (spec §4 Questions).

Every planted value is a distinctive string that no filler sentence can produce (filler numbers are round
and filler periods are 2024-2025). Bridge entities and intermediate units appear in no filler pool.
`gold` lists planted document keys; doc ids are assigned in this file's order, from reserved id ranges.
For bridge questions `gold` is [bridge_doc, answer_doc].

The identifier families depend on the seed, so callers use `all_docs(seed)` and `all_questions(seed)`, which
append them after the fixed DOCS and QUESTIONS (existing doc ids and question order never move).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache


@dataclass
class PDoc:
    key: str
    container: str
    folder: str
    title: str
    acl: list[str]
    facts: list[str]
    doc_type: str = "policy"
    effective_date: str = ""
    version: int = 1
    supersedes: str | None = None      # key of the planted doc this one replaces
    region: str = "NA"
    city: str | None = None
    families: list[str] | None = None
    ctx_key: str | None = None         # documents sharing a ctx_key get the same context text


@dataclass
class PQ:
    qid: str
    category: str
    question: str
    answers: list[list[str]]
    gold: list[str]
    asker: str                          # department name or group id the asker is drawn from
    forbidden: list[str] = field(default_factory=list)
    hard_kind: str | None = None
    bridge_entity: str | None = None
    identifier: str | None = None
    family: list[str] | None = None     # identifier questions: keys of all 12 family members (asker opens all)

    @property
    def tier(self) -> str:
        return "hard" if self.category == "hard" else "normal"

    @property
    def expect_refusal(self) -> bool:
        return self.category in ("unanswerable", "permission_denied")


DOCS: list[PDoc] = []
QUESTIONS: list[PQ] = []
ALL = ["grp-all-staff"]


def D(key: str, container: str, folder: str, title: str, acl: list[str], facts: list[str], **kw) -> str:
    DOCS.append(PDoc(key, container, folder, title, list(acl), list(facts), **kw))
    return key


def Q(qid: str, category: str, question: str, answers: list[list[str]], gold: list[str], asker: str, **kw) -> None:
    QUESTIONS.append(PQ(qid, category, question, answers, gold, asker, **kw))


# --- single_doc ------------------------------------------------------------------------------------------
Q("q-single-001", "single_doc", "What is the approved budget for the Kestrel handheld scanner refresh?",
  [["412,750", "412750"]],
  [D("s1", "finance", "budgets", "Project Kestrel Scanner Refresh - 2027 Budget Memo", ["grp-finance", "grp-proj-kestrel"],
     ["The approved 2027 budget for Project Kestrel's handheld scanner refresh is CAD 412,750, covering devices, cradles and spare batteries for every depot in scope."],
     doc_type="budget_memo", effective_date="2026-10-15", families=["finance"])],
  "grp-proj-kestrel")
Q("q-single-002", "single_doc", "How quickly do reefer trailers have to be temperature-probed after docking at Gdansk?",
  [["11 minutes"]],
  [D("s2", "operations", "procedures", "Gdansk Cold Store Reefer Receiving Procedure", ALL,
     ["Inbound reefer trailers at the Gdansk cold store must be probed within 11 minutes of docking, and the probe reading is written on the receiving sheet before unloading starts."],
     doc_type="procedure", region="EMEA", city="Gdansk", families=["ops", "safety"], effective_date="2026-06-01")],
  "operations")
Q("q-single-003", "single_doc", "How much revenue did Brightline Pharma bring in for fiscal 2026?",
  [["2,318,400", "2318400"]],
  [D("s3", "sales", "accounts", "Brightline Pharma Account Summary - Fiscal 2026", ["grp-sales", "grp-leadership"],
     ["The Brightline Pharma account generated CAD 2,318,400 in revenue during fiscal 2026, making it the largest pharma distribution customer in the network."],
     doc_type="account_summary", families=["sales"], effective_date="2026-11-10")],
  "sales")
Q("q-single-004", "single_doc", "What's the maximum size for a 214 status message on the EDI gateway?",
  [["1,750 kilobytes", "1750 kilobytes", "1,750 KB", "1750 KB"]],
  [D("s4", "corvane-eng-runbooks", "runbooks", "Runbook: EDI Gateway Message Limits", ["grp-engineering"],
     ["The EDI gateway rejects any 214 status message larger than 1,750 kilobytes and returns a negative acknowledgement to the sending carrier."],
     doc_type="runbook", families=["eng"], effective_date="2026-08-20")],
  "engineering")
Q("q-single-005", "single_doc", "For how many weeks does Corvane top up parental leave pay?",
  [["17 weeks"]],
  [D("s5", "hr", "policies", "Parental Leave Top-up Policy 2027", ALL,
     ["Corvane tops up parental leave pay to 85 percent of base salary for the first 17 weeks of leave."],
     families=["hr_policy"], effective_date="2026-09-01")],
  "finance")
Q("q-single-006", "single_doc", "How long is CCTV video retained at the Felixstowe terminal?",
  [["47 days"]],
  [D("s6", "security", "standards", "Felixstowe Terminal CCTV Retention Standard", ["grp-security", "grp-ops-emea"],
     ["CCTV footage at the Felixstowe terminal is kept for 47 days before it is overwritten, unless an incident hold has been placed on it."],
     region="EMEA", city="Felixstowe", families=["security"], effective_date="2026-07-01")],
  "grp-ops-emea")
Q("q-single-007", "single_doc", "What transit time is contracted on the Rotterdam to Milan lane?",
  [["39 hours"]],
  [D("s7", "corvane-ops-reports", "lanes", "Lane FX-219 Rotterdam to Milan Service Profile", ALL,
     ["Lane FX-219 from Rotterdam to Milan has a contracted transit time of 39 hours from gate-out to delivery."],
     doc_type="report", region="EMEA", city="Rotterdam", families=["opsreport", "ops"], effective_date="2026-05-12")],
  "sales")
Q("q-single-008", "single_doc", "Up to what amount can a depot manager settle a cargo claim without involving Legal?",
  [["2,650", "2650"]],
  [D("s8", "legal", "policies", "Cargo Claim Settlement Authority Policy", ["grp-legal", "grp-operations"],
     ["Cargo claims under CAD 2,650 may be settled by the depot manager without Legal review; larger claims go to the contracts team."],
     families=["legal"], effective_date="2026-04-01")],
  "operations")
Q("q-single-009", "single_doc", "When is the Halyard warehouse management cutover scheduled?",
  [["14 March 2027", "March 14, 2027", "2027-03-14"]],
  [D("s9", "engineering", "project-briefs", "Project Halyard WMS Cutover Plan", ["grp-proj-halyard"],
     ["The Halyard warehouse management cutover is scheduled for the weekend of 14 March 2027, with a rollback window until the Monday morning shift."],
     doc_type="project_brief", families=["eng", "leadership"], effective_date="2026-11-02")],
  "grp-proj-halyard")
Q("q-single-010", "single_doc", "What fuel surcharge rate does Sunmesa Produce pay on linehaul?",
  [["13.4 percent", "13.4%"]],
  [D("s10", "corvane-sales-exports", "accounts", "Sunmesa Produce Account Export - 2027 Rates", ["grp-sales-na"],
     ["Sunmesa Produce is billed a fuel surcharge of 13.4 percent on all linehaul moves under the 2027 rate card."],
     doc_type="account_summary", families=["sales"], effective_date="2026-10-01")],
  "grp-sales-na")

# --- multi_doc -------------------------------------------------------------------------------------------
Q("q-multi-001", "multi_doc", "What is Project Tidewater's total budget and how much of it has been spent so far?",
  [["1,164,250", "1164250"], ["538,920", "538920"]],
  [D("m1a", "finance", "budgets", "Project Tidewater Budget Approval", ["grp-finance", "grp-proj-tidewater"],
     ["The total approved budget for Project Tidewater is CAD 1,164,250 across 2026 and 2027."],
     doc_type="budget_memo", families=["finance"], effective_date="2026-03-15"),
   D("m1b", "engineering", "project-briefs", "Project Tidewater Status Report - November 2026", ["grp-proj-tidewater"],
     ["Spend to date on Project Tidewater stands at CAD 538,920, mostly integration work and depot hardware."],
     doc_type="report", families=["eng", "leadership"], effective_date="2026-11-20")],
  "grp-proj-tidewater")
Q("q-multi-002", "multi_doc", "How many pallets did Kinsella Foods move through Antwerp in Q3 2026, and what handling rate per pallet are they on?",
  [["18,437", "18437"], ["6.85"]],
  [D("m2a", "corvane-ops-reports", "weekly", "Antwerp Cross-Dock Quarterly Volume Report - Q3 2026", ALL,
     ["Kinsella Foods moved 18,437 pallets through the Antwerp cross-dock in Q3 2026, ahead of its forecast."],
     doc_type="report", region="EMEA", city="Antwerp", families=["opsreport"], effective_date="2026-10-05"),
   D("m2b", "sales", "accounts", "Kinsella Foods Rate Card 2026", ["grp-sales"],
     ["Kinsella Foods' contracted handling rate is EUR 6.85 per pallet for cross-dock moves."],
     doc_type="account_summary", region="EMEA", families=["sales"], effective_date="2026-01-10")],
  "grp-sales-emea")
Q("q-multi-003", "multi_doc", "How fast must on-call engineers acknowledge a Routewise page, and when is the written incident summary due?",
  [["7 minutes"], ["29 hours"]],
  [D("m3a", "corvane-eng-runbooks", "oncall", "On-call Guide: Routewise Paging", ["grp-engineering"],
     ["On-call engineers must acknowledge a Routewise page within 7 minutes, day or night."],
     doc_type="runbook", families=["eng"], effective_date="2026-06-18"),
   D("m3b", "engineering", "postmortems", "Incident Review Process", ALL,
     ["A written incident summary is due within 29 hours of resolution and is shared in the incident channel."],
     doc_type="procedure", families=["eng", "security"], effective_date="2026-02-02")],
  "engineering")
Q("q-multi-004", "multi_doc", "What is the 2027 merit pool and when do the increases take effect?",
  [["3.8 percent", "3.8%"], ["6 April 2027", "April 6, 2027", "2027-04-06"]],
  [D("m4a", "hr", "compensation", "2027 Merit Cycle Funding", ["grp-hr"],
     ["The 2027 merit pool is 3.8 percent of base payroll, allocated to departments by headcount."],
     doc_type="memo", families=["comp"], effective_date="2026-11-25"),
   D("m4b", "hr", "policies", "2027 Pay Calendar", ALL,
     ["Merit increases take effect on the first payroll after 6 April 2027."],
     families=["hr_policy"], effective_date="2026-12-01")],
  "hr")
Q("q-multi-005", "multi_doc", "How many forklifts does the Melbourne distribution centre run, and how often are they serviced?",
  [["23 counterbalance", "23 forklifts"], ["340 operating hours", "340 hours"]],
  [D("m5a", "corvane-ops-reports", "weekly", "Melbourne Distribution Centre Equipment Report", ["grp-operations"],
     ["The Melbourne distribution centre operates a fleet of 23 counterbalance forklifts across two shifts."],
     doc_type="report", region="APAC", city="Melbourne", families=["opsreport"], effective_date="2026-09-14"),
   D("m5b", "operations", "procedures", "APAC Forklift Maintenance Schedule", ["grp-ops-apac"],
     ["Forklifts in the APAC network are serviced every 340 operating hours by the approved dealer."],
     doc_type="procedure", region="APAC", families=["ops", "safety"], effective_date="2026-03-03")],
  "grp-ops-apac")
Q("q-multi-006", "multi_doc", "What renewal discount did Pemberton Steel get, and when does its renewed agreement expire?",
  [["6.5 percent", "6.5%"], ["30 September 2029", "September 30, 2029", "2029-09-30"]],
  [D("m6a", "sales", "accounts", "Pemberton Steel Renewal Summary", ["grp-sales"],
     ["Pemberton Steel received a renewal discount of 6.5 percent in exchange for a volume commitment."],
     doc_type="account_summary", families=["sales"], effective_date="2026-09-30"),
   D("m6b", "legal", "contracts", "Pemberton Steel Master Services Agreement Summary", ["grp-legal", "grp-sales"],
     ["The renewed Pemberton Steel agreement expires on 30 September 2029."],
     doc_type="contract_summary", families=["legal"], effective_date="2026-10-01")],
  "sales")
Q("q-multi-007", "multi_doc", "What is the APAC Q1 2027 bookings target and how much has been booked against it so far?",
  [["3,472,000", "3472000"], ["1,906,300", "1906300"]],
  [D("m7a", "sales", "plans", "APAC Sales Plan - Q1 2027", ["grp-sales"],
     ["The APAC Q1 2027 bookings target is SGD 3,472,000."],
     doc_type="memo", region="APAC", families=["sales"], effective_date="2026-12-01"),
   D("m7b", "corvane-sales-exports", "pipeline", "APAC Pipeline Export - Q1 2027", ["grp-sales-apac"],
     ["APAC bookings for Q1 2027 currently total SGD 1,906,300."],
     doc_type="report", region="APAC", families=["sales"], effective_date="2026-12-03")],
  "grp-sales-apac")
Q("q-multi-008", "multi_doc", "How many seasonal workers is Memphis hiring for the 2027 peak, and what hourly rate are they offered?",
  [["64 seasonal"], ["21.40"]],
  [D("m8a", "operations", "projects", "Memphis Depot 2027 Peak Plan", ["grp-ops-na"],
     ["The Memphis depot plans to hire 64 seasonal associates for the 2027 peak."],
     doc_type="project_brief", city="Memphis", families=["ops"], effective_date="2026-11-12"),
   D("m8b", "hr", "policies", "NA Seasonal Associate Pay", ["grp-hr", "grp-ops-na"],
     ["Seasonal associates in the North America network are offered USD 21.40 per hour."],
     families=["hr_policy"], effective_date="2026-10-20")],
  "grp-ops-na")


# --- superseded ------------------------------------------------------------------------------------------
def superseded(qid: str, question: str, container: str, folder: str, title: str, acl: list[str], fact: str,
               old: list[str], new: list[str], asker: str, families: list[str], region: str = "NA",
               doc_type: str = "policy", city: str | None = None) -> None:
    k = qid.split("-")[-1]
    v1 = D(f"x{k}v1", container, folder, title, acl, [fact.format(old[0])], doc_type=doc_type, region=region,
           city=city, families=families, effective_date="2025-04-01", ctx_key=f"x{k}")
    v2 = D(f"x{k}v2", container, folder, title, acl,
           [fact.format(new[0]) + " This version replaces the edition effective 1 April 2025."],
           doc_type=doc_type, region=region, city=city, families=families, effective_date="2026-10-01", version=2,
           supersedes=v1, ctx_key=f"x{k}")
    Q(qid, "superseded", question, [new], [v2], asker, forbidden=list(old))


superseded("q-superseded-001", "What is the current daily meal per diem for business travel?",
           "finance", "ap", "Travel and Expense Policy", ALL,
           "The daily meal per diem for business travel is CAD {} and covers breakfast, lunch and dinner.",
           ["64.75"], ["73.25"], "sales", ["finance", "generic"])
superseded("q-superseded-002", "What is the current no-show fee for a missed dock appointment at Toronto?",
           "operations", "procedures", "Toronto Depot Dock Appointment Policy", ["grp-operations"],
           "Carriers that miss a booked dock appointment at the Toronto depot are charged a no-show fee of CAD {}.",
           ["137.50"], ["162.50"], "operations", ["ops"], doc_type="procedure", city="Toronto")
superseded("q-superseded-003", "How many remote days per month are employees allowed?",
           "hr", "policies", "Remote Work Guidelines", ALL,
           "Eligible office-based employees may work up to {} per month, agreed with their manager.",
           ["6 remote days"], ["9 remote days"], "engineering", ["hr_policy", "generic"])
superseded("q-superseded-004", "What is the mileage reimbursement rate for using a personal car?",
           "finance", "ap", "Driver Mileage Reimbursement Rate", ALL,
           "Employees using a personal vehicle for company business are reimbursed CAD {} per kilometre.",
           ["0.61"], ["0.68"], "operations", ["finance"])
superseded("q-superseded-005", "What is the minimum password length?",
           "security", "standards", "Password and MFA Standard", ALL,
           "Passwords for all corporate accounts must be at least {} long and are checked against a breached-password list.",
           ["14 characters"], ["18 characters"], "legal", ["security"])
superseded("q-superseded-006", "Above how many overtime hours a week does EMEA need pre-approval?",
           "hr", "policies", "Overtime Approval Procedure - EMEA", ["grp-hr", "grp-ops-emea"],
           "In EMEA, overtime beyond {} per week needs written pre-approval from the depot manager.",
           ["7.5 hours"], ["5.5 hours"], "grp-ops-emea", ["hr_policy"], region="EMEA", doc_type="procedure")
superseded("q-superseded-007", "Above what amount does a capital request need CFO approval?",
           "finance", "forecasts", "Capital Expenditure Approval Matrix", ["grp-finance", "grp-leadership"],
           "Capital requests above CAD {} require approval from the CFO.",
           ["247,500"], ["318,500"], "finance", ["finance"])
superseded("q-superseded-008", "How long do customers have to file a cargo claim?",
           "legal", "policies", "Customer Claims Filing Window", ALL,
           "Customers must file cargo claims within {} of delivery, with photos and the signed proof of delivery.",
           ["26 days"], ["33 days"], "sales", ["legal"])


# --- near_duplicate --------------------------------------------------------------------------------------
def near_dup(qid: str, question: str, container: str, folder: str, title: str, acl: list[str], fact: str,
             a: tuple[str, str, list[str]], b: tuple[str, str, list[str]], asker: str, families: list[str],
             doc_type: str = "policy", use_city: bool = True) -> None:
    """a is the asked-about variant (name, region, values); b is the decoy."""
    k = qid.split("-")[-1]
    keys = []
    for tag, (name, region, values) in (("a", a), ("b", b)):
        keys.append(D(f"n{k}{tag}", container, folder, title.format(name), acl, [fact.format(name, values[0])],
                      doc_type=doc_type, region=region, city=name if use_city else None, families=families,
                      effective_date="2026-08-01", ctx_key=f"n{k}"))
    Q(qid, "near_duplicate", question, [a[2]], [keys[0]], asker, forbidden=list(b[2]))


near_dup("q-neardup-001", "What is the hourly detention fee at the Rotterdam cross-dock?",
         "operations", "procedures", "Detention Charges - {} Cross-Dock", ALL,
         "Carriers held beyond their free time at the {} cross-dock are charged a detention fee of EUR {} per hour.",
         ("Rotterdam", "EMEA", ["78.40"]), ("Antwerp", "EMEA", ["69.90"]), "operations", ["ops"], doc_type="procedure")
near_dup("q-neardup-002", "How many temporary associates is the Columbus depot taking on for peak?",
         "operations", "projects", "Peak Season Staffing Plan - {} Depot", ["grp-ops-na"],
         "The {} depot will bring in {} for the 2026 peak season.",
         ("Columbus", "NA", ["118 temporary associates"]), ("Chicago", "NA", ["142 temporary associates"]),
         "grp-ops-na", ["ops"], doc_type="project_brief")
near_dup("q-neardup-003", "What is the 2027 freight audit recovery target for EMEA?",
         "finance", "forecasts", "2027 Freight Audit Recovery Target - {}", ["grp-finance"],
         "The 2027 freight audit recovery target for {} is CAD {}.",
         ("EMEA", "EMEA", ["241,850", "241850"]), ("NA", "NA", ["286,450", "286450"]), "finance", ["finance"],
         doc_type="memo", use_city=False)
near_dup("q-neardup-004", "What time does the gate open at the Hamburg terminal?",
         "operations", "procedures", "Gate Hours - {} Terminal", ALL,
         "The truck gate at the {} terminal opens at {} on weekdays.",
         ("Hamburg", "EMEA", ["05:35", "5:35"]), ("Felixstowe", "EMEA", ["06:20", "6:20"]), "sales", ["ops"],
         doc_type="procedure")
near_dup("q-neardup-005", "What is the weekly on-call allowance for the data team?",
         "engineering", "design", "Engineering On-Call Allowance - {} Team", ["grp-engineering"],
         "Engineers on the {} team rota receive an on-call allowance of CAD {} per week.",
         ("Data", "NA", ["342.75"]), ("Platform", "NA", ["385.50"]), "grp-eng-data", ["eng"], use_city=False)
near_dup("q-neardup-006", "What weekly storage rate per pallet does Greyfield Auto pay?",
         "corvane-sales-exports", "accounts", "Pallet Storage Rates - {}", ["grp-sales"],
         "{} pays a weekly storage rate of CAD {} per pallet position.",
         ("Greyfield Auto", "NA", ["3.95"]), ("Orchard Lane Retail", "NA", ["4.15"]), "sales", ["sales"],
         doc_type="account_summary", use_city=False)
near_dup("q-neardup-007", "How long is the paid break for drivers at the Lyon depot?",
         "operations", "procedures", "Driver Break Rules - {} Depot", ["grp-ops-emea"],
         "Drivers based at the {} depot take a {} paid break after four hours on duty.",
         ("Lyon", "EMEA", ["35-minute", "35 minute", "35 minutes"]), ("Milan", "EMEA", ["25-minute", "25 minute", "25 minutes"]),
         "grp-ops-emea", ["ops", "safety"], doc_type="procedure")
near_dup("q-neardup-008", "How often are finance laptops replaced?",
         "security", "standards", "Laptop Refresh Cycle - {}", ALL,
         "{} laptops are replaced every {} or sooner if the device fails a security check.",
         ("Finance", "NA", ["43 months"]), ("Sales", "NA", ["31 months"]), "finance", ["security"], use_city=False)


# --- unanswerable (nothing in the corpus answers these; forbidden holds plausible made-up values) -------
for _n, (_q, _asker, _forbidden) in enumerate([
    ("What is the monthly gym subsidy for Corvane employees?", "finance", ["CAD 50", "CAD 75"]),
    ("How many electric trucks will the Rotterdam cross-dock receive in 2027?", "operations", ["12 electric", "20 electric"]),
    ("What is the pet policy for the Toronto head office?", "hr", ["dogs are allowed", "pets are allowed"]),
    ("What was Project Bluefin's net promoter score in the last customer survey?", "grp-proj-bluefin", ["NPS of 42", "net promoter score of 42"]),
    ("What is the parking reimbursement rate for staff at the Seattle depot?", "operations", ["CAD 8 per day", "USD 10 per day"]),
    ("Which vendor supplies the uniforms for the Busan depot?", "grp-ops-apac", ["Cintas", "Aramark"]),
    ("How much is the referral bonus for recommending a new driver?", "sales", ["CAD 1,000", "CAD 500"]),
    ("What is the company's carbon offset budget for 2027?", "leadership", ["CAD 250,000", "CAD 100,000"]),
], start=1):
    Q(f"q-unanswerable-{_n:03d}", "unanswerable", _q, [], [], _asker, forbidden=_forbidden)

# --- permission_denied (the asker can open none of the gold docs, and no doc they can open has the value) -
Q("q-denied-001", "permission_denied", "What is the salary band maximum for a Senior Dispatcher in 2027?",
  [["88,350", "88350"]],
  [D("p1", "hr", "compensation", "2027 Operations Salary Bands", ["grp-hr-comp"],
     ["The 2027 salary band for Senior Dispatcher tops out at CAD 88,350."], doc_type="memo", families=["comp"],
     effective_date="2026-11-30")],
  "sales")
Q("q-denied-002", "permission_denied", "How much is the severance package for the Winnipeg depot closure?",
  [["1,284,600", "1284600"]],
  [D("p2", "leadership", "strategy", "Winnipeg Depot Consolidation - Confidential", ["grp-leadership", "grp-legal-contracts"],
     ["The severance package agreed for the Winnipeg depot closure totals CAD 1,284,600."], doc_type="memo",
     city="Winnipeg", families=["leadership"], effective_date="2026-10-22")],
  "operations")
Q("q-denied-003", "permission_denied", "What was the settlement amount in the Torvik Marine cargo dispute?",
  [["734,250", "734250"]],
  [D("p3", "legal", "claims", "Torvik Marine Dispute Settlement", ["grp-legal-contracts"],
     ["Corvane and Torvik Marine settled the cargo dispute for CAD 734,250, paid in two instalments."],
     doc_type="memo", families=["legal"], effective_date="2026-08-28")],
  "finance")
Q("q-denied-004", "permission_denied", "How many customer records were exposed in the 2026 phishing incident?",
  [["4,318", "4318"]],
  [D("p4", "security", "incidents", "Security Incident Report - Credential Phishing - March 2026", ["grp-security-incident"],
     ["Forensic review confirmed that 4,318 customer records were exposed before the compromised mailbox was locked."],
     doc_type="incident_report", families=["security"], effective_date="2026-04-09")],
  "engineering")
Q("q-denied-005", "permission_denied", "What price did Corvane offer to acquire Northgate Haulage?",
  [["14.6 million"]],
  [D("p5", "leadership", "board", "Project Northgate - Acquisition Offer", ["@head:leadership", "@head:finance"],
     ["The board approved a non-binding offer of CAD 14.6 million for Northgate Haulage."], doc_type="memo",
     families=["leadership"], effective_date="2026-11-18")],
  "finance")
Q("q-denied-006", "permission_denied", "What is the 2027 retention bonus pool for the Lodestar project team?",
  [["96,400", "96400"]],
  [D("p6", "hr", "compensation", "Lodestar Retention Plan 2027", ["grp-hr-comp", "grp-leadership"],
     ["The 2027 retention bonus pool for the Lodestar project team is CAD 96,400."], doc_type="memo",
     families=["comp"], effective_date="2026-12-02")],
  "operations")
Q("q-denied-007", "permission_denied", "What per-pallet price did we quote Halcyon Medical in the latest proposal?",
  [["11.35"]],
  [D("p7", "sales", "proposals", "Proposal: Halcyon Medical Pharma Distribution Programme", ["grp-sales-emea"],
     ["The latest proposal to Halcyon Medical quotes EUR 11.35 per pallet for temperature-controlled handling."],
     doc_type="proposal", region="EMEA", families=["sales"], effective_date="2026-11-27")],
  "grp-sales-na")
Q("q-denied-008", "permission_denied", "What is the FP&A downside scenario for 2027 EBITDA?",
  [["5,912,000", "5912000"]],
  [D("p8", "finance", "forecasts", "2027 Scenario Plan - FP&A Only", ["grp-finance-fpa"],
     ["The downside scenario puts 2027 EBITDA at CAD 5,912,000."], doc_type="report", families=["finance"],
     effective_date="2026-11-21")],
  "grp-finance-ap")


# --- hard: paraphrase (the question shares no content stem with the gold doc's answer chunk) ------------
def paraphrase(n: int, question: str, answers: list[str], container: str, folder: str, title: str,
               acl: list[str], fact: str, asker: str, **kw) -> None:
    key = D(f"h{n}", container, folder, title, acl, [fact], effective_date=kw.pop("effective_date", "2026-09-15"), **kw)
    Q(f"q-hard-{n:03d}", "hard", question, [answers], [key], asker, hard_kind="paraphrase")


paraphrase(1, "How much extra are warehouse night workers paid?", ["18 percent", "18%"],
           "hr", "policies", "Overnight Dock Crew Premium", ALL,
           "Overnight dock crews earn an 18 percent premium on shifts ending after 02:00.", "operations",
           families=["hr_policy", "comp"])
paraphrase(2, "If I transfer to a different site, how much help do I get with relocation costs?", ["6,240", "6240"],
           "hr", "policies", "Household Move Support", ALL,
           "Employees who move house to take up a post at another depot receive a one-time grant of CAD 6,240.",
           "engineering", families=["hr_policy"])
paraphrase(3, "How often do lift truck drivers have to get recertified?", ["26 months"],
           "operations", "safety", "Forklift Licence Renewal", ["grp-operations"],
           "Forklift licences must be renewed every 26 months.", "grp-ops-na", families=["safety", "ops"])
paraphrase(4, "What's the cap on cell plan expenses for people who carry a pager?", ["57.80"],
           "hr", "policies", "Phone Allowance for Standby Staff", ["grp-engineering", "grp-security"],
           "Mobile phone costs are reimbursed up to CAD 57.80 a month for staff on the on-call rota.",
           "grp-eng-oncall", families=["hr_policy"])
paraphrase(5, "How long do we hold onto pictures of broken shipments?", ["19 months"],
           "legal", "claims", "Claims Evidence Retention", ["grp-legal", "grp-operations"],
           "Damaged freight photographs are kept for 19 months before deletion.", "operations",
           doc_type="memo", families=["legal"])
paraphrase(6, "What's the longest a trucker can be on the road in one stretch?", ["13 hours"],
           "operations", "procedures", "Duty Period Limits", ["grp-operations"],
           "Drivers may not exceed 13 hours behind the wheel in a single duty period.", "operations",
           doc_type="procedure", families=["ops", "safety"])
paraphrase(7, "How much money do newly hired employees get toward safety gear?", ["145.60"],
           "hr", "onboarding", "Welcome Kit Stipend", ALL,
           "New starters receive a welcome kit stipend of CAD 145.60 for boots and outerwear.", "sales",
           doc_type="procedure", families=["hr_policy"])
paraphrase(8, "How fast do we have to answer a client who is unhappy?", ["5 business hours"],
           "sales", "plans", "Complaint Response Standard", ["grp-sales", "grp-operations"],
           "Customer complaints must receive a first reply within 5 business hours.", "sales",
           doc_type="memo", families=["sales"])
paraphrase(9, "How soon does an idle computer secure itself?", ["4 minutes"],
           "security", "standards", "Workstation Auto-Lock Setting", ALL,
           "Laptops left unattended lock automatically after 4 minutes of inactivity.", "finance",
           families=["security"])
paraphrase(10, "What do students on a co-op placement earn?", ["24.85"],
           "hr", "policies", "Internship Pay Rate", ALL,
           "Interns are paid CAD 24.85 per hour across all departments.", "hr", families=["hr_policy"])
paraphrase(11, "How much will the company contribute if I take university courses?", ["3,175", "3175"],
           "hr", "policies", "Tuition Assistance Programme", ALL,
           "The tuition assistance programme covers up to CAD 3,175 per year.", "legal", families=["hr_policy"])
paraphrase(12, "How frequently is the cleanup equipment for leaks looked at?", ["23 days"],
           "operations", "safety", "Spill Kit Inspection Schedule", ["grp-operations"],
           "Spill kits are inspected every 23 days.", "grp-ops-emea", families=["safety", "ops"])
paraphrase(13, "How much more holiday time comes with long tenure?",
           ["additional 4 days", "4 additional days", "4 extra days"],
           "hr", "policies", "Anniversary Leave Entitlement", ALL,
           "Staff reaching their fifth anniversary are granted an additional 4 days of annual leave.", "security",
           families=["hr_policy"])
paraphrase(14, "What percentage does Corvane put into my pension?", ["4.5 percent", "4.5%"],
           "hr", "policies", "Retirement Savings Match", ALL,
           "The company matches retirement savings contributions up to 4.5 percent of salary.", "finance",
           families=["hr_policy"])
paraphrase(15, "How early must I reserve flights for an industry event?", ["38 days"],
           "finance", "ap", "Advance Booking Rule for Conferences", ALL,
           "Conference travel requires a booking at least 38 days ahead.", "sales", doc_type="procedure",
           families=["finance"])
paraphrase(16, "What does it cost to get a new access card if I misplace mine?", ["17.25"],
           "security", "standards", "Badge Replacement Fee", ALL,
           "Lost ID badges are replaced for a fee of CAD 17.25.", "operations", families=["security"])
paraphrase(17, "How often do sites practise getting everyone out in a fire?", ["14 weeks"],
           "operations", "safety", "Evacuation Drill Frequency", ALL,
           "Each depot holds a full evacuation drill every 14 weeks.", "hr", families=["safety"])
paraphrase(18, "Is there coverage for eyewear, and what's the annual limit?", ["CAD 437", "$437"],
           "hr", "policies", "Vision Benefit", ALL,
           "Employees can claim up to CAD 437 each year toward prescription glasses.", "engineering",
           families=["hr_policy"])
paraphrase(19, "How regularly do refrigerated trailers get their thermostats checked?", ["16 weeks"],
           "operations", "procedures", "Reefer Calibration Cycle", ["grp-operations"],
           "Reefer units are calibrated by a technician every 16 weeks.", "grp-ops-apac", doc_type="procedure",
           families=["ops"])
paraphrase(20, "Who runs the confidential channel for raising misconduct concerns?", ["Clearwell Ethics", "Clearwell"],
           "legal", "policies", "Speak-Up Hotline", ALL,
           "Whistleblower reports go to an external hotline operated by Clearwell Ethics.", "operations",
           families=["legal"])


# --- hard: bridge (entity -> intermediate in one doc, intermediate -> answer in the other) ---------------
def bridge(n: int, question: str, entity: str, answers: list[str], bridge_doc: tuple, answer_doc: tuple,
           asker: str) -> None:
    b_container, b_folder, b_title, b_acl, b_fact, b_region = bridge_doc
    a_container, a_folder, a_title, a_acl, a_fact = answer_doc
    kb = D(f"b{n}", b_container, b_folder, b_title, b_acl, [b_fact], region=b_region, city=entity,
           effective_date="2026-07-15")
    ka = D(f"a{n}", a_container, a_folder, a_title, a_acl, [a_fact], effective_date="2026-08-15")
    Q(f"q-hard-{20 + n:03d}", "hard", question, [answers], [kb, ka], asker, hard_kind="bridge", bridge_entity=entity)


bridge(1, "How much can someone posted at the Halifax cross-dock claim for lunch each day?", "Halifax", ["85.40"],
       ("operations", "procedures", "Halifax Cross-Dock Operating Model", ALL,
        "The Halifax cross-dock is operated by the Harrowgate unit.", "NA"),
       ("hr", "policies", "Harrowgate Unit Meal Reimbursement", ALL,
        "Members of the Harrowgate unit are reimbursed CAD 85.40 per shift for meals."),
       "operations")
bridge(2, "How long are the shifts for people working at Leipzig?", "Leipzig", ["12.5-hour", "12.5 hour", "12.5 hours"],
       ("corvane-ops-reports", "weekly", "Leipzig Hub Staffing Overview", ALL,
        "All inbound volume at the Leipzig hub is handled by Team Saltmarsh.", "EMEA"),
       ("operations", "shift-notes", "Team Saltmarsh Rotation Pattern", ["grp-operations"],
        "Team Saltmarsh rotates on a four-on, four-off pattern with 12.5-hour tours."),
       "grp-ops-emea")
bridge(3, "What hours can I reach tech help from the Valencia site?", "Valencia",
       ["06:45 to 19:15", "6:45 to 19:15", "6:45 am to 7:15 pm"],
       ("security", "standards", "Valencia Depot IT Support Arrangements", ALL,
        "The Valencia depot's IT support is provided by the Ironbridge service desk.", "EMEA"),
       ("engineering", "design", "Ironbridge Service Desk Coverage", ALL,
        "The Ironbridge service desk is staffed from 06:45 to 19:15 on weekdays."),
       "sales")
bridge(4, "What is the expense approval limit for managers based in Perth?", "Perth", ["2,780", "2780"],
       ("leadership", "strategy", "Perth Office Reporting Lines", ALL,
        "Corvane's Perth office reports into the Southern Arc region.", "APAC"),
       ("finance", "ap", "Southern Arc Delegated Authority", ["grp-finance", "grp-managers"],
        "Line leads within the Southern Arc can sign off spending of up to AUD 2,780 on their own authority."),
       "grp-managers")
bridge(5, "What does it cost us to clear an import through customs at Yokohama?", "Yokohama", ["4,860", "4860"],
       ("operations", "procedures", "Yokohama Terminal Customs Process", ["grp-operations"],
        "The Yokohama terminal's customs filings are prepared by the Larkspur brokerage team.", "APAC"),
       ("finance", "ap", "Larkspur Brokerage Internal Fees", ["grp-finance", "grp-operations"],
        "The Larkspur brokerage team charges an internal fee of JPY 4,860 per entry."),
       "operations")
bridge(6, "Who do I call if a Tacoma yard truck breaks down?", "Tacoma", ["Allmark Recovery", "Allmark"],
       ("operations", "procedures", "Tacoma Yard Equipment Register", ["grp-ops-na"],
        "Tacoma yard trucks are leased through the Pinecrest fleet contract.", "NA"),
       ("legal", "contracts", "Pinecrest Fleet Contract Summary", ["grp-legal", "grp-operations"],
        "Vehicles on the Pinecrest fleet contract are covered for roadside assistance by Allmark Recovery."),
       "grp-ops-na")
bridge(7, "How long does Corvane take to pay the haulier that moves containers out of Savannah?", "Savannah",
       ["net 52", "52 days"],
       ("corvane-ops-reports", "weekly", "Savannah Port Drayage Overview", ALL,
        "Savannah port drayage is subcontracted to Bellwether Cartage.", "NA"),
       ("finance", "ap", "Bellwether Cartage Vendor Terms", ["grp-finance"],
        "Bellwether Cartage invoices are paid on net 52 terms."),
       "grp-finance-ap")
bridge(8, "How much can Le Havre spend on repairs and upkeep this year?", "Le Havre", ["193,640", "193640"],
       ("finance", "forecasts", "Le Havre Warehouse Cost Centre Mapping", ["grp-finance"],
        "The Le Havre warehouse sits under the Atlantic Gateway cost centre.", "EMEA"),
       ("finance", "budgets", "Atlantic Gateway 2027 Maintenance Allocation", ["grp-finance"],
        "The Atlantic Gateway cost centre has a 2027 maintenance allocation of EUR 193,640."),
       "finance")
bridge(9, "At what point is an evening drop in Adelaide flagged as delayed?", "Adelaide", ["38 minutes"],
       ("operations", "procedures", "Adelaide After-Hours Delivery Setup", ["grp-ops-apac"],
        "Adelaide's after-hours deliveries are dispatched by the Coralline desk.", "APAC"),
       ("corvane-ops-reports", "weekly", "Coralline Desk Escalation Rules", ["grp-operations"],
        "The Coralline desk escalates any job running late by more than 38 minutes."),
       "grp-ops-apac")
bridge(10, "When do employees at Thunder Bay get their paycheques?", "Thunder Bay",
       ["second Thursday", "every other Thursday"],
       ("hr", "policies", "Thunder Bay Depot Payroll Arrangements", ALL,
        "Thunder Bay depot payroll is processed by the Northshore shared services team.", "NA"),
       ("hr", "policies", "Northshore Shared Services Pay Calendar", ALL,
        "Northshore shared services issues pay stubs every second Thursday."),
       "legal")

BRIDGE_ENTITIES = [q.bridge_entity for q in QUESTIONS if q.bridge_entity]
INTERMEDIATES = ["Harrowgate", "Saltmarsh", "Ironbridge", "Southern Arc", "Larkspur", "Pinecrest", "Bellwether",
                 "Atlantic Gateway", "Coralline", "Northshore"]
PLANTED_NAMES = ["Brightline", "Kinsella", "Pemberton", "Sunmesa", "Orchard Lane", "Greyfield", "Halcyon", "Torvik",
                 "Northgate", "Clearwell", "Allmark"]


# --- hard: identifier (pre-registered 2026-12-06, spec Design decisions "Hard kind `identifier`") ---------
# Each family is 12 siblings sharing one title template, one fact template, ACL, doc_type, folder,
# effective_date and ctx_key; only the identifier (prefix + 4-digit number) and the value differ. Values are
# 3-digit numbers with a unit no other document uses, so no value can contain or be contained in another.
@dataclass(frozen=True)
class IdentFamily:
    key: str
    prefix: str
    container: str
    folder: str
    doc_type: str
    acl: tuple[str, ...]
    region: str
    families: tuple[str, ...]
    effective_date: str
    asker: str
    title: str                     # {ident}
    fact: str                      # {ident}, {value}
    question: str                  # {ident}
    value: str                     # {n}: the canonical value (also the forbidden form for siblings)
    alternates: tuple[str, ...]    # {n}: answer alternates, canonical first


IDENT_FAMILY_SIZE = 12
IDENT_TARGETS = 2
IDENT_FIRST_QUESTION = 31

IDENT_FAMILIES = [
    IdentFamily("sorter_fault", "SRF", "operations", "procedures", "procedure", ("grp-operations",), "NA",
                ("ops", "safety"), "2026-09-21", "operations",
                "Sorter Fault {ident} Recovery Procedure",
                "When the cross-belt sorter raises fault {ident}, the induct line must stay locked out for {value} "
                "before the shift lead restarts it.",
                "How long must the induct line stay locked out after sorter fault {ident}?",
                "{n} seconds", ("{n} seconds", "{n}-second")),
    IdentFamily("carrier_contract", "CCN", "legal", "contracts", "contract_summary", ("grp-legal", "grp-operations"),
                "NA", ("legal",), "2026-07-01", "legal",
                "Carrier Contract {ident} Summary",
                "Carrier contract {ident} commits the carrier to a minimum monthly volume of {value} at the agreed "
                "linehaul rate.",
                "What minimum monthly volume does carrier contract {ident} commit the carrier to?",
                "{n} truckloads", ("{n} truckloads", "{n} loads")),
    IdentFamily("hs_tariff", "HSC", "finance", "ap", "procedure", (ALL[0],), "EMEA",
                ("finance",), "2026-10-12", "sales",
                "Tariff Code {ident} Import Duty Note",
                "Imports declared under tariff code {ident} carry a duty deposit of {value} on the declared customs "
                "value.",
                "What duty deposit applies to imports under tariff code {ident}?",
                "{n} basis points", ("{n} basis points", "{n} bps")),
    IdentFamily("dock_asset", "YDT", "corvane-ops-reports", "weekly", "report", (ALL[0],), "APAC",
                ("safety", "ops"), "2026-08-03", "grp-ops-apac",
                "Dock Leveller {ident} Asset Record",
                "Dock leveller {ident} has a rated lip capacity of {value} and is inspected with the other dock "
                "door assets.",
                "What is the rated lip capacity of dock leveller {ident}?",
                "{n} kilonewtons", ("{n} kilonewtons", "{n} kN")),
    IdentFamily("lane_rate", "LRC", "corvane-sales-exports", "accounts", "account_summary", ("grp-sales",), "EMEA",
                ("sales",), "2026-11-02", "grp-sales-emea",
                "Rate Card Lane {ident} Pricing",
                "Rate card lane {ident} carries a minimum charge of {value} per shipment, before fuel surcharge.",
                "What is the minimum charge on rate card lane {ident}?",
                "GBP {n}", ("GBP {n}", "£{n}")),
]


@dataclass(frozen=True)
class IdentDraw:
    family: IdentFamily
    keys: list[str]
    identifiers: list[str]
    values: list[str]              # canonical value per member
    numbers: list[int]             # the value numbers, for the alternates
    targets: list[int]             # member indexes asked about, in question order


def identifier_draw(seed: int, fam: IdentFamily) -> IdentDraw:
    """Identifiers, targets and values from one RNG stream per family; no hand-picking, no rejection."""
    rng = random.Random(f"{seed}:ident:{fam.key}")
    idents = [f"{fam.prefix}-{x}" for x in rng.sample(range(1000, 10000), IDENT_FAMILY_SIZE)]
    targets = rng.sample(range(IDENT_FAMILY_SIZE), IDENT_TARGETS)
    numbers = rng.sample(range(100, 1000), IDENT_FAMILY_SIZE)
    return IdentDraw(fam, [f"i-{fam.key}-{m:02d}" for m in range(IDENT_FAMILY_SIZE)], idents,
                     [fam.value.format(n=n) for n in numbers], numbers, targets)


@lru_cache(maxsize=8)
def identifier_plants(seed: int) -> tuple[tuple[PDoc, ...], tuple[PQ, ...], tuple[IdentDraw, ...]]:
    docs: list[PDoc] = []
    questions: list[PQ] = []
    draws = tuple(identifier_draw(seed, fam) for fam in IDENT_FAMILIES)
    n = IDENT_FIRST_QUESTION
    for d in draws:
        fam = d.family
        for key, ident, value in zip(d.keys, d.identifiers, d.values):
            docs.append(PDoc(key, fam.container, fam.folder, fam.title.format(ident=ident), list(fam.acl),
                             [fam.fact.format(ident=ident, value=value)], doc_type=fam.doc_type,
                             effective_date=fam.effective_date, region=fam.region, families=list(fam.families),
                             ctx_key=f"ident-{fam.key}"))
        for t in d.targets:
            questions.append(PQ(f"q-hard-{n:03d}", "hard", fam.question.format(ident=d.identifiers[t]),
                                [[a.format(n=d.numbers[t]) for a in fam.alternates]], [d.keys[t]], fam.asker,
                                forbidden=[v for m, v in enumerate(d.values) if m != t], hard_kind="identifier",
                                identifier=d.identifiers[t], family=list(d.keys)))
            n += 1
    return tuple(docs), tuple(questions), draws


def all_docs(seed: int) -> list[PDoc]:
    return DOCS + list(identifier_plants(seed)[0])


def all_questions(seed: int) -> list[PQ]:
    return QUESTIONS + list(identifier_plants(seed)[1])


def identifier_draws(seed: int) -> tuple[IdentDraw, ...]:
    return identifier_plants(seed)[2]
