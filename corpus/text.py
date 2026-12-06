"""Believable Corvane Logistics prose: slot pools, sentence banks per topic family, document kinds per container.

Filler numbers are always "round" (money in multiples of 5,000, percentages from a fixed set, minutes and hours
from fixed sets) and filler periods are 2024-2025, so planted values (non-round, 2026-2027) never collide.
Planted entities (bridge cities, intermediate units, customers with planted facts) are absent from these pools.
"""

from __future__ import annotations

import random
import re

CITIES = {
    "NA": ["Calgary", "Edmonton", "Winnipeg", "Regina", "Moncton", "Toronto", "Montreal", "Hamilton", "Chicago",
           "Memphis", "Columbus", "Dallas", "Denver", "Seattle", "Atlanta", "Kansas City"],
    "EMEA": ["Rotterdam", "Antwerp", "Hamburg", "Felixstowe", "Lyon", "Milan", "Gdansk", "Dublin", "Bilbao",
             "Gothenburg"],
    "APAC": ["Singapore", "Melbourne", "Brisbane", "Auckland", "Osaka", "Busan", "Kaohsiung", "Penang"],
}
ALL_CITIES = [c for cs in CITIES.values() for c in cs]
REGION_NAME = {"NA": "North America", "EMEA": "EMEA", "APAC": "APAC"}
CURRENCY = {"NA": "CAD", "EMEA": "EUR", "APAC": "SGD"}
FACILITIES = ["depot", "cross-dock", "distribution centre", "cold store", "terminal", "yard"]
PROJECTS = ["Kestrel", "Tidewater", "Lodestar", "Meridian", "Halyard", "Bluefin", "Osprey", "Granite", "Cobalt",
            "Larch", "Marlin", "Pewter", "Sable", "Juniper"]
CUSTOMERS = ["Northwind Grocers", "Alder Outdoor", "Maplecrest Foods", "Ridgeback Tools", "Lumen Home",
             "Saltire Beverages", "Copperfield Paper", "Vantage Medical Supply", "Bramble and Finch",
             "Oakhurst Furniture", "Silverline Electronics", "Harborview Seafood", "Tallgrass Organics",
             "Quarry Hill Building Supply", "Everton Appliances", "Fernway Pet Supplies"]
CARRIERS = ["Northline Freight", "Bayside Transport", "Redwood Haulage", "Crestway Logistics", "Ironhorse Carriers",
            "Summit Linehaul", "Bluegate Trucking"]
SYSTEMS = ["YardView", "the WMS", "Routewise", "the TMS", "DockSched", "the EDI gateway", "LabelHub",
           "the billing engine", "FleetTrack", "the claims portal"]
TEAMS = ["Linehaul", "Inbound", "Outbound", "Returns", "Yard", "Inventory Control", "Customer Care", "Dispatch"]
LINES = ["fuel", "contract labour", "telematics licence", "racking upgrade", "driver training", "dock door repair",
         "pallet purchase", "IT hardware", "consulting", "travel", "trailer rental", "insurance"]
SEGMENTS = ["cold chain", "retail replenishment", "e-commerce returns", "industrial", "pharma distribution",
            "automotive parts"]
DRIVERS = ["higher diesel prices", "overtime during peak", "a delayed vendor invoice", "extra trailer rentals",
           "currency movements", "lower inbound volume", "a one-off insurance adjustment"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
QUARTERS = [f"Q{q} {y}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
YEARS = ["2024", "2025"]
FIRST = ["Alicia", "Brandon", "Celine", "Dario", "Elif", "Gareth", "Helena", "Ibrahim", "Joanna", "Kenji", "Lucia",
         "Marcus", "Nora", "Oscar", "Paula", "Rohan", "Sabine", "Tomas", "Valerie", "Wesley"]
LAST = ["Arden", "Bishop", "Conway", "Duarte", "Ellison", "Ferreira", "Garland", "Hughes", "Ivanova", "Kaur",
        "Laurent", "Mercer", "Nilsen", "Ortega", "Prescott", "Reyes", "Stanton", "Tremblay", "Vance", "Wilder"]

HR_TOPICS = ["Vacation", "Shift Swap", "Flexible Hours", "Parental Leave", "Bereavement Leave", "Training Records",
             "Code of Conduct", "Overtime Allocation", "Performance Check-in", "Internal Mobility"]
LEGAL_TOPICS = ["Records Retention", "Contract Approval", "Gifts and Hospitality", "Anti-Bribery", "Data Protection",
                "Litigation Hold"]
SEC_TOPICS = ["Acceptable Use", "Access Control", "Mobile Device", "Visitor Management", "Incident Response",
              "Vendor Security"]
OPS_TOPICS = ["Inbound Receiving", "Trailer Check-in", "Cycle Count", "Returns Handling", "Hazardous Goods Storage",
              "Cross-dock Flow", "Yard Management", "Damaged Freight"]
AP_TOPICS = ["Invoice Matching", "Payment Runs", "Vendor Onboarding", "Expense Claims"]
RB_TOPICS = ["Restart", "Failover", "Queue Backlog", "Certificate Rotation", "Deploy Rollback"]

PCT = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
MINUTES = [5, 10, 15, 20, 30, 45, 60, 90]
HOURS = [2, 4, 6, 8, 12, 24, 48, 72]


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _title(s: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in s.split())


def new_ctx(rng: random.Random, region: str | None = None) -> dict:
    """Per-document entities so a document stays about one depot, project, customer and region."""
    region = region or rng.choice(["NA", "NA", "EMEA", "APAC"])
    return {
        "region_code": region,
        "region": REGION_NAME[region],
        "city": rng.choice(CITIES[region]),
        "facility": rng.choice(FACILITIES),
        "project": rng.choice(PROJECTS),
        "customer": rng.choice(CUSTOMERS),
        "carrier": rng.choice(CARRIERS),
        "system": rng.choice(SYSTEMS),
        "team": rng.choice(TEAMS),
        "line": rng.choice(LINES),
        "segment": rng.choice(SEGMENTS),
        "quarter": rng.choice(QUARTERS),
        "month": rng.choice(MONTHS),
        "year": rng.choice(YEARS),
        "currency": CURRENCY[region],
    }


def _slot(name: str, rng: random.Random, ctx: dict) -> str:
    if name in ctx and not name.endswith("2"):
        value = ctx[name]
        return value
    if name == "city2":
        return rng.choice([c for c in ALL_CITIES if c != ctx.get("city")])
    if name == "money":
        return f"{ctx.get('currency', 'CAD')} {rng.randint(2, 198) * 5000:,}"
    if name == "pct":
        return f"{rng.choice(PCT)} percent"
    if name == "pct2":
        return f"{rng.randint(80, 99)} percent"
    if name == "minutes":
        return str(rng.choice(MINUTES))
    if name == "hours":
        return str(rng.choice(HOURS))
    if name == "n":
        return str(rng.randint(2, 12))
    if name == "count":
        return f"{rng.randint(2, 99) * 100:,}"
    if name == "weekday":
        return rng.choice(WEEKDAYS)
    if name in ("person", "person2", "person3"):
        return _person(rng)
    if name == "customer2":
        return rng.choice([c for c in CUSTOMERS if c != ctx.get("customer")])
    if name == "project2":
        return rng.choice([p for p in PROJECTS if p != ctx.get("project")])
    if name == "system2":
        return rng.choice([s for s in SYSTEMS if s != ctx.get("system")])
    if name == "driver":
        return rng.choice(DRIVERS)
    if name == "facility_title":
        return _title(ctx["facility"])
    if name == "system_title":
        s = ctx["system"]
        return s[4:] if s.startswith("the ") else s
    if name == "line_title":
        return _title(ctx["line"])
    if name == "segment_title":
        return _title(ctx["segment"])
    if name == "hrtopic":
        return rng.choice(HR_TOPICS)
    if name == "legaltopic":
        return rng.choice(LEGAL_TOPICS)
    if name == "sectopic":
        return rng.choice(SEC_TOPICS)
    if name == "opstopic":
        return rng.choice(OPS_TOPICS)
    if name == "aptopic":
        return rng.choice(AP_TOPICS)
    if name == "rbtopic":
        return rng.choice(RB_TOPICS)
    if name == "dept_name":
        return ctx.get("dept_name", "Operations")
    raise KeyError(name)


_SLOT = re.compile(r"\{(\w+)\}")


def fill(template: str, rng: random.Random, ctx: dict) -> str:
    text = _SLOT.sub(lambda m: _slot(m.group(1), rng, ctx), template)
    return text[:1].upper() + text[1:]


FAMILIES: dict[str, list[str]] = {
    "ops": [
        "At the {city} {facility}, inbound trailers are checked in at the gate and assigned a door within {minutes} minutes of arrival.",
        "Dock supervisors at {city} confirm seal numbers against the bill of lading before any trailer is opened.",
        "Pallets that arrive damaged are photographed, tagged red and moved to the quarantine bay pending a claim decision.",
        "Forklift operators complete a pre-shift inspection checklist and log it in {system} before the first lift.",
        "The {city} yard runs {n} shunter tractors on the day shift and fewer overnight.",
        "Cycle counts in the {city} {facility} cover every pick face at least once every {n} weeks.",
        "Cross-dock freight should not dwell longer than {hours} hours; anything older is escalated to the shift lead.",
        "Temperature-controlled loads are checked at receipt and the reading is recorded on the receiving screen.",
        "Drivers wait in the lounge while the load is worked and do not enter the dock floor without a hi-vis vest.",
        "Returns are consolidated on {weekday} and shipped back to the {city2} hub on the next linehaul.",
        "The night shift handover at {city} includes a {minutes}-minute walk of the dock with the incoming lead.",
        "Hazardous goods are segregated by class and stored in the caged area near door {n}.",
        "The {team} team owns slotting changes and publishes the revised pick map every {weekday}.",
        "Short-shipped orders are flagged in {system} so customer care can warn the consignee before the truck arrives.",
        "Warehouse associates scan every pallet label at putaway; unlabelled pallets go to the exceptions lane.",
        "Linehaul departures from {city} to {city2} are planned the afternoon before and confirmed with {carrier}.",
        "When volume spikes, the {facility} manager can borrow associates from the {city2} site for up to {n} days.",
        "Trailer doors are inspected for gaps and broken seals before a load of food-grade freight is accepted.",
        "Workers on the {team} team rotate between picking and loading to spread the physical load across the week.",
        "Any discrepancy between the advance ship notice and the physical count is raised with the supplier the same day.",
    ],
    "safety": [
        "Every near miss at the {city} {facility} must be reported in {system} before the end of the shift.",
        "The site safety committee reviews incident trends every {weekday} and publishes actions within {n} days.",
        "Pedestrian walkways are repainted each spring and checked monthly by the {facility} manager.",
        "Lone working is not permitted in the freezer chamber; a second person must stay within radio range.",
        "Racking is inspected by an external engineer and any damaged upright is unloaded immediately.",
        "PPE requirements include safety boots, hi-vis vests and cut-resistant gloves in the picking aisles.",
        "The {city} site recorded {n} lost-time injuries over the last rolling year.",
        "Fire exits and extinguisher stations must stay clear of pallets at all times.",
        "Workers who feel unwell during a heat event may stop work and take a cooling break without penalty.",
        "Battery charging areas are ventilated and marked as no-smoking zones.",
        "Toolbox talks run at the start of each shift and cover one hazard topic per week.",
    ],
    "hr_policy": [
        "Employees accrue vacation from their first day and may carry over up to {n} days into the next year.",
        "Shift swaps must be agreed by both employees and approved by the shift lead at least {hours} hours ahead.",
        "New hires complete a {n}-day induction covering safety, systems and the code of conduct.",
        "Managers hold a check-in with each direct report at least once every {n} weeks.",
        "Overtime is offered by seniority within each depot and recorded in the scheduling tool.",
        "The parental leave top-up applies to all permanent employees after {n} months of service.",
        "Requests for flexible hours go to the line manager and HR People Partner for review within {n} working days.",
        "Exit interviews are offered to every leaver and summarised quarterly for the leadership team.",
        "Training records are kept for the length of employment plus {n} years.",
        "Bereavement leave of up to {n} days is available without documentation.",
        "Internal transfers are advertised on the jobs board for {n} days before roles are posted externally.",
        "Holiday requests during peak season are capped per team so the {city} {facility} stays staffed.",
        "Questions about pension enrolment go to the HR People team rather than to payroll.",
        "Employees can view their pay slips and tax forms in the self-service portal.",
        "Workers on rotating schedules receive their rota at least {n} days before it starts.",
        "Managers must document any change to a worker's contracted hours and share it with HR.",
    ],
    "comp": [
        "Pay bands are reviewed annually against the {region} logistics market survey.",
        "Merit increases for the {quarter} cycle were funded from a pool of {pct} of base payroll.",
        "Promotions outside the normal cycle need sign-off from the department head and the compensation team.",
        "Offers above the midpoint of the band require a written justification from the hiring manager.",
        "Compensation data is shared only with the compensation team and the relevant department head.",
        "The {region} market survey showed warehouse wages rising faster than office roles.",
        "Retention adjustments were approved for {n} hard-to-fill roles in the {city} {facility}.",
    ],
    "finance": [
        "The {quarter} {line} budget for Project {project} is set at {money}, with {pct} held back as contingency.",
        "Actual spend on {line} came in at {money} against plan, driven by {driver}.",
        "Capital requests are reviewed by FP&A before they reach the CFO.",
        "Accounts payable runs a payment batch every {weekday}; invoices received after noon roll to the next batch.",
        "Vendor invoices must match a purchase order and a goods receipt before payment is released.",
        "Fuel surcharge recoveries offset roughly {pct} of the diesel cost increase in {quarter}.",
        "The {region} region recorded revenue of {money} in {quarter}, a change of {pct} versus the prior year.",
        "Accruals for unbilled linehaul are booked on the last working day of the month.",
        "FP&A refreshed the rolling forecast in {month} once the {region} volumes were confirmed.",
        "Corporate cards may not be used for fuel; drivers use the fleet card issued through {carrier}.",
        "Project {project2} spent {money} on {line} in {quarter}, slightly under its allocation.",
        "Budget owners receive a variance report on the fifth working day of each month.",
        "Duplicate invoices are caught by the matching rules in the billing engine and returned to the vendor.",
        "Cost centre owners must explain any variance above {pct} in the monthly review.",
    ],
    "sales": [
        "{customer} ships roughly {count} pallets a month through the {city} {facility}.",
        "Quarterly business reviews with {customer} cover on-time performance, claims and volume outlook.",
        "The {region} sales team closed {quarter} with bookings of {money}.",
        "Discounts beyond {pct} need approval from the regional sales director.",
        "Pipeline for {quarter} included {n} late-stage opportunities in the {segment} segment.",
        "{customer} raised {n} service complaints in {quarter}, mostly about missed delivery windows.",
        "Account managers update the CRM within {n} working days of every customer meeting.",
        "{customer2} asked for a proposal covering {segment} volume out of {city2}.",
        "The account team is preparing a rate review for {customer} ahead of the next peak season.",
        "Win rates in the {segment} segment improved after the team added dedicated solutions consultants.",
        "{customer} wants weekly visibility of dwell time and has asked for a shared dashboard.",
        "The {region} team will focus on expanding existing accounts rather than chasing new logos.",
    ],
    "eng": [
        "The {system} service runs on {n} nodes behind the internal load balancer.",
        "If the {system} queue depth exceeds {count} messages, page the on-call engineer.",
        "Deployments to production happen on {weekday} mornings after the change advisory review.",
        "Restart the {system} worker pool with the standard playbook; do not clear the queue manually.",
        "Application logs are retained for {n} days in hot storage and archived afterwards.",
        "The handheld app syncs with {system} every {minutes} minutes when the device is on Wi-Fi.",
        "Rollbacks use the previous container image tag and must be noted in the incident channel.",
        "Database backups run nightly and are restored to a test environment every {n} weeks.",
        "The EDI gateway accepts 204, 214 and 990 messages from carrier partners.",
        "Alert thresholds for {system} were tuned after the {month} capacity review.",
        "Project {project} depends on a stable integration between {system} and {system2}.",
        "Feature flags let the team enable new label formats one depot at a time.",
        "Schema changes must be backward compatible for at least one release.",
        "The data team loads shipment events into the warehouse every {minutes} minutes for reporting.",
        "Load tests simulate {count} scans a minute before each peak season.",
    ],
    "legal": [
        "The master services agreement with {customer} runs for {n} years with automatic renewal.",
        "Liability for cargo loss is limited to the declared value unless the customer buys extra cover.",
        "Either party may terminate for convenience with {n} days written notice.",
        "Insurance certificates must be renewed annually and filed with Legal.",
        "Subcontracting to other carriers requires prior written consent from {customer}.",
        "Disputes are referred first to senior management and then to arbitration in {city}.",
        "Data processing terms follow the standard Corvane schedule unless the customer supplies its own.",
        "The agreement with {carrier} includes a non-solicitation clause covering drivers and dispatchers.",
        "Contract changes are recorded in a signed amendment; email agreements are not binding.",
        "Legal keeps executed contracts in the contract repository with a review date set {n} months before expiry.",
        "Force majeure covers port closures, severe weather and government action.",
    ],
    "security": [
        "Badge access to the {city} {facility} server room is limited to IT administrators and security.",
        "Phishing simulations run every {n} weeks and click rates are reported to the security committee.",
        "Lost or stolen devices must be reported to the service desk within {hours} hours.",
        "Visitors sign in at reception, wear a visitor badge and are escorted at all times.",
        "CCTV coverage at depots is reviewed after every incident and blind spots are logged.",
        "Privileged accounts are reviewed every quarter by the system owner.",
        "Multi-factor authentication is required for remote access to {system}.",
        "Security incidents are triaged within {minutes} minutes and severity is assigned by the on-call analyst.",
        "Shared accounts on warehouse terminals are being replaced with individual logins.",
        "Vendors connecting to {system} must sign the remote access agreement first.",
        "USB storage is blocked on finance and HR laptops.",
    ],
    "leadership": [
        "The leadership team agreed to prioritise network density in {region} over new geographies.",
        "Project {project} remains on track, subject to the vendor's integration work.",
        "Board materials for the {quarter} meeting were due to the Chief of Staff {n} days before the session.",
        "Headcount growth is limited to roles that directly support new customer volume.",
        "The {city} lease renewal will be discussed at the next offsite.",
        "Margins in {region} improved by {pct} after the lane rationalisation.",
        "We will revisit the warehouse automation business case once Project {project} reports results.",
        "Customer concentration remains a risk; the top ten accounts make up a large share of revenue.",
        "The executive team reviews safety metrics before financial metrics at every monthly meeting.",
        "Expansion in {region} depends on securing a second {facility} near {city}.",
    ],
    "opsreport": [
        "On-time departure at the {city} {facility} was {pct2} for the week, against a target of 95 percent.",
        "Trailer utilisation averaged {pct2} across the {region} network.",
        "{count} pallets were received and {count} were shipped during the reporting period.",
        "Dwell time on cross-dock freight averaged {hours} hours.",
        "Claims filed this period totalled {n}, with damage the leading cause.",
        "Labour hours ran {pct} over plan because of the {month} volume surge.",
        "Two doors at {city} were out of service for repairs during the week.",
        "Pick accuracy held at {pct2}, with most errors on mixed-SKU pallets.",
        "The {team} team cleared the backlog of unreceived trailers by {weekday}.",
        "Inbound volume from {customer} was higher than forecast.",
    ],
    "meeting": [
        "Attendees: {person}, {person2}, {person3}.",
        "Action: {person} to circulate the revised plan by {weekday}.",
        "The group discussed staffing for peak season and agreed to revisit in {n} weeks.",
        "Open item: confirm whether the {city} team can absorb the extra volume.",
        "Next meeting is scheduled for the first {weekday} of {month}.",
        "Decision: the pilot continues for another {n} weeks before a go or no-go call.",
        "{person} gave an update on Project {project} and flagged a dependency on {system}.",
        "Risks raised: vendor delays, holiday cover and the {month} volume forecast.",
    ],
    "generic": [
        "Questions about this document go to the owning team's shared mailbox.",
        "This document is reviewed at least once a year or sooner if regulations change.",
        "Related procedures are linked from the team site home page.",
        "Exceptions must be approved in writing by the document owner.",
        "Local teams may add site-specific steps but may not remove any of the steps above.",
        "The previous version of this page is archived and kept for audit purposes.",
    ],
}

# container -> (source, doc id prefix, owning department, subgroups, kinds)
# kind: (folder, doc_type, title templates, sentence families, weight)
CONTAINERS: dict[str, dict] = {
    "hr": {"source": "sharepoint", "prefix": "HR", "dept": "hr", "subgroups": ["grp-hr-comp", "grp-hr-people"], "kinds": [
        ("policies", "policy", ["{hrtopic} Policy", "{hrtopic} Policy - {region}", "{hrtopic} Guidelines"], ["hr_policy", "generic"], 4),
        ("onboarding", "procedure", ["Onboarding Checklist - {city} {facility_title}", "New Starter Guide - {city}"], ["hr_policy", "safety", "generic"], 2),
        ("compensation", "memo", ["{quarter} Compensation Review Notes", "Pay Band Review - {region} {year}"], ["comp", "hr_policy"], 2),
        ("meeting-notes", "meeting_notes", ["People Team Meeting - {month} {year}"], ["meeting", "hr_policy"], 2)]},
    "finance": {"source": "sharepoint", "prefix": "FIN", "dept": "finance", "subgroups": ["grp-finance-ap", "grp-finance-fpa"], "kinds": [
        ("budgets", "budget_memo", ["Project {project} {line_title} Budget - {quarter}", "{region} {line_title} Spend Review - {quarter}"], ["finance"], 4),
        ("ap", "procedure", ["Accounts Payable Procedure - {aptopic}"], ["finance", "generic"], 2),
        ("forecasts", "report", ["{region} Rolling Forecast - {quarter}"], ["finance", "leadership"], 2),
        ("meeting-notes", "meeting_notes", ["Finance Ops Sync - {month} {year}"], ["meeting", "finance"], 1)]},
    "sales": {"source": "sharepoint", "prefix": "SAL", "dept": "sales", "subgroups": ["grp-sales-na", "grp-sales-emea", "grp-sales-apac"], "kinds": [
        ("accounts", "account_summary", ["{customer} Account Summary - {quarter}", "{customer} Quarterly Business Review - {quarter}"], ["sales"], 4),
        ("plans", "memo", ["{region} Sales Plan - {quarter}"], ["sales", "finance"], 2),
        ("proposals", "proposal", ["Proposal: {customer} {segment_title} Programme"], ["sales", "ops"], 2),
        ("meeting-notes", "meeting_notes", ["{region} Pipeline Review - {month} {year}"], ["meeting", "sales"], 1)]},
    "engineering": {"source": "sharepoint", "prefix": "ENG", "dept": "engineering", "subgroups": ["grp-eng-platform", "grp-eng-data"], "kinds": [
        ("design", "design_doc", ["{system_title} Design Notes", "{system_title} Capacity Plan - {quarter}"], ["eng"], 3),
        ("project-briefs", "project_brief", ["Project {project} Brief - {system_title} Integration"], ["eng", "leadership"], 2),
        ("postmortems", "incident_report", ["Postmortem: {system_title} Degradation - {month} {year}"], ["eng", "security"], 2),
        ("meeting-notes", "meeting_notes", ["Platform Standup Notes - {month} {year}"], ["meeting", "eng"], 1)]},
    "legal": {"source": "sharepoint", "prefix": "LEG", "dept": "legal", "subgroups": ["grp-legal-contracts"], "kinds": [
        ("contracts", "contract_summary", ["{customer} Master Services Agreement Summary", "{carrier} Subcontractor Agreement Summary"], ["legal"], 4),
        ("policies", "policy", ["{legaltopic} Policy"], ["legal", "generic"], 2),
        ("claims", "memo", ["Cargo Claim Review - {customer} - {month} {year}"], ["legal", "ops"], 2)]},
    "operations": {"source": "sharepoint", "prefix": "OPS", "dept": "operations", "subgroups": ["grp-ops-na", "grp-ops-emea", "grp-ops-apac"], "kinds": [
        ("procedures", "procedure", ["{city} {facility_title} {opstopic} Procedure", "{opstopic} Procedure - {city}"], ["ops", "safety"], 5),
        ("safety", "policy", ["{city} {facility_title} Safety Bulletin - {month} {year}"], ["safety", "ops"], 2),
        ("shift-notes", "meeting_notes", ["{city} Shift Handover Notes - {month} {year}"], ["meeting", "ops"], 2),
        ("projects", "project_brief", ["Project {project} - {city} Rollout Brief"], ["ops", "leadership"], 1)]},
    "leadership": {"source": "sharepoint", "prefix": "LDR", "dept": "leadership", "subgroups": [], "kinds": [
        ("strategy", "memo", ["{region} Network Strategy - {quarter}", "Leadership Offsite Notes - {month} {year}"], ["leadership", "finance"], 3),
        ("board", "report", ["Board Pack Summary - {quarter}"], ["leadership", "finance"], 2),
        ("meeting-notes", "meeting_notes", ["Leadership Team Meeting - {month} {year}"], ["meeting", "leadership"], 2)]},
    "security": {"source": "sharepoint", "prefix": "SEC", "dept": "security", "subgroups": ["grp-security-incident"], "kinds": [
        ("standards", "policy", ["{sectopic} Standard", "{sectopic} Standard - {region}"], ["security", "generic"], 3),
        ("incidents", "incident_report", ["Security Incident Report - {city} {facility_title} - {month} {year}"], ["security", "eng"], 2),
        ("audits", "report", ["Access Review - {system_title} - {quarter}"], ["security"], 2)]},
    "corvane-ops-reports": {"source": "gcs", "prefix": "OPR", "dept": "operations", "subgroups": ["grp-ops-na", "grp-ops-emea", "grp-ops-apac"], "kinds": [
        ("weekly", "report", ["{city} {facility_title} Weekly Operations Report - {month} {year}"], ["opsreport", "ops"], 4),
        ("scorecards", "report", ["{region} Depot Scorecard - {quarter}"], ["opsreport"], 2),
        ("claims", "report", ["{city} Claims Log Summary - {month} {year}"], ["opsreport", "legal"], 1)]},
    "corvane-eng-runbooks": {"source": "gcs", "prefix": "RUN", "dept": "engineering", "subgroups": ["grp-eng-platform", "grp-eng-data", "grp-eng-oncall"], "kinds": [
        ("runbooks", "runbook", ["Runbook: {system_title} {rbtopic}"], ["eng"], 4),
        ("oncall", "runbook", ["On-call Guide: {system_title}"], ["eng", "security"], 2)]},
    "corvane-sales-exports": {"source": "gcs", "prefix": "SXP", "dept": "sales", "subgroups": ["grp-sales-na", "grp-sales-emea", "grp-sales-apac"], "kinds": [
        ("accounts", "account_summary", ["{customer} Account Export - {quarter}"], ["sales", "opsreport"], 3),
        ("pipeline", "report", ["{region} Pipeline Export - {quarter}"], ["sales"], 2)]},
}

# Filler container schedule: per 52 documents, 34 SharePoint and 18 GCS.
SCHEDULE_COUNTS = {
    "hr": 4, "finance": 5, "sales": 4, "engineering": 5, "legal": 3, "operations": 6, "leadership": 2, "security": 5,
    "corvane-ops-reports": 8, "corvane-eng-runbooks": 6, "corvane-sales-exports": 4,
}


def schedule() -> list[str]:
    slots = [c for c, n in SCHEDULE_COUNTS.items() for _ in range(n)]
    random.Random("corvane-schedule").shuffle(slots)
    return slots


def sentence(rng: random.Random, families: list[str], ctx: dict) -> str:
    """A filled sentence whose template has not been used in this document yet ("" when exhausted)."""
    used = ctx.setdefault("_used", set())
    family = families[0] if rng.random() < 0.6 else rng.choice(families)
    pool = [t for t in FAMILIES[family] if t not in used]
    if not pool:
        pool = [t for f in families for t in FAMILIES[f] if t not in used]
        if not pool:
            return ""
    template = rng.choice(pool)
    used.add(template)
    return fill(template, rng, ctx)


def paragraph(rng: random.Random, families: list[str], ctx: dict, banned: set[str] | None = None,
              n_sentences: int | None = None) -> str:
    """3-6 sentences; with `banned` stems, sentences sharing any of them are skipped."""
    from corpus.lexical import content_stems

    want = n_sentences or rng.randint(3, 6)
    out: list[str] = []
    tries = 0
    while len(out) < want and tries < want * 40:
        tries += 1
        s = sentence(rng, families, ctx)
        if not s:
            break
        if s.startswith("Attendees:"):
            continue
        if banned and content_stems(s) & banned:
            continue
        out.append(s)
    return " ".join(out)


def paragraphs(rng: random.Random, families: list[str], ctx: dict, min_words: int,
               banned: set[str] | None = None) -> list[str]:
    paras: list[str] = []
    words = 0
    while words < min_words:
        p = paragraph(rng, families, ctx, banned)
        if not p:
            break
        paras.append(p)
        words += len(p.split())
    return paras


def filler_doc(rng: random.Random, container: str) -> dict:
    """One filler document: title, folder, doc_type, region and body paragraphs (no heading, no canary)."""
    spec = CONTAINERS[container]
    kinds = spec["kinds"]
    folder, doc_type, titles, families, _ = rng.choices(kinds, weights=[k[4] for k in kinds])[0]
    ctx = new_ctx(rng)
    title = fill(rng.choice(titles), rng, ctx)
    paras: list[str] = []
    if doc_type == "meeting_notes":
        paras.append(fill("Attendees: {person}, {person2}, {person3}.", rng, ctx))
    paras += paragraphs(rng, families + ["generic"], ctx, rng.randint(130, 480))
    return {"title": title, "folder": folder, "doc_type": doc_type, "region": ctx["region_code"], "paragraphs": paras}
