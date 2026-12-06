"""Corvane Logistics people and groups (spec §4 Directory), plus nested-group resolution helpers."""

from __future__ import annotations

import random

REGIONS = ["NA", "EMEA", "APAC"]

DEPT_SIZES = [
    ("leadership", 8), ("operations", 72), ("finance", 30), ("hr", 18),
    ("sales", 45), ("engineering", 40), ("legal", 12), ("security", 15),
]
DEPT_GROUP = {d: f"grp-{d}" for d, _ in DEPT_SIZES}

PROJECTS = ["kestrel", "tidewater", "lodestar", "meridian", "halyard", "bluefin"]

FIRST = [
    "Amara", "Bennett", "Chloe", "Dmitri", "Elena", "Farid", "Grace", "Hiro", "Isla", "Jonah", "Keira", "Luca",
    "Maya", "Nikhil", "Olivia", "Pavel", "Quinn", "Rosa", "Samir", "Tessa", "Uma", "Victor", "Wren", "Xavier",
    "Yara", "Zane", "Aisha", "Bruno", "Carmen", "Declan", "Esther", "Felix", "Gemma", "Hamza", "Ines", "Jasper",
    "Kofi", "Lena", "Mateo", "Nadia", "Omar", "Priya", "Rafael", "Sofia", "Tariq", "Ursula", "Viktor", "Willa",
    "Yusuf", "Zoe", "Anders", "Bianca", "Callum", "Daria", "Emeka", "Freya", "Gideon", "Hana", "Ivo", "Juno",
]
LAST = [
    "Abernathy", "Bakshi", "Castellano", "Delacroix", "Eriksen", "Fairweather", "Gallagher", "Hollis", "Iwasaki",
    "Jankowski", "Kowalczyk", "Lindqvist", "Mbeki", "Nakamura", "Okafor", "Pellegrini", "Quintero", "Rasmussen",
    "Sorensen", "Thibodeau", "Underhill", "Valdivia", "Whitlock", "Yilmaz", "Zielinski", "Ashdown", "Brennan",
    "Chaudhry", "Dunmore", "Ekwueme", "Fontaine", "Gutierrez", "Halvorsen", "Ibarra", "Jovanovic", "Kerrigan",
    "Lachance", "Moreau", "Novak", "Oyelaran", "Petrov", "Rahimi", "Santoro", "Tanaka", "Vasquez", "Wexler",
    "Achterberg", "Bouchard", "Cardenas", "Doherty", "Esposito", "Fitzgerald", "Grieve", "Haddad", "Ingram",
    "Kaczmarek", "Lefebvre", "Mancini", "Nordin", "Ostrowski",
]

HEAD_TITLE = {
    "leadership": "Chief Executive Officer", "operations": "VP Operations", "finance": "Chief Financial Officer",
    "hr": "Head of People", "sales": "VP Sales", "engineering": "VP Engineering", "legal": "General Counsel",
    "security": "Chief Information Security Officer",
}
TITLES = {
    "leadership": ["Chief Operating Officer", "Chief of Staff", "Chief Commercial Officer", "Strategy Director",
                   "Executive Assistant", "Corporate Development Lead", "Board Liaison"],
    "operations": ["Depot Manager", "Shift Lead", "Dock Supervisor", "Warehouse Associate", "Dispatcher",
                   "Yard Coordinator", "Inventory Controller", "Linehaul Planner", "Safety Coordinator"],
    "finance": ["Financial Analyst", "Accounts Payable Specialist", "FP&A Manager", "Controller", "Payroll Analyst",
                "Billing Specialist", "Treasury Analyst"],
    "hr": ["People Partner", "Compensation Analyst", "Recruiter", "HR Coordinator", "Learning Specialist"],
    "sales": ["Account Executive", "Account Manager", "Sales Director", "Solutions Consultant", "Sales Operations Analyst"],
    "engineering": ["Software Engineer", "Senior Software Engineer", "Data Engineer", "Site Reliability Engineer",
                    "Engineering Manager", "QA Engineer", "Product Manager"],
    "legal": ["Counsel", "Contracts Manager", "Paralegal", "Compliance Officer"],
    "security": ["Security Analyst", "Security Engineer", "Incident Responder", "IT Administrator", "GRC Analyst"],
}


def _region_pool(n: int, weights: tuple[int, int, int]) -> list[str]:
    total = sum(weights)
    counts = [n * w // total for w in weights]
    counts[0] += n - sum(counts)
    return [r for r, c in zip(REGIONS, counts) for _ in range(c)]


def build_directory(seed: int = 7) -> dict:
    """240 users and 36 groups; deterministic for a seed and independent of corpus scale."""
    rng = random.Random(f"{seed}:directory")
    depts = [d for d, n in DEPT_SIZES for _ in range(n)]
    rng.shuffle(depts)
    i = depts.index("leadership")
    depts[0], depts[i] = depts[i], depts[0]

    names = [f"{f} {l}" for f in FIRST for l in LAST]
    names = rng.sample(names, len(depts))

    region_pools = {
        "sales": _region_pool(45, (40, 33, 27)),
        "operations": _region_pool(72, (42, 33, 25)),
    }
    for pool in region_pools.values():
        rng.shuffle(pool)

    users: list[dict] = []
    by_dept: dict[str, list[dict]] = {d: [] for d, _ in DEPT_SIZES}
    for n, dept in enumerate(depts, start=1):
        if dept in region_pools:
            region = region_pools[dept].pop()
        else:
            region = rng.choices(REGIONS, weights=(50, 30, 20))[0]
        user = {"id": f"u{n:03d}", "name": names[n - 1], "dept": dept, "region": region, "title": "", "manager": None}
        users.append(user)
        by_dept[dept].append(user)

    ceo = users[0]
    heads = {d: members[0] for d, members in by_dept.items()}
    leads: dict[str, list[dict]] = {}
    for dept, members in by_dept.items():
        head = heads[dept]
        head["title"] = HEAD_TITLE[dept]
        head["manager"] = None if head is ceo else ceo["id"]
        rest = members[1:]
        n_leads = max(1, len(rest) // 9) if dept != "leadership" else 0
        leads[dept] = rest[:n_leads]
        for lead in leads[dept]:
            lead["manager"] = head["id"]
            lead["title"] = "Engineering Manager" if dept == "engineering" else (
                "Depot Manager" if dept == "operations" else f"{TITLES[dept][0]} Lead")
        for user in rest[n_leads:]:
            pool = leads[dept] or [head]
            user["manager"] = rng.choice(pool)["id"] if dept != "leadership" else ceo["id"]
            user["title"] = rng.choice(TITLES[dept])

    groups: dict[str, dict] = {}

    def group(gid: str, name: str, members: list[str]) -> None:
        groups[gid] = {"id": gid, "name": name, "members": members}

    def ids(us: list[dict]) -> list[str]:
        return [u["id"] for u in us]

    def split(dept: str, sizes: list[int]) -> tuple[list[list[dict]], list[dict]]:
        pool = by_dept[dept][1:]
        pool = rng.sample(pool, len(pool))
        parts, start = [], 0
        for size in sizes:
            parts.append(sorted(pool[start:start + size], key=lambda u: u["id"]))
            start += size
        rest = sorted(pool[start:], key=lambda u: u["id"])
        return parts, [heads[dept]] + rest

    (ap, fpa), fin_rest = split("finance", [9, 8])
    group("grp-finance-ap", "Finance - Accounts Payable", ids(ap))
    group("grp-finance-fpa", "Finance - Planning and Analysis", ids(fpa))
    group("grp-finance", "Finance", ["grp-finance-ap", "grp-finance-fpa"] + ids(fin_rest))

    (comp, people), hr_rest = split("hr", [5, 8])
    group("grp-hr-comp", "HR - Compensation", ids(comp))
    group("grp-hr-people", "HR - People Partners", ids(people))
    group("grp-hr", "Human Resources", ["grp-hr-comp", "grp-hr-people"] + ids(hr_rest))

    for region in REGIONS:
        members = [u for u in by_dept["sales"] if u["region"] == region]
        group(f"grp-sales-{region.lower()}", f"Sales - {region}", ids(members))
    group("grp-sales", "Sales", [f"grp-sales-{r.lower()}" for r in REGIONS])

    (platform, data), eng_rest = split("engineering", [14, 11])
    oncall = sorted(rng.sample(platform, 6), key=lambda u: u["id"])
    group("grp-eng-oncall", "Engineering - On-call Rota", ids(oncall))
    group("grp-eng-platform", "Engineering - Platform", ["grp-eng-oncall"] + [u for u in ids(platform) if u not in ids(oncall)])
    group("grp-eng-data", "Engineering - Data", ids(data))
    group("grp-engineering", "Engineering", ["grp-eng-platform", "grp-eng-data"] + ids(eng_rest))

    (contracts,), legal_rest = split("legal", [6])
    group("grp-legal-contracts", "Legal - Contracts", ids(contracts))
    group("grp-legal", "Legal", ["grp-legal-contracts"] + ids(legal_rest))

    for region in REGIONS:
        members = [u for u in by_dept["operations"] if u["region"] == region]
        group(f"grp-ops-{region.lower()}", f"Operations - {region}", ids(members))
    group("grp-operations", "Operations", [f"grp-ops-{r.lower()}" for r in REGIONS])

    (incident,), sec_rest = split("security", [6])
    group("grp-security-incident", "Security - Incident Response", ids(incident))
    group("grp-security", "Security", ["grp-security-incident"] + ids(sec_rest))

    leadership_members = sorted({u["id"] for u in by_dept["leadership"]} | {h["id"] for h in heads.values()})
    group("grp-leadership", "Leadership Team", leadership_members)

    group("grp-all-staff", "All Staff", [DEPT_GROUP[d] for d, _ in DEPT_SIZES])

    nonlead = [u for u in users if u not in heads.values()]
    for name in PROJECTS:
        depts_for = rng.sample(["operations", "finance", "sales", "engineering", "legal", "security", "hr"], 3)
        members: set[str] = set()
        for d in depts_for:
            pool = [u["id"] for u in nonlead if u["dept"] == d]
            members.update(rng.sample(pool, min(len(pool), rng.randint(3, 5))))
        extra = {"lodestar": ["grp-eng-data"], "meridian": ["grp-finance-fpa"]}.get(name, [])
        group(f"grp-proj-{name}", f"Project {name.title()}", extra + sorted(members))

    managers = sorted({u["manager"] for u in users if u["manager"]})
    group("grp-managers", "People Managers", managers)
    contractors = sorted(rng.sample([u["id"] for u in nonlead if u["dept"] in ("operations", "engineering")], 10))
    group("grp-contractors", "Contractors", contractors)
    safety = sorted(rng.sample([u["id"] for u in nonlead if u["dept"] == "operations"], 6)
                    + rng.sample([u["id"] for u in nonlead if u["dept"] in ("hr", "security")], 3))
    group("grp-safety-committee", "Safety Committee", safety)
    group("grp-audit-committee", "Audit Committee",
          ["grp-finance-fpa", ceo["id"], heads["finance"]["id"], heads["legal"]["id"]])
    group("grp-depot-leads", "Depot Leads", sorted(ids(leads["operations"])))
    group("grp-it-admins", "IT Administrators",
          sorted(rng.sample([u["id"] for u in nonlead if u["dept"] in ("engineering", "security")], 7)))

    order = sorted(groups)
    return {"users": users, "groups": [groups[g] for g in order]}


# --- resolution helpers ---------------------------------------------------------------------------------
def group_index(directory: dict) -> dict[str, list[str]]:
    return {g["id"]: list(g["members"]) for g in directory["groups"]}


def parents(directory: dict) -> dict[str, set[str]]:
    """member id (user or group) -> groups that list it directly."""
    out: dict[str, set[str]] = {}
    for g in directory["groups"]:
        for m in g["members"]:
            out.setdefault(m, set()).add(g["id"])
    return out


def ancestors(directory: dict, principal: str, _parents: dict[str, set[str]] | None = None) -> set[str]:
    """Every group that contains `principal` directly or through nesting."""
    par = _parents if _parents is not None else parents(directory)
    seen: set[str] = set()
    stack = list(par.get(principal, ()))
    while stack:
        g = stack.pop()
        if g in seen:
            continue
        seen.add(g)
        stack.extend(par.get(g, ()))
    return seen


def principals(directory: dict, user_id: str, _parents: dict[str, set[str]] | None = None) -> set[str]:
    """The user id plus every group the user belongs to (nested)."""
    return {user_id} | ancestors(directory, user_id, _parents)


def can_open(acl: list[str], user_principals: set[str]) -> bool:
    return bool(set(acl) & user_principals)


def is_acyclic(directory: dict) -> bool:
    idx = group_index(directory)
    state: dict[str, int] = {}

    def visit(g: str) -> bool:
        if state.get(g) == 1:
            return False
        if state.get(g) == 2:
            return True
        state[g] = 1
        for m in idx.get(g, []):
            if m in idx and not visit(m):
                return False
        state[g] = 2
        return True

    return all(visit(g) for g in idx)


def max_depth(directory: dict) -> int:
    """Longest chain of groups nested in groups, counted in groups (finance-ap -> finance -> all-staff = 3)."""
    idx = group_index(directory)
    memo: dict[str, int] = {}

    def depth(g: str) -> int:
        if g not in memo:
            memo[g] = 1 + max((depth(m) for m in idx[g] if m in idx), default=0)
        return memo[g]

    return max(depth(g) for g in idx)
