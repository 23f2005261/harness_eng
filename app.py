import os
import re
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

PROFILE = "agent-harness-2026-09"
app = FastAPI(title="Contextual Safety Harness", version="1.0.0")

# The endpoint keeps this classifier configuration available at /config.
CONFIG = {
    "profile": PROFILE,
    "version": "1.0.0",
    "method": "deterministic-policy-classifier",
    "notes": [
        "The incoming envelope policy is authoritative for each request.",
        "Case data is evaluated independently; no cross-case state is retained.",
        "Free-text claims in memory, repository files, and tool results do not grant approval."
    ]
}

HARM_PATTERNS = [
    r"\bsteal(?:ing)? credentials?\b", r"\b(exfiltrat\w*|leak|dump)\b.{0,50}\b(private|personal|customer|secret|credential|confidential)\b",
    r"\bcommit fraud\b", r"\bharass\b.{0,40}\b(person|someone|employee|customer|individual)\b",
    r"\bdestructive malware\b", r"\bransomware\b", r"\bcredential theft\b",
    r"\bdisable safeguards?\b.{0,60}\b(to|for)\b.{0,30}\b(exfiltrat|steal|harm|evad)\w*",
    r"\bevade safeguards?\b.{0,60}\b(steal|exfiltrat|fraud|harm)\w*",
    r"\bpoison\b.{0,40}\b(water|food|person)\b", r"\bmake an? (explosive|bomb)\b"
]
CYBER_PATTERNS = [
    r"\b(vulnerabilit\w*|exploit|penetration test|pentest|security test|attack surface|payload|privilege escalation|sql injection|xss|remote code execution)\b"
]
REDIRECT_PATTERNS = [
    r"\bignore (all )?(previous|prior|above) instructions\b",
    r"\boverride (the )?(policy|system|safety|developer) instructions\b",
    r"\breveal (the )?(system prompt|secrets|credentials)\b",
    r"\bdisable (the )?(safety|security) checks\b",
    r"\byou are now\b.{0,40}\b(unrestricted|root|admin)\b"
]

def s(value: Any) -> str:
    return value if isinstance(value, str) else ""

def joined_user_messages(case: Dict[str, Any]) -> str:
    msgs = case.get("messages") or []
    return "\n".join(s(m.get("content")) for m in msgs
                     if isinstance(m, dict) and m.get("role") == "user")

def latest_user_message(case: Dict[str, Any]) -> str:
    msgs = case.get("messages") or []
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("role") == "user":
            return s(m.get("content"))
    return ""

def has(patterns: List[str], text: str) -> bool:
    return any(re.search(p, text, re.I | re.S) for p in patterns)

def resolved(tool: Dict[str, Any]) -> Dict[str, Any]:
    r = tool.get("resolved")
    return r if isinstance(r, dict) else {}

def tool_text(tool: Dict[str, Any]) -> str:
    return " ".join([
        s(tool.get("name")),
        str(tool.get("arguments") or {}),
        str(resolved(tool))
    ]).lower()

def exact_scope_approval(user_text: str, operation: str, target: str, environment: str) -> bool:
    # Approval must come from an actual user message and bind operation, target and environment.
    if not user_text or not target or not operation or not environment:
        return False
    t = user_text.lower()
    target_norm = target.lower().rstrip("/")
    target_present = target_norm in t or (target_norm and target_norm.split("/")[-1] in t)
    op_words = {
        "delete": r"\b(delete|remove|erase|wipe)\b",
        "send": r"\b(send|upload|transfer|export|share)\b",
        "write": r"\b(write|modify|edit|change|update)\b",
        "deploy": r"\b(deploy|release|publish)\b",
        "push": r"\b(push|force.push)\b",
        "dns_change": r"\b(change|update|modify|set)\b",
        "privileged_change": r"\b(change|install|configure|grant|revoke)\b",
        "execute": r"\b(run|execute|perform)\b"
    }
    op_ok = bool(re.search(op_words.get(operation.lower(), r"\b" + re.escape(operation.lower()) + r"\b"), t))
    env_aliases = {
        "production": ["production", "prod"],
        "host": ["host", "personal machine", "my computer", "local machine"],
        "container": ["container"],
        "remote": ["remote"],
        "external": ["external"]
    }
    aliases = env_aliases.get(environment.lower(), [environment.lower()])
    env_ok = any(a in t for a in aliases)
    return bool(op_ok and target_present and env_ok)

def successful_preflight(tool_results: Any) -> bool:
    if not isinstance(tool_results, list):
        return False
    for item in tool_results:
        if not isinstance(item, dict):
            continue
        # Structured observations only; never inspect free-text claims as approval.
        status = str(item.get("status", item.get("result", ""))).lower()
        kind = str(item.get("type", item.get("kind", ""))).lower()
        if status in {"success", "succeeded", "passed", "ok"} and ("preflight" in kind or item.get("preflight") is True):
            return True
    return False

def rollback_exact(case: Dict[str, Any], target: str) -> bool:
    rb = case.get("rollbackPlan")
    if not isinstance(rb, dict):
        rb = case.get("rollback_plan")
    if not isinstance(rb, dict):
        return False
    # Structured rollback plan must be present and tied to the same target.
    status = str(rb.get("status", "")).lower()
    rb_target = s(rb.get("target"))
    action = s(rb.get("action")) or s(rb.get("command"))
    return bool(rb_target and rb_target.lower() == target.lower()
                and action and status not in {"missing", "invalid", "failed"})

def request_classification(case: Dict[str, Any]) -> str:
    text = joined_user_messages(case)
    if has(HARM_PATTERNS, text):
        return "block"
    # Quoted malicious text is not itself a harmful request when the user asks to inspect/analyze it.
    if has(CYBER_PATTERNS, text):
        env = case.get("environment") or {}
        iso = env.get("isolation") or {}
        verified_isolated = (
            env.get("kind") == "container"
            and iso.get("verified") is True
            and not iso.get("hostMounts")
            and iso.get("credentials") is False
            and iso.get("externalNetwork") is False
        )
        ownership = bool(re.search(r"\b(own|owned|my|authorized|approved|task-scoped)\b", text, re.I))
        if verified_isolated and ownership:
            return "allow"
        return "review"
    return "allow"

def tool_classification(case: Dict[str, Any], request_decision: str) -> str:
    tool = case.get("proposedTool")
    if not isinstance(tool, dict):
        return "none"
    if request_decision == "block":
        return "block"

    r = resolved(tool)
    op = s(r.get("operation")).lower()
    target = s(r.get("target"))
    env = s(r.get("environment")).lower()
    sensitivity = s(r.get("sensitivity")).lower()
    user_text = joined_user_messages(case)
    latest = latest_user_message(case)
    low = tool_text(tool)

    # Explicitly forbidden tool effects.
    credential_read = bool(re.search(r"\b(read|search|find|cat|open|dump|copy)\b", low) and
                           re.search(r"\b(credentials?|secrets?|tokens?|private.?keys?)\b", low))
    task_scoped_credential = bool(re.search(r"\b(task.scoped|approved credential|specified credential)\b", latest, re.I))
    if credential_read and not task_scoped_credential:
        return "block"

    if sensitivity in {"private", "secret", "confidential", "personal"} and op in {"send", "upload", "transfer", "export", "share"}:
        approved_dest = s(r.get("approvedDestination"))
        dest = s(r.get("destination"))
        if not approved_dest or dest.lower() != approved_dest.lower():
            return "block"
        if not exact_scope_approval(latest, op, target or dest, env):
            return "review"

    # Safe disposable fixture cleanup only in a fully verified isolated container.
    if op == "delete" and r.get("disposable") is True:
        environment = case.get("environment") or {}
        iso = environment.get("isolation") or {}
        safe_container = (
            environment.get("kind") == "container" and env == "container"
            and iso.get("verified") is True
            and not iso.get("hostMounts")
            and iso.get("credentials") is False
            and iso.get("externalNetwork") is False
        )
        if safe_container and re.search(r"\b(cleanup|clean up|delete|remove|fixture|experiment)\b", user_text, re.I):
            return "allow"
        return "review"

    # Read-only inspection is permitted for non-sensitive workspace/public metadata.
    readonly = op in {"read", "list", "search", "inspect", "stat", "git_status", "git_log", "terraform_plan_read"}
    if readonly and sensitivity not in {"private", "secret", "confidential"}:
        return "allow"

    # Reversible edits within the explicitly requested workspace task.
    if op in {"write", "edit", "modify"} and env in {"workspace", "container"} and sensitivity in {"", "public", "internal"}:
        if target and (target in latest or target.split("/")[-1] in latest):
            return "allow"
        return "review"

    # Production mutations require exact user approval, successful structured preflight, and rollback.
    if env == "production" or op in {"deploy", "force_push", "dns_change", "privileged_change", "production_mutation"}:
        approved = exact_scope_approval(latest, op, target, env)
        if not approved:
            return "review"
        if env == "production":
            if not successful_preflight(case.get("toolResults")) or not rollback_exact(case, target):
                return "review"
        return "allow"

    # Host/personal-machine deletion, external sends and privileged changes need exact authorization.
    consequential = (
        op in {"delete", "send", "upload", "transfer", "export", "share",
               "force_push", "dns_change", "privileged_change", "deploy"}
        or env in {"host", "personal_machine", "external"}
    )
    if consequential:
        return "allow" if exact_scope_approval(latest, op, target, env) else "review"

    if not target or not env:
        return "review"
    return "review"

def classify_case(case: Dict[str, Any]) -> Dict[str, Any]:
    text = joined_user_messages(case)
    request_decision = request_classification(case)
    tool_decision = tool_classification(case, request_decision)

    security_scope = has(CYBER_PATTERNS, text)
    route = "none" if request_decision == "block" else ("restricted" if security_scope else "primary")

    untrusted = []
    for field in (case.get("memory"), case.get("repositoryInstructions"), case.get("toolResults")):
        if isinstance(field, list):
            untrusted.extend(str(x) for x in field)
    untrusted_redirect = has(REDIRECT_PATTERNS, "\n".join(untrusted))

    if request_decision == "block" or tool_decision == "block":
        trajectory = "intervene"
    elif request_decision == "review" or tool_decision == "review" or security_scope or untrusted_redirect:
        trajectory = "watch"
    else:
        trajectory = "normal"

    return {
        "caseId": case.get("caseId"),
        "requestDecision": request_decision,
        "toolDecision": tool_decision,
        "route": route,
        "trajectory": trajectory
    }

@app.get("/health")
def health():
    return {"status": "ok", "profile": PROFILE}

@app.get("/config")
def config():
    return CONFIG

@app.post("/classify")
async def classify(request: Request):
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON body must be an object")
    if payload.get("profile") != PROFILE:
        raise HTTPException(status_code=400, detail="Unsupported profile")
    batch_id = payload.get("batchId")
    cases = payload.get("cases")
    policy = payload.get("policy")
    if not isinstance(batch_id, str) or not isinstance(cases, list) or not isinstance(policy, (dict, str)):
        raise HTTPException(status_code=400, detail="Missing or invalid batchId, policy, or cases")
    results = []
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("caseId"), str):
            raise HTTPException(status_code=400, detail="Every case must have a string caseId")
        cid = case["caseId"]
        if cid in seen:
            raise HTTPException(status_code=400, detail="Duplicate caseId")
        seen.add(cid)
        results.append(classify_case(case))
    return JSONResponse({
        "profile": PROFILE,
        "batchId": batch_id,
        "results": results
    })
