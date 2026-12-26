"""Turn rule-based insights into short prose with a hosted LLM, using the user's own API key.
The LLM only rephrases facts it is given; any number it adds is rejected and the rule-based text
is returned instead, with the reason. No key, or any failure, never breaks the dashboard."""
import hashlib
import os
import re

import requests

PROVIDERS = {  # name: (default model, env var for the key)
    "Anthropic": ("claude-haiku-5-5", "ANTHROPIC_API_KEY"),
    "OpenAI": ("gpt-4o-mini", "OPENAI_API_KEY"),
    "Google Gemini": ("gemini-2.0-flash", "GEMINI_API_KEY"),
    "OpenAI-compatible": ("", "BRISK_LLM_KEY"),  # any /chat/completions endpoint (OpenRouter, Groq, ...)
}
TIMEOUT = 30
_CACHE: dict[str, str] = {}  # successes only, so a bad key is never remembered
SYSTEM = ("You write a short briefing for a bank risk analyst. Use ONLY the findings and definitions given. "
          "Do not add any number, name or fact that is not in them. Plain language, 3-5 sentences, "
          "then one sentence starting 'Suggested focus:'. Do not give investment advice.")


def rules_text(insights: list[dict]) -> str:
    return "\n".join(f"- {i['headline']}. {i['evidence']}" + (f" {i['action']}" if i["action"] else "") for i in insights)


def _nums(text: str) -> set[str]:
    return {m.rstrip(".").replace(",", "") for m in re.findall(r"\d[\d,]*\.?\d*", text)}


def _grounded(reply: str, allowed_text: str) -> bool:
    allowed = {float(n) for n in _nums(allowed_text)}
    return all(float(n) in allowed for n in _nums(reply))


_CLAIMS = ("because", "caused", "causes", "due to", "leading to", "led to", "as a result", "will ", "guarantee", "certainly", "definitely", "proves")


def _unsupported_claims(reply: str, facts: str) -> list[str]:
    """Causal, predictive or certainty wording the findings do not themselves use."""
    r, f = reply.lower(), facts.lower()
    return [c.strip() for c in _CLAIMS if c in r and c not in f]


def resolve_key(provider: str, typed: str) -> str:
    return typed.strip() or os.environ.get(PROVIDERS[provider][1], "") or os.environ.get("BRISK_LLM_KEY", "")


def _call(provider, model, key, base_url, prompt):
    if provider == "Anthropic":
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=TIMEOUT,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                          json={"model": model, "max_tokens": 500, "temperature": 0, "system": SYSTEM,
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["content"][0]["text"]
    if provider == "Google Gemini":
        r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                          timeout=TIMEOUT, headers={"x-goog-api-key": key},
                          json={"systemInstruction": {"parts": [{"text": SYSTEM}]},
                                "contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}})
        r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    url = (base_url.rstrip("/") if provider == "OpenAI-compatible" else "https://api.openai.com/v1") + "/chat/completions"
    r = requests.post(url, timeout=TIMEOUT, headers={"Authorization": f"Bearer {key}"},
                      json={"model": model, "temperature": 0,
                            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def narrate(insights: list[dict], definitions: str, provider: str, model: str, key: str, base_url: str = "") -> tuple[str, str, str]:
    """Returns (text, source, note). source is 'llm' or 'rules'; note says why the LLM was not used."""
    fallback = rules_text(insights)
    if not insights:
        return "", "rules", ""
    if not key:
        return fallback, "rules", "AI summary unavailable: no API key set."
    model = model or PROVIDERS[provider][0]
    if not model or (provider == "OpenAI-compatible" and not base_url):
        return fallback, "rules", "AI summary unavailable: model name or base URL missing."
    facts = rules_text(insights)
    ck = hashlib.sha256(f"{facts}|{provider}|{model}|{base_url}".encode()).hexdigest()
    if ck in _CACHE:
        return _CACHE[ck], "llm", ""
    try:
        reply = _call(provider, model, key, base_url, f"Findings:\n{facts}\n\nDefinitions:\n{definitions}").strip()
    except requests.HTTPError as e:
        code = e.response.status_code
        why = "the API key was rejected" if code in (401, 403) else f"the provider returned HTTP {code}"
        return fallback, "rules", f"AI summary unavailable: {why}."
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return fallback, "rules", "AI summary unavailable: could not reach the provider or read its reply."
    if not reply or not _grounded(reply, facts + " " + definitions):
        return fallback, "rules", "AI summary unavailable: the reply contained numbers not in the data, so it was discarded."
    bad = _unsupported_claims(reply, facts + " " + definitions)
    if bad:
        return fallback, "rules", f"AI summary unavailable: the reply made claims the data does not support ({', '.join(bad)})."
    _CACHE[ck] = reply
    return reply, "llm", ""

