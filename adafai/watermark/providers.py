"""Local integration support, not claims about providers' internal deployments.

No closed-provider detector is configured here. The legacy check_claude
custom endpoint option sends the supplied text to the caller-selected URL;
only use it with a trusted, authorized service.
"""


class ProviderWatermarkUnavailable(NotImplementedError):
    pass


def check_openai(text: str) -> dict:
    return {
        "provider": "openai",
        "supported": False,
        "reason": "No OpenAI provider detector is configured in ADAFAI.",
    }


def check_claude(text: str, api_endpoint: str | None = None) -> dict:
    if api_endpoint is None:
        raise ProviderWatermarkUnavailable(
            "No Claude detector is configured. A caller-supplied endpoint "
            "receives the provided text; use only an authorized service."
        )
    import urllib.request
    import json

    req = urllib.request.Request(
        api_endpoint,
        data=json.dumps({"text": text}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def check_gemini(text: str) -> dict:
    return {
        "provider": "gemini",
        "supported": False,
        "reason": "No Gemini provider detector is configured in ADAFAI.",
    }
