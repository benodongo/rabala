"""USSD entry point for feature-phone users.

Implements a menu-driven flow that runs the indigenous (fuzzy) prediction
without requiring a smartphone or data connection. Compatible with the
Africa's Talking USSD gateway (and any aggregator that follows the same
convention): the gateway POSTs `sessionId`, `serviceCode`, `phoneNumber`
and a `text` field containing the user's `*`-joined selections so far.

The response must start with `CON ` to continue the session or `END ` to
terminate it.
"""
import hashlib
import logging

from django.db import DatabaseError
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from .forms import BODY_TEMPS, CLOUD_CONDITIONS, MOON_PHASES, WIND_TYPES
from .fuzzy_logic import determine_lake_position
from .scientific import RISK_MAPPING
from .models import Prediction
from .views import CLOUD_MAP, MOON_MAP, TEMP_MAP

logger = logging.getLogger(__name__)

# Ordered value lists — index in the list == the digit shown to the user
# (1-based). Deriving them from forms.py keeps the USSD flow in sync with
# the web form.
WIND_VALUES  = [v for v, _ in WIND_TYPES]
MOON_VALUES  = [v for v, _ in MOON_PHASES]
CLOUD_VALUES = [v for v, _ in CLOUD_CONDITIONS]
TEMP_VALUES  = [v for v, _ in BODY_TEMPS]


def _menu(title, options):
    """Format a numbered CON menu."""
    lines = [title]
    for i, opt in enumerate(options, start=1):
        lines.append(f"{i}. {opt}")
    return "CON " + "\n".join(lines)


def _pick(values, choice):
    """Return values[choice-1] or None if the digit is out of range."""
    try:
        idx = int(choice) - 1
    except (TypeError, ValueError):
        return None
    if 0 <= idx < len(values):
        return values[idx]
    return None


def _invalid():
    return HttpResponse("END Invalid choice. Please dial again.",
                        content_type="text/plain")


def _respond(body):
    return HttpResponse(body, content_type="text/plain")


@csrf_exempt
@require_http_methods(["POST", "GET"])
def ussd_callback(request):
    """USSD gateway callback.

    Menu tree (only Indigenous prediction is wired up for now):
        <empty>              → main menu
        1                    → wind menu
        1*<w>                → moon menu
        1*<w>*<m>            → cloud menu
        1*<w>*<m>*<c>        → body-temperature menu
        1*<w>*<m>*<c>*<b>    → END with verdict
    """
    text = (request.POST.get("text") or request.GET.get("text") or "").strip()
    session_id = (request.POST.get("sessionId")
                  or request.GET.get("sessionId") or "").strip()

    parts = [p for p in text.split("*")] if text else []

    # ---- Main menu ---------------------------------------------------------
    if not parts:
        return _respond(
            "CON Welcome to PC-HEWS Lake Victoria Fishing Advisor.\n"
            "1. Indigenous prediction\n"
            "0. Exit"
        )

    top = parts[0]
    if top == "0":
        return _respond("END Goodbye.")
    if top != "1":
        return _respond("END Option not available yet.")

    # ---- Indigenous flow ---------------------------------------------------
    # Step 1: wind
    if len(parts) == 1:
        return _respond(_menu("Select wind type:", [w for _, w in WIND_TYPES]))

    wind = _pick(WIND_VALUES, parts[1])
    if wind is None:
        return _invalid()

    # Step 2: moon
    if len(parts) == 2:
        return _respond(_menu("Select moon phase:", [m for _, m in MOON_PHASES]))

    moon_label = _pick(MOON_VALUES, parts[2])
    if moon_label is None:
        return _invalid()

    # Step 3: cloud
    if len(parts) == 3:
        return _respond(_menu("Select cloud condition:",
                              [c for _, c in CLOUD_CONDITIONS]))

    cloud_label = _pick(CLOUD_VALUES, parts[3])
    if cloud_label is None:
        return _invalid()

    # Step 4: body temperature
    if len(parts) == 4:
        return _respond(_menu("Select body temperature:",
                              [b for _, b in BODY_TEMPS]))

    temp_label = _pick(TEMP_VALUES, parts[4])
    if temp_label is None or len(parts) != 5:
        return _invalid()

    # ---- Compute prediction ------------------------------------------------
    try:
        label, wind_out, temp_out, rain_out = determine_lake_position(
            wind,
            MOON_MAP[moon_label],
            CLOUD_MAP[cloud_label],
            TEMP_MAP[temp_label],
        )
    except Exception as exc:
        logger.exception("USSD prediction failed: %s", exc)
        return _respond("END Sorry, prediction failed. Please try again later.")

    risk_score, risk_text = RISK_MAPPING.get(
        label, (None, "Uncertain conditions"))

    record = {
        'mode': 'ussd', 'model_version': 'indigenous-v1',
        'wind_type': wind, 'moon_phase': moon_label,
        'cloud_condition': cloud_label, 'body_temperature': temp_label,
        'ik_label': label, 'final_label': label, 'risk_score': risk_score,
        'expected_wind': wind_out, 'expected_rain': rain_out, 'advisory': risk_text,
    }
    try:
        if session_id:
            Prediction.objects.get_or_create(
                ussd_session_key=hashlib.sha256(session_id.encode()).hexdigest(),
                defaults=record,
            )
        else:
            Prediction.objects.create(**record)
    except DatabaseError:
        # Keep the advisory available even when the logging database is down.
        logger.exception("Failed to persist USSD prediction")

    # USSD responses are typically capped near 182 chars — keep it terse.
    return _respond(
        f"END Fishing verdict: {label}.\n"
        f"{risk_text}.\n"
        f"Expected wind: {wind_out}. Rain: {rain_out}."
    )
