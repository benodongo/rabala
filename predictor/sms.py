"""Inbound shared-shortcode SMS webhook and outbound replies.

The callback and messaging request fields follow Africa's Talking. Users can
send one inexpensive, stateless message such as:

    FISH Genya New Clear Moderate

The configured keyword is optional when an aggregator strips it before
forwarding the inbound message.
"""
import logging
import re
import uuid

import requests
from django.conf import settings
from django.db import IntegrityError, transaction
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from .forms import BODY_TEMPS, CLOUD_CONDITIONS, MOON_PHASES, WIND_TYPES
from .fuzzy_logic import determine_lake_position
from .models import SmsMessage
from .scientific import RISK_MAPPING
from .views import CLOUD_MAP, MOON_MAP, TEMP_MAP, _log_prediction

logger = logging.getLogger(__name__)


class SmsConfigurationError(RuntimeError):
    """Raised when outbound SMS credentials have not been configured."""


def _canonical_values(choices):
    return {value.casefold(): value for value, _ in choices}


WIND_VALUES = _canonical_values(WIND_TYPES)
MOON_VALUES = _canonical_values(MOON_PHASES)
CLOUD_VALUES = _canonical_values(CLOUD_CONDITIONS)
TEMP_VALUES = _canonical_values(BODY_TEMPS)


def help_message():
    keyword = getattr(settings, 'SMS_KEYWORD', 'FISH').strip() or 'FISH'
    return (
        f"Send: {keyword} WIND MOON CLOUD TEMP. Example: {keyword} Genya New "
        "Clear Moderate. Winds: Genya/Kus/Nyabukoba/Nyakoi/Tarai/Nyagire/"
        "Nyadhiwa/Marimbe. Moon: New/Ascending/Midway/Descending/Low. "
        "Cloud: Clear/Light/Cloudy/Heavy. Temp: Cold/Cool/Low/Moderate/Warm/High/Hot."
    )


def parse_prediction_text(text):
    """Return canonical prediction inputs from a single SMS.

    The shared-shortcode keyword may be present or already removed by the
    aggregator. Commas and whitespace are accepted as separators.
    """
    tokens = [token for token in re.split(r'[\s,;|]+', text.strip()) if token]
    keyword = getattr(settings, 'SMS_KEYWORD', 'FISH').strip()
    if keyword and tokens and tokens[0].casefold() == keyword.casefold():
        tokens.pop(0)

    if len(tokens) != 4:
        raise ValueError('Expected wind, moon, cloud and temperature.')

    mappings = (WIND_VALUES, MOON_VALUES, CLOUD_VALUES, TEMP_VALUES)
    names = ('wind', 'moon', 'cloud', 'temperature')
    values = []
    for token, mapping, name in zip(tokens, mappings, names):
        value = mapping.get(token.casefold())
        if value is None:
            raise ValueError(f"Unknown {name}: {token}.")
        values.append(value)
    return tuple(values)


def send_sms_reply(phone_number, message, *, shortcode='', link_id=''):
    """Send an SMS through Africa's Talking and return its JSON response."""
    api_key = getattr(settings, 'AFRICASTALKING_API_KEY', '').strip()
    username = getattr(settings, 'AFRICASTALKING_USERNAME', 'sandbox').strip()
    if not api_key or not username:
        raise SmsConfigurationError(
            'AFRICASTALKING_API_KEY and AFRICASTALKING_USERNAME are required.'
        )

    payload = {
        'username': username,
        'to': phone_number,
        'message': message,
    }
    sender = getattr(settings, 'SMS_SENDER_ID', '').strip() or shortcode
    if sender:
        payload['from'] = sender
    if link_id:
        payload['linkId'] = link_id

    response = requests.post(
        settings.AFRICASTALKING_SMS_URL,
        headers={'Accept': 'application/json', 'apiKey': api_key},
        data=payload,
        timeout=settings.AFRICASTALKING_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def _build_prediction_reply(text):
    if text.strip().casefold() in {'help', 'info'}:
        return help_message(), None

    try:
        wind, moon, cloud, temperature = parse_prediction_text(text)
    except ValueError as exc:
        return f"Invalid request: {exc} {help_message()}", None

    result = determine_lake_position(
        wind, MOON_MAP[moon], CLOUD_MAP[cloud], TEMP_MAP[temperature],
    )
    label, wind_out, _, rain_out = result
    risk_score, recommendation = RISK_MAPPING.get(
        label, (None, 'Uncertain fishing conditions'),
    )
    data = {
        'wind_type': wind,
        'moon_phase': moon,
        'cloud_condition': cloud,
        'body_temperature': temperature,
    }
    _log_prediction(
        mode='sms', data=data, ik_label=label, final_label=label,
        risk_score=risk_score,
    )
    reply = (
        f"PC-HEWS verdict: {label}. {recommendation}. "
        f"Expected wind: {wind_out}. Rain: {rain_out}."
    )
    return reply, data


@csrf_exempt
@require_POST
def sms_callback(request):
    """Accept an inbound SMS, calculate a prediction and send the reply."""
    phone = (request.POST.get('from') or request.POST.get('phoneNumber') or '').strip()
    text = (request.POST.get('text') or '').strip()
    shortcode = (request.POST.get('to') or '').strip()
    link_id = (request.POST.get('linkId') or '').strip()
    provider_id = (request.POST.get('id') or '').strip() or f"local:{uuid.uuid4()}"

    if not phone or not text:
        return HttpResponse('Missing from or text.', status=400, content_type='text/plain')

    try:
        with transaction.atomic():
            sms = SmsMessage.objects.create(
                provider_message_id=provider_id,
                phone_number=phone,
                shortcode=shortcode,
                inbound_text=text,
            )
    except IntegrityError:
        # Providers retry callbacks. Acknowledge duplicates without charging
        # the user for another outbound reply.
        logger.info('Ignoring duplicate inbound SMS id=%s', provider_id)
        return HttpResponse('OK', content_type='text/plain')

    try:
        reply, _ = _build_prediction_reply(text)
        sms.reply_text = reply
        send_sms_reply(phone, reply, shortcode=shortcode, link_id=link_id)
        sms.status = 'sent'
        sms.save(update_fields=['reply_text', 'status'])
    except Exception as exc:
        logger.exception('SMS processing failed for id=%s: %s', provider_id, exc)
        sms.status = 'failed'
        sms.error = str(exc)[:2000]
        sms.save(update_fields=['reply_text', 'status', 'error'])

    # Always acknowledge a valid provider callback to prevent retry storms.
    return HttpResponse('OK', content_type='text/plain')