"""Smoke tests for fuzzy logic, the scientific weather client, and the views.

Run with: python manage.py test predictor
"""
import json
import csv
from unittest.mock import patch

from django.contrib.auth import get_user_model

import numpy as np
from django.test import Client, TestCase, override_settings
from django.urls import reverse

from predictor.fuzzy_logic import determine_lake_position
from predictor.models import Prediction, SmsMessage, UssdSessionEvent
from predictor.sms import parse_prediction_text, send_sms_reply
from predictor.scientific import (
    RISK_MAPPING,
    ScientificModel,
    get_scientific_weather,
    integrate_predictions,
)


class FuzzyLogicTests(TestCase):
    """Lock in the rule-base behaviour against known-good cases."""

    def test_returns_four_string_outputs(self):
        result = determine_lake_position("Genya", 22, 85, 37.0)
        self.assertEqual(len(result), 4)
        for item in result:
            self.assertIsInstance(item, str)
            self.assertNotEqual(item, '')

    def test_label_in_known_classes(self):
        label, *_ = determine_lake_position("Kus", 2, 10, 37.0)
        self.assertIn(label, {'Good', 'Normal', 'Risky', 'Bad'})

    def test_extreme_hot_heavy_cloud_is_classified(self):
        label, *_ = determine_lake_position("Nyagire", 5, 90, 39.5)
        self.assertIn(label, {'Good', 'Normal', 'Risky', 'Bad'})


class ScientificModelTests(TestCase):
    """Tiny synthetic dataset round-trip — proves train/predict shape."""

    def setUp(self):
        rng = np.random.default_rng(seed=0)
        self.X = rng.normal(size=(40, 4))
        self.y = np.array(['Good'] * 10 + ['Normal'] * 10
                          + ['Risky'] * 10 + ['Bad'] * 10)

    def test_train_accepts_sample_weight(self):
        model = ScientificModel()
        weights = np.ones(len(self.y))
        model.train(self.X, self.y, sample_weight=weights)
        preds = model.predict(self.X[:5])
        self.assertEqual(len(preds), 5)

    def test_predict_proba_sums_to_one(self):
        model = ScientificModel()
        model.train(self.X, self.y)
        probs = model.predict_proba(self.X[:3])
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


class IntegratePredictionsTests(TestCase):
    def test_no_sci_data_uses_fallback(self):
        verdict, risk = integrate_predictions(('Good',), None)
        self.assertIsInstance(verdict, str)
        self.assertGreaterEqual(risk, 0.0)
        self.assertLessEqual(risk, 1.0)

    def test_calm_conditions_score_low(self):
        sci = {'precipitation': 0.0, 'wind_speed': 0.0}
        _, risk_calm = integrate_predictions(('Good',), sci)
        sci_storm = {'precipitation': 50.0, 'wind_speed': 15.0}
        _, risk_storm = integrate_predictions(('Bad',), sci_storm)
        self.assertLess(risk_calm, risk_storm)


class WeatherFetcherTests(TestCase):
    @patch('predictor.scientific.requests.get')
    def test_returns_none_on_http_error(self, mock_get):
        import requests
        mock_get.side_effect = requests.RequestException('boom')
        self.assertIsNone(
            get_scientific_weather(-0.4, 31.9, use_cache=False)
        )

    @patch('predictor.scientific.requests.get')
    def test_parses_payload(self, mock_get):
        mock_get.return_value.raise_for_status.return_value = None
        mock_get.return_value.json.return_value = {
            'current': {
                'temperature_2m': 27.0, 'relative_humidity_2m': 70,
                'precipitation': 0.1, 'cloud_cover': 40,
                'wind_speed_10m': 4.0,
            },
            'daily': {
                'temperature_2m_min': [22.0], 'temperature_2m_max': [29.5],
                'precipitation_sum': [0.3], 'wind_speed_10m_max': [6.5],
            },
        }
        result = get_scientific_weather(-0.4, 31.9, use_cache=False)
        self.assertEqual(result['temp_min'], 22.0)
        self.assertEqual(result['wind_max'], 6.5)


@override_settings(
    CACHES={'default': {'BACKEND': 'django.core.cache.backends.dummy.DummyCache'}}
)
class ViewSmokeTests(TestCase):
    """Make sure the form-handling paths render and persist predictions."""

    def setUp(self):
        self.client = Client()

    def test_landing_renders(self):
        self.assertEqual(self.client.get(reverse('landing')).status_code, 200)

    def test_indigenous_post_logs_prediction(self):
        before = Prediction.objects.count()
        resp = self.client.post(reverse('indigenous'), data={
            'wind_type': 'Kus',
            'moon_phase': 'New',
            'cloud_condition': 'Clear',
            'body_temperature': 'Moderate',
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(Prediction.objects.count(), before + 1)
        pred = Prediction.objects.latest('created_at')
        self.assertEqual(pred.mode, 'indigenous')
        self.assertIn(pred.final_label, {'Good', 'Normal', 'Risky', 'Bad'})

    @patch('predictor.views.get_scientific_weather')
    def test_integrated_post_handles_missing_weather(self, mock_weather):
        mock_weather.return_value = None
        resp = self.client.post(reverse('integrated'), data={
            'wind_type': 'Genya', 'moon_phase': 'Midway',
            'cloud_condition': 'Cloudy', 'body_temperature': 'Warm',
            'location': 'kabuto',
            'latitude': '-0.419', 'longitude': '31.893',
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(Prediction.objects.filter(mode='integrated').count(), 1)

    def test_healthz_returns_json(self):
        resp = self.client.get(reverse('healthz'))
        self.assertIn(resp.status_code, (200, 503))
        body = json.loads(resp.content)
        self.assertIn('model_loaded', body)
        self.assertIn('database_ok', body)


class RiskMappingTests(TestCase):
    def test_all_labels_have_entries(self):
        for label in ('Good', 'Normal', 'Risky', 'Bad'):
            self.assertIn(label, RISK_MAPPING)
            risk, msg = RISK_MAPPING[label]
            self.assertIsInstance(risk, float)
            self.assertIsInstance(msg, str)


class UssdFlowTests(TestCase):
    """End-to-end walk through the indigenous USSD menu tree."""

    URL = '/ussd/'

    def _post(self, text):
        return self.client.post(self.URL, data={
            'sessionId': 'test-sess',
            'serviceCode': '*384#',
            'phoneNumber': '+256700000000',
            'text': text,
        })

    def test_empty_text_shows_main_menu(self):
        resp = self._post('')
        self.assertEqual(resp.status_code, 200)
        body = resp.content.decode()
        self.assertTrue(body.startswith('CON '))
        self.assertIn('Indigenous prediction', body)

    def test_step_menus_are_returned(self):
        for text, expect in [
            ('1',       'Select wind type'),
            ('1*1',     'Select moon phase'),
            ('1*1*1',   'Select cloud condition'),
            ('1*1*1*1', 'Select body temperature'),
        ]:
            body = self._post(text).content.decode()
            self.assertTrue(body.startswith('CON '), body)
            self.assertIn(expect, body)

    def test_full_flow_returns_verdict_and_logs(self):
        body = self._post('1*1*1*1*1').content.decode()
        self.assertTrue(body.startswith('END '), body)
        self.assertIn('Fishing verdict', body)
        self._post('1*1*1*1*1')
        record = Prediction.objects.get(mode='ussd')
        self.assertEqual((record.wind_type, record.moon_phase, record.cloud_condition,
                          record.body_temperature), ('Genya', 'New', 'Clear', 'Cold'))
        self.assertEqual(body, f"END Fishing verdict: {record.final_label}.\n"
                               f"{record.advisory}.\n"
                               f"Expected wind: {record.expected_wind}. Rain: {record.expected_rain}.")
        self.assertFalse(Prediction.objects.filter(mode='indigenous').exists())

    def test_invalid_choice_ends_session(self):
        body = self._post('1*99').content.decode()
        self.assertTrue(body.startswith('END '))
        self.assertIn('Invalid', body)

    def test_exit_option(self):
        body = self._post('0').content.decode()
        self.assertTrue(body.startswith('END '))


class UssdEventTests(TestCase):
    url = '/ussd/events/'

    def test_event_and_retry_match_prediction_without_changing_it(self):
        client = Client(enforce_csrf_checks=True)
        client.post('/ussd/', {'sessionId': 'session-A', 'text': '1*1*1*1*1'})
        prediction = Prediction.objects.get()
        payload = {
            'sessionId': 'session-A', 'status': 'Success', 'serviceCode': '*384#',
            'networkCode': '63902', 'durationInMillis': '12500', 'cost': 'KES 1.00',
            'phoneNumber': '+254700000000', 'text': '1*1*1*1*1',
        }
        for _ in range(2):
            response = client.post(self.url, payload)
            self.assertEqual((response.status_code, response.content), (200, b'OK'))
        event = UssdSessionEvent.objects.get()
        self.assertEqual(event.session_key, prediction.ussd_session_key)
        self.assertEqual((event.status, event.duration_ms, event.cost), ('Success', 12500, 'KES 1.00'))
        self.assertEqual(Prediction.objects.get().pk, prediction.pk)

    def test_json_event_without_prediction(self):
        response = self.client.post(self.url, {'sessionId': 'session-B', 'status': 'Timeout'},
                                    content_type='application/json')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(UssdSessionEvent.objects.get().status, 'Timeout')
        self.assertFalse(Prediction.objects.exists())

    def test_invalid_events_are_not_recorded(self):
        self.assertEqual(self.client.get(self.url).status_code, 405)
        for data in [{'sessionId': ' '}, {'sessionId': 'invalid', 'durationInMillis': -1}]:
            self.assertEqual(self.client.post(self.url, data).status_code, 400)
        self.assertEqual(self.client.post(self.url, '{', content_type='application/json').status_code, 400)
        self.assertFalse(UssdSessionEvent.objects.exists())


class UssdDashboardTests(TestCase):
    url = '/ussd/dashboard/'

    def test_reported_accuracy_and_export(self):
        Prediction.objects.create(mode='indigenous', final_label='Good', actual_outcome='Good')
        for label, actual in [('Good', 'Good'), ('Bad', 'Normal'), ('Good', '')]:
            Prediction.objects.create(mode='ussd', final_label=label, actual_outcome=actual)
        response = self.client.get(self.url)
        self.assertContains(response, '50.0%')
        self.assertEqual(response.context['total'], 3)
        self.assertEqual(response.context['rows'][3]['cells'], [0, 1, 0, 0])
        pending = self.client.get(self.url, {'outcome': 'pending'})
        self.assertIsNone(pending.context['accuracy'])
        export = self.client.get(self.url, {'download': 'csv', 'verdict': 'Good', 'outcome': 'reported'})
        rows = list(csv.DictReader(export.content.decode().splitlines()))
        self.assertEqual([(r['final_label'], r['actual_outcome']) for r in rows], [('Good', 'Good')])
        self.assertNotIn('ussd_session_key', rows[0])
        self.assertNotIn('notes', rows[0])
        self.assertNotIn('phone_number', rows[0])

    def test_access_and_outcome_integrity(self):
        self.assertContains(self.client.get('/'), f'href="{self.url}"')
        record = Prediction.objects.create(mode='ussd', final_label='Good')
        edit_url = reverse('admin:predictor_prediction_change', args=[record.pk])
        self.assertNotContains(self.client.get(self.url), edit_url)
        response = self.client.post(reverse('api_feedback', args=[record.pk]),
                                    {'actual_outcome': 'Bad'}, content_type='application/json')
        self.assertEqual(response.status_code, 404)
        self.client.force_login(get_user_model().objects.create_superuser(username='reviewer'))
        self.assertContains(self.client.get(self.url), edit_url)


class SmsFlowTests(TestCase):
    URL = '/sms/'

    def _post(self, text, message_id='sms-1'):
        return self.client.post(self.URL, data={
            'id': message_id,
            'from': '+256700000000',
            'to': '40404',
            'text': text,
            'linkId': 'test-link',
        })

    def test_parser_accepts_keyword_and_canonicalizes_case(self):
        self.assertEqual(
            parse_prediction_text('fish genya new clear moderate'),
            ('Genya', 'New', 'Clear', 'Moderate'),
        )

    @patch('predictor.sms.send_sms_reply')
    def test_valid_sms_sends_reply_and_logs_prediction(self, mock_send):
        response = self._post('FISH Genya New Clear Moderate')
        self.assertEqual(response.status_code, 200)
        mock_send.assert_called_once()
        self.assertIn('verdict:', mock_send.call_args.args[1])
        self.assertEqual(Prediction.objects.filter(mode='sms').count(), 1)
        sms = SmsMessage.objects.get(provider_message_id='sms-1')
        self.assertEqual(sms.status, 'sent')

    @patch('predictor.sms.send_sms_reply')
    def test_invalid_sms_replies_with_instructions(self, mock_send):
        response = self._post('FISH unknown New Clear Moderate')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Invalid request', mock_send.call_args.args[1])
        self.assertEqual(Prediction.objects.filter(mode='sms').count(), 0)

    @patch('predictor.sms.send_sms_reply')
    def test_duplicate_callback_does_not_send_twice(self, mock_send):
        self._post('FISH Genya New Clear Moderate', message_id='duplicate')
        self._post('FISH Genya New Clear Moderate', message_id='duplicate')
        self.assertEqual(mock_send.call_count, 1)
        self.assertEqual(Prediction.objects.filter(mode='sms').count(), 1)

    @override_settings(
        AFRICASTALKING_API_KEY='test-key',
        AFRICASTALKING_USERNAME='sandbox',
        AFRICASTALKING_SMS_URL='https://example.test/messaging',
        AFRICASTALKING_TIMEOUT=3,
        SMS_SENDER_ID='',
    )
    @patch('predictor.sms.requests.post')
    def test_outbound_request_uses_inbound_shortcode(self, mock_post):
        mock_post.return_value.json.return_value = {'SMSMessageData': {}}
        send_sms_reply(
            '+256700000000', 'Test reply', shortcode='40404', link_id='link-1',
        )
        mock_post.return_value.raise_for_status.assert_called_once()
        kwargs = mock_post.call_args.kwargs
        self.assertEqual(kwargs['headers']['apiKey'], 'test-key')
        self.assertEqual(kwargs['data']['from'], '40404')
        self.assertEqual(kwargs['data']['linkId'], 'link-1')
