from django.db import models


class Prediction(models.Model):
    MODE_CHOICES = [
        ('indigenous', 'Indigenous'),
        ('integrated', 'Integrated'),
        ('ensemble',   'Ensemble'),
        ('api',        'API'),
        ('sms',        'SMS'),
        ('ussd',       'USSD'),
    ]

    LABEL_CHOICES = [
        ('Good',   'Good'),
        ('Normal', 'Normal'),
        ('Risky',  'Risky'),
        ('Bad',    'Bad'),
    ]

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    mode = models.CharField(max_length=16, choices=MODE_CHOICES, db_index=True)

    wind_type        = models.CharField(max_length=32)
    moon_phase       = models.CharField(max_length=32)
    cloud_condition  = models.CharField(max_length=32)
    body_temperature = models.CharField(max_length=32)
    ussd_session_key = models.CharField(max_length=64, unique=True, null=True, editable=False)
    expected_wind = models.CharField(max_length=64, blank=True)
    expected_rain = models.CharField(max_length=64, blank=True)
    advisory = models.CharField(max_length=128, blank=True)

    latitude  = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)

    sci_temp          = models.FloatField(null=True, blank=True)
    sci_precipitation = models.FloatField(null=True, blank=True)
    sci_wind_speed    = models.FloatField(null=True, blank=True)
    sci_humidity      = models.FloatField(null=True, blank=True)

    ik_label       = models.CharField(max_length=16, blank=True, default='')
    final_label    = models.CharField(max_length=16, choices=LABEL_CHOICES, db_index=True)
    risk_score     = models.FloatField(null=True, blank=True)
    probabilities  = models.JSONField(null=True, blank=True)
    model_version  = models.CharField(max_length=64, blank=True, default='')

    actual_outcome = models.CharField(
        max_length=16, choices=LABEL_CHOICES, blank=True, default='',
        help_text="Reported outcome from the fisherman (optional feedback).",
    )
    notes = models.TextField(blank=True, default='')

    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['mode', 'created_at']),
        ]

    def __str__(self):
        return f"{self.mode}:{self.final_label} @ {self.created_at:%Y-%m-%d %H:%M}"


class UssdSessionEvent(models.Model):
    session_key = models.CharField(max_length=64, unique=True, editable=False)
    received_at = models.DateTimeField(auto_now_add=True, db_index=True)
    service_code = models.CharField(max_length=64, blank=True)
    network_code = models.CharField(max_length=32, blank=True)
    status = models.CharField(max_length=128, blank=True)
    duration_ms = models.PositiveBigIntegerField(null=True, blank=True)
    cost = models.CharField(max_length=64, blank=True)

    class Meta:
        ordering = ['-received_at']
        verbose_name = 'USSD session event'


class SmsMessage(models.Model):
    STATUS_CHOICES = [
        ('received', 'Received'),
        ('sent', 'Reply sent'),
        ('failed', 'Reply failed'),
    ]

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    provider_message_id = models.CharField(max_length=128, unique=True)
    phone_number = models.CharField(max_length=32, db_index=True)
    shortcode = models.CharField(max_length=32, blank=True, default='')
    inbound_text = models.TextField()
    reply_text = models.TextField(blank=True, default='')
    status = models.CharField(
        max_length=16, choices=STATUS_CHOICES, default='received', db_index=True,
    )
    error = models.TextField(blank=True, default='')

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.phone_number}: {self.status} @ {self.created_at:%Y-%m-%d %H:%M}"
