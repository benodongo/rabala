from django.contrib import admin

from .models import Prediction, SmsMessage, UssdSessionEvent


@admin.register(UssdSessionEvent)
class UssdSessionEventAdmin(admin.ModelAdmin):
    list_display = ('received_at', 'service_code', 'network_code', 'status', 'duration_ms', 'cost')
    list_filter = ('received_at', 'status')
    readonly_fields = list_display + ('session_key',)

    def has_add_permission(self, request):
        return False


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = (
        'created_at', 'mode', 'final_label', 'ik_label',
        'risk_score', 'latitude', 'longitude', 'actual_outcome',
    )
    list_filter = ('mode', 'final_label', 'actual_outcome')
    search_fields = ('wind_type', 'moon_phase', 'notes')
    readonly_fields = (
        'created_at', 'mode', 'wind_type', 'moon_phase', 'cloud_condition',
        'body_temperature', 'latitude', 'longitude', 'sci_temp',
        'sci_precipitation', 'sci_wind_speed', 'sci_humidity', 'ik_label',
        'final_label', 'risk_score', 'probabilities', 'model_version',
        'expected_wind', 'expected_rain', 'advisory',
    )
    fields = readonly_fields + ('actual_outcome', 'notes')


@admin.register(SmsMessage)
class SmsMessageAdmin(admin.ModelAdmin):
    list_display = ('created_at', 'phone_number', 'shortcode', 'status')
    list_filter = ('status', 'shortcode')
    search_fields = ('provider_message_id', 'phone_number', 'inbound_text')
    readonly_fields = (
        'created_at', 'provider_message_id', 'phone_number', 'shortcode',
        'inbound_text', 'reply_text', 'status', 'error',
    )
