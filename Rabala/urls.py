"""URL configuration for Rabala project."""
from django.contrib import admin
from django.urls import path

from predictor import api, dashboard, sms, ussd, views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.landing, name='landing'),
    path('indigenous/', views.indigenous_prediction, name='indigenous'),
    path('integrated/', views.integrated_prediction, name='integrated'),
    path('ensemble/', views.ensemble_prediction, name='ensemble'),
    path('about/', views.about, name='about'),
    path('how-it-works/', views.how_it_works, name='how_it_works'),

    # JSON / monitoring endpoints.
    path('api/predict/', api.predict_api, name='api_predict'),
    path('api/feedback/<int:prediction_id>/', api.feedback_api, name='api_feedback'),
    path('healthz/', api.healthz, name='healthz'),

    # USSD gateway callback (Africa's Talking-compatible).
    path('ussd/', ussd.ussd_callback, name='ussd_callback'),
    path('ussd/events/', ussd.ussd_events, name='ussd_events'),
    path('ussd/dashboard/', dashboard.ussd_dashboard, name='ussd_dashboard'),

    # Shared-shortcode inbound SMS callback (Africa's Talking-compatible).
    path('sms/', sms.sms_callback, name='sms_callback'),
]
