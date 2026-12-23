import csv

from django import forms
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import permission_required
from django.core.paginator import Paginator
from django.db.models import Count
from django.http import HttpResponse
from django.shortcuts import render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from .models import Prediction


class DashboardFilters(forms.Form):
    start = forms.DateField(required=False, widget=forms.DateInput(attrs={'type': 'date'}))
    end = forms.DateField(required=False, widget=forms.DateInput(attrs={'type': 'date'}))
    verdict = forms.ChoiceField(required=False, choices=[('', 'All verdicts'), *Prediction.LABEL_CHOICES])
    outcome = forms.ChoiceField(required=False, choices=[
        ('', 'All records'), ('reported', 'Reported'), ('pending', 'Pending'),
    ])

    def clean(self):
        data = super().clean()
        if data.get('start') and data.get('end') and data['start'] > data['end']:
            raise forms.ValidationError('Start date must not be after end date.')
        return data


def _export(records):
    fields = (
        'id', 'created_at', 'mode', 'model_version', 'wind_type', 'moon_phase',
        'cloud_condition', 'body_temperature', 'final_label', 'risk_score',
        'expected_wind', 'expected_rain', 'advisory', 'actual_outcome',
    )
    response = HttpResponse(content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = 'attachment; filename="ussd-predictions.csv"'
    writer = csv.writer(response)
    writer.writerow(fields)
    writer.writerows(records.values_list(*fields).iterator())
    return response


@never_cache
@staff_member_required
@permission_required('predictor.view_prediction', raise_exception=True)
@require_GET
def ussd_dashboard(request):
    form = DashboardFilters(request.GET)
    if not form.is_valid():
        return render(request, 'ussd_dashboard.html', {'form': form}, status=400)

    filters = form.cleaned_data
    records = Prediction.objects.filter(mode='ussd').order_by('-created_at', '-pk')
    if filters['start']:
        records = records.filter(created_at__date__gte=filters['start'])
    if filters['end']:
        records = records.filter(created_at__date__lte=filters['end'])
    if filters['verdict']:
        records = records.filter(final_label=filters['verdict'])
    if filters['outcome'] == 'reported':
        records = records.exclude(actual_outcome='')
    elif filters['outcome'] == 'pending':
        records = records.filter(actual_outcome='')
    if request.GET.get('download') == 'csv':
        return _export(records)

    labels = [label for label, _ in Prediction.LABEL_CHOICES]
    groups = records.order_by().values_list('final_label', 'actual_outcome').annotate(Count('pk'))
    counts = {(pred, actual): n for pred, actual, n in groups}
    total = sum(counts.values())
    reported = sum(n for (_, actual), n in counts.items() if actual)
    correct = sum(counts.get((label, label), 0) for label in labels)
    rows = []
    for label in labels:
        cells = [counts.get((label, actual), 0) for actual in labels]
        number = sum(cells) + counts.get((label, ''), 0)
        rows.append({
            'label': label, 'cells': cells, 'number': number,
            'share': round(100 * number / total, 1) if total else 0,
        })
    return render(request, 'ussd_dashboard.html', {
        'form': form, 'labels': labels, 'rows': rows, 'total': total,
        'reported': reported, 'correct': correct, 'pending': total - reported,
        'accuracy': 100 * correct / reported if reported else None,
        'page': Paginator(records, 25).get_page(request.GET.get('page')),
    })
