from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [('predictor', '0003_ussd_predictions')]

    operations = [
        migrations.CreateModel(
            name='UssdSessionEvent',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('session_key', models.CharField(editable=False, max_length=64, unique=True)),
                ('received_at', models.DateTimeField(auto_now_add=True, db_index=True)),
                ('service_code', models.CharField(blank=True, max_length=64)),
                ('network_code', models.CharField(blank=True, max_length=32)),
                ('status', models.CharField(blank=True, max_length=128)),
                ('duration_ms', models.PositiveBigIntegerField(blank=True, null=True)),
                ('cost', models.CharField(blank=True, max_length=64)),
            ],
            options={'ordering': ['-received_at'], 'verbose_name': 'USSD session event'},
        ),
    ]
