from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('predictor', '0001_initial'),
    ]

    operations = [
        migrations.AlterField(
            model_name='prediction',
            name='mode',
            field=models.CharField(
                choices=[
                    ('indigenous', 'Indigenous'),
                    ('integrated', 'Integrated'),
                    ('ensemble', 'Ensemble'),
                    ('api', 'API'),
                    ('sms', 'SMS'),
                ],
                db_index=True,
                max_length=16,
            ),
        ),
        migrations.CreateModel(
            name='SmsMessage',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False)),
                ('created_at', models.DateTimeField(auto_now_add=True, db_index=True)),
                ('provider_message_id', models.CharField(max_length=128, unique=True)),
                ('phone_number', models.CharField(db_index=True, max_length=32)),
                ('shortcode', models.CharField(blank=True, default='', max_length=32)),
                ('inbound_text', models.TextField()),
                ('reply_text', models.TextField(blank=True, default='')),
                ('status', models.CharField(choices=[('received', 'Received'), ('sent', 'Reply sent'), ('failed', 'Reply failed')], db_index=True, default='received', max_length=16)),
                ('error', models.TextField(blank=True, default='')),
            ],
            options={
                'ordering': ['-created_at'],
            },
        ),
    ]