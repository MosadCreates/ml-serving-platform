# Populate GCP credentials secret from environment variables
param(
    [string]$AccessKeyId = $env:AWS_ACCESS_KEY_ID,
    [string]$SecretAccessKey = $env:AWS_SECRET_ACCESS_KEY,
    [string]$DbPassword = $env:CLOUDSQL_PASSWORD,
    [string]$GcsBucket = $env:GCS_BUCKET_NAME,
    [string]$CloudSqlConnection = $env:CLOUDSQL_CONNECTION_NAME,
    [string]$SlackWebhook = $env:SLACK_WEBHOOK_URL,
    [string]$PagerdutyKey = $env:PAGERDUTY_ROUTING_KEY,
    [string]$Namespace = "ml-serving"
)

# Validate required fields
if (-not $AccessKeyId -or -not $SecretAccessKey -or -not $DbPassword) {
    Write-Error "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and CLOUDSQL_PASSWORD are required."
    exit 1
}

# Patch the gcp-credentials secret
kubectl patch secret gcp-credentials -n $Namespace -p @"
{
  "data": {
    "access-key-id": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($AccessKeyId)))",
    "secret-access-key": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($SecretAccessKey)))",
    "mlflow-db-user": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('mlflow')))",
    "mlflow-db-password": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($DbPassword)))",
    "mlflow-db-name": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('mlflow')))",
    "gcs-bucket": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($GcsBucket)))",
    "cloudsql-connection-name": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($CloudSqlConnection)))"
  }
}
"@

if ($SlackWebhook) {
    kubectl patch secret alertmanager-secrets -n $Namespace -p @"
{
  "data": {
    "slack-webhook-url": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($SlackWebhook)))"
  }
}
"@
}

if ($PagerdutyKey) {
    kubectl patch secret alertmanager-secrets -n $Namespace -p @"
{
  "data": {
    "pagerduty-routing-key": "$([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($PagerdutyKey)))"
  }
}
"@
}

Write-Host "Secrets populated in namespace '$Namespace'"
