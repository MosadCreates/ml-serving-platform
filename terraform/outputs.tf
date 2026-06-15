output "cluster_name" {
  value       = google_container_cluster.primary.name
  description = "GKE cluster name"
}

output "cluster_endpoint" {
  value       = google_container_cluster.primary.endpoint
  description = "GKE cluster API endpoint"
}

output "gcs_bucket" {
  value       = google_storage_bucket.mlflow_artifacts.name
  description = "GCS bucket for MLflow artifacts"
}

output "artifact_registry" {
  value       = google_artifact_registry_repository.ml_serving.name
  description = "Artifact Registry repository for Docker images"
}

output "cloudsql_connection_name" {
  value       = google_sql_database_instance.mlflow.connection_name
  description = "Cloud SQL connection name for sidecar proxy"
}

output "service_account_email" {
  value       = google_service_account.ml_serving_workload.email
  description = "Workload Identity service account email"
}

output "kubernetes_namespace" {
  value       = kubernetes_namespace.ml_serving.metadata[0].name
  description = "Kubernetes namespace"
}

output "get_credentials_command" {
  value       = "gcloud container clusters get-credentials ${google_container_cluster.primary.name} --zone ${google_container_cluster.primary.location} --project ${var.project_id}"
  description = "Command to configure kubectl"
}
