variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "region" {
  description = "GCP region"
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "GCP zone for cluster nodes"
  type        = string
  default     = "us-central1-a"
}

variable "cluster_name" {
  description = "GKE cluster name"
  type        = string
  default     = "ml-serving-cluster"
}

variable "node_machine_type" {
  description = "GKE node machine type"
  type        = string
  default     = "e2-standard-4"
}

variable "node_count" {
  description = "Number of GKE nodes per pool"
  type        = number
  default     = 2
}

variable "gcs_bucket_name" {
  description = "GCS bucket name for MLflow artifacts"
  type        = string
}

variable "artifact_registry_name" {
  description = "Artifact Registry repository name"
  type        = string
  default     = "ml-serving-images"
}

variable "cloudsql_instance_name" {
  description = "Cloud SQL instance name (PostgreSQL for MLflow)"
  type        = string
  default     = "mlflow-backend"
}

variable "cloudsql_db_name" {
  description = "Cloud SQL database name"
  type        = string
  default     = "mlflow"
}

variable "cloudsql_user" {
  description = "Cloud SQL database user"
  type        = string
  default     = "mlflow"
}

variable "cloudsql_password" {
  description = "Cloud SQL database password"
  type        = string
  sensitive   = true
}
