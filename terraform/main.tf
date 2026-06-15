terraform {
  backend "gcs" {
    # prefix = "terraform/state"
  }
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.33"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# ---------------------------------------------------------------------------
# GCS bucket — MLflow artifact store
# ---------------------------------------------------------------------------
resource "google_storage_bucket" "mlflow_artifacts" {
  name          = var.gcs_bucket_name
  location      = var.region
  storage_class = "STANDARD"
  versioning {
    enabled = true
  }
  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "Delete"
    }
  }
  uniform_bucket_level_access = true
}

# ---------------------------------------------------------------------------
# Artifact Registry — Docker image storage
# ---------------------------------------------------------------------------
resource "google_artifact_registry_repository" "ml_serving" {
  location      = var.region
  repository_id = var.artifact_registry_name
  description   = "Docker images for ML serving platform"
  format        = "DOCKER"
  mode          = "STANDARD_REPOSITORY"
}

# ---------------------------------------------------------------------------
# Cloud SQL — PostgreSQL for MLflow backend store
# ---------------------------------------------------------------------------
resource "google_sql_database_instance" "mlflow" {
  name             = var.cloudsql_instance_name
  database_version = "POSTGRES_16"
  region           = var.region

  settings {
    tier              = "db-custom-1-3840"
    availability_type = "ZONAL"
    disk_type         = "SSD"
    disk_size         = 20

    ip_configuration {
      ipv4_enabled    = true
      private_network = google_compute_network.vpc.id
    }

    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = true
      start_time                     = "03:00"
    }
  }
  deletion_protection = false
}

resource "google_sql_database" "mlflow" {
  name     = var.cloudsql_db_name
  instance = google_sql_database_instance.mlflow.name
}

resource "google_sql_user" "mlflow" {
  name     = var.cloudsql_user
  instance = google_sql_database_instance.mlflow.name
  password = var.cloudsql_password
}

# ---------------------------------------------------------------------------
# VPC — network for GKE and Cloud SQL
# ---------------------------------------------------------------------------
resource "google_compute_network" "vpc" {
  name                    = "${var.cluster_name}-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "subnet" {
  name          = "${var.cluster_name}-subnet"
  ip_cidr_range = "10.0.0.0/16"
  region        = var.region
  network       = google_compute_network.vpc.id

  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = "10.1.0.0/16"
  }
  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = "10.2.0.0/20"
  }
}

# ---------------------------------------------------------------------------
# GKE cluster
# ---------------------------------------------------------------------------
resource "google_container_cluster" "primary" {
  name     = var.cluster_name
  location = var.zone

  remove_default_node_pool = true
  initial_node_count       = var.node_count

  network    = google_compute_subnetwork.subnet.network
  subnetwork = google_compute_subnetwork.subnet.name

  ip_allocation_policy {
    cluster_secondary_range_name  = google_compute_subnetwork.subnet.secondary_ip_range[0].range_name
    services_secondary_range_name = google_compute_subnetwork.subnet.secondary_ip_range[1].range_name
  }

  monitoring_config {
    enable_components = ["SYSTEM_COMPONENTS", "APISERVER", "CONTROLLER_MANAGER", "SCHEDULER"]
    managed_prometheus {
      enabled = true
    }
  }

  logging_config {
    enable_components = ["SYSTEM_COMPONENTS", "APISERVER", "CONTROLLER_MANAGER", "SCHEDULER", "WORKLOADS"]
  }

  addons_config {
    horizontal_pod_autoscaling {
      disabled = false
    }
    http_load_balancing {
      disabled = false
    }
    gce_persistent_disk_csi_driver {
      enabled = true
    }
  }

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  master_auth {
    client_certificate_config {
      issue_client_certificate = false
    }
  }
}

resource "google_container_node_pool" "primary_nodes" {
  name       = "primary-node-pool"
  cluster    = google_container_cluster.primary.name
  location   = var.zone
  node_count = var.node_count

  node_config {
    machine_type    = var.node_machine_type
    disk_size_gb    = 50
    disk_type       = "pd-standard"
    image_type      = "COS_CONTAINERD"
    oauth_scopes    = [
      "https://www.googleapis.com/auth/cloud-platform",
    ]
    workload_meta_config = "GKE_METADATA"

    labels = {
      role = "ml-serving"
    }
    tags = ["ml-serving"]
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }

  autoscaling {
    min_node_count = 1
    max_node_count = 5
  }
}

# ---------------------------------------------------------------------------
# Kubernetes provider — uses cluster from above
# ---------------------------------------------------------------------------
provider "kubernetes" {
  host                   = "https://${google_container_cluster.primary.endpoint}"
  cluster_ca_certificate = base64decode(google_container_cluster.primary.master_auth[0].cluster_ca_certificate)
  token                  = data.google_client_config.default.access_token
}

data "google_client_config" "default" {}

# ---------------------------------------------------------------------------
# Kubernetes namespace
# ---------------------------------------------------------------------------
resource "kubernetes_namespace" "ml_serving" {
  metadata {
    name = "ml-serving"
  }
}

# ---------------------------------------------------------------------------
# Kubernetes configmap — configuration files
# ---------------------------------------------------------------------------
resource "kubernetes_config_map" "serving_config" {
  metadata {
    name      = "serving-config"
    namespace = kubernetes_namespace.ml_serving.metadata[0].name
  }
  data = {
    "serving.yaml"    = file("${path.module}/../configs/serving.yaml")
    "ab_testing.yaml" = file("${path.module}/../configs/ab_testing.yaml")
  }
}

resource "kubernetes_config_map" "drift_config" {
  metadata {
    name      = "drift-config"
    namespace = kubernetes_namespace.ml_serving.metadata[0].name
  }
  data = {
    "drift.yaml"       = file("${path.module}/../configs/drift.yaml")
    "retraining.yaml"  = file("${path.module}/../configs/retraining.yaml")
  }
}

resource "kubernetes_config_map" "monitoring_config" {
  metadata {
    name      = "monitoring-config"
    namespace = kubernetes_namespace.ml_serving.metadata[0].name
  }
  data = {
    "prometheus.yml"    = file("${path.module}/../monitoring/prometheus.yml")
    "alerts.yml"        = file("${path.module}/../monitoring/alerts.yml")
    "alertmanager.yml"  = file("${path.module}/../monitoring/alertmanager.yml")
  }
}

# ---------------------------------------------------------------------------
# GCP Service Account for workload identity (injected via secret for brevity)
# ---------------------------------------------------------------------------
resource "google_service_account" "ml_serving_workload" {
  account_id   = "ml-serving-workload"
  display_name = "ML Serving Workload Identity"
}

resource "google_project_iam_member" "ml_serving_gcs" {
  project = var.project_id
  role    = "roles/storage.objectAdmin"
  member  = "serviceAccount:${google_service_account.ml_serving_workload.email}"
}

resource "google_project_iam_member" "ml_serving_cloudsql" {
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = "serviceAccount:${google_service_account.ml_serving_workload.email}"
}

resource "google_project_iam_member" "ml_serving_artifactregistry" {
  project = var.project_id
  role    = "roles/artifactregistry.reader"
  member  = "serviceAccount:${google_service_account.ml_serving_workload.email}"
}

resource "google_service_account_iam_member" "ml_serving_wi" {
  service_account_id = google_service_account.ml_serving_workload.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${var.project_id}.svc.id.goog[ml-serving/ml-serving-sa]"
}
