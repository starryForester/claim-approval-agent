variable "env" {
  description = "Deployment environment (dev / staging / prod)."
  type        = string
}

variable "region" {
  description = "AWS region."
  type        = string
  default     = "eu-west-1"
}

variable "image_tag" {
  description = "ECR image tag to deploy (usually the git SHA)."
  type        = string
}

variable "service_name" {
  description = "Logical service name."
  type        = string
  default     = "claim-approval-agent"
}

variable "task_cpu" {
  description = "Fargate task CPU units (256 / 512 / 1024 / 2048 / 4096)."
  type        = number
  default     = 1024
}

variable "task_memory_mb" {
  description = "Fargate task memory in MiB."
  type        = number
  default     = 2048
}

variable "desired_count" {
  description = "Number of ECS tasks per service."
  type        = number
  default     = 2
}

variable "alarm_email" {
  description = "Email address that receives drift / error-rate alarms."
  type        = string
  default     = null
}
