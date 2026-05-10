output "ecr_repository_url" {
  description = "Push images here; CI uses this in the deploy step."
  value       = aws_ecr_repository.this.repository_url
}

output "model_bucket_name" {
  description = "S3 bucket holding the canonical trained model bundles."
  value       = aws_s3_bucket.models.bucket
}

output "monitoring_bucket_name" {
  description = "S3 bucket capturing prediction logs + drift records."
  value       = aws_s3_bucket.monitoring.bucket
}

output "log_group_name" {
  description = "CloudWatch log group ECS tasks ship logs to."
  value       = aws_cloudwatch_log_group.ecs.name
}

output "llm_api_key_secret_arn" {
  description = "ARN of the Secrets Manager entry holding the LLM API key."
  value       = aws_secretsmanager_secret.llm_api_key.arn
}
