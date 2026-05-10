# Infra — boilerplate only

**I did not run `terraform apply` or test this in AWS.** This folder is a minimal skeleton so reviewers can see *intent* (ECR, S3, secrets, IAM, logs). It is **not** production-ready.

**Files actually present:** `versions.tf`, `variables.tf`, `main.tf`, `outputs.tf`.

There is **no** VPC, ALB, or ECS service here — those would need extra modules or resources if you extend this later.
