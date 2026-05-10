terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.50"
    }
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Project     = "claim-approval-agent"
      Environment = var.env
      ManagedBy   = "terraform"
      Owner       = "ml-platform"
    }
  }
}
