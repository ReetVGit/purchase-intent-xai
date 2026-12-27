# AWS Deployment Guide

## 1. Deployment Status

This project is Docker-ready and prepared for a future AWS deployment.
It has not yet been deployed to AWS.

## 2. Recommended AWS Architecture

The recommended deployment architecture is:

- Amazon ECR: Store API and dashboard Docker images.
- Amazon ECS with Fargate: Run the application containers.
- Application Load Balancer: Route incoming web traffic.
- Amazon CloudWatch: Collect application logs and monitor services.
- AWS IAM: Manage permissions securely.

## 3. Application Components

| Component | Technology | Local Port |
|---|---|---|
| Prediction API | FastAPI | 8000 |
| Analytics Dashboard | Streamlit | 8501 |
| Model | CatBoost | Saved model pipeline |

## 4. Deployment Preparation

Before deployment:

1. Create an AWS account.
2. Install and configure the AWS CLI.
3. Create an Amazon ECR repository for the API.
4. Create an Amazon ECR repository for the dashboard.
5. Build and tag both Docker images.
6. Push the images to Amazon ECR.

## 5. ECS Deployment

1. Create an ECS cluster using AWS Fargate.
2. Create an API task definition using the API image.
3. Create a dashboard task definition using the dashboard image.
4. Configure container ports and environment variables.
5. Configure networking and security groups.
6. Deploy both services.
7. Configure an Application Load Balancer for external access.

The dashboard must be configured with API_URL pointing to the
deployed API endpoint.

## 6. Health Monitoring

The API provides a health endpoint:

GET /health

Expected healthy response:

{
  "status": "healthy",
  "model": "CatBoost"
}

CloudWatch can be used to monitor container logs and application errors.

## 7. Security Considerations

- Use IAM roles instead of hard-coded AWS credentials.
- Keep secrets outside source code.
- Restrict access through security groups.
- Use HTTPS through the Application Load Balancer.
- Avoid exposing internal service ports publicly.

## 8. Future Improvements

- Automate image deployment through GitHub Actions.
- Configure CloudWatch alarms.
- Add autoscaling for ECS services.
- Store model artifacts in Amazon S3.
- Monitor prediction latency and application availability.

## 9. Current Limitations

This document describes the planned AWS deployment architecture.
Actual AWS deployment, cloud monitoring, and production validation
remain future implementation tasks.
