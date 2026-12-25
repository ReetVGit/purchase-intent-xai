# Installation Guide

## 1. Project Requirements

- Python 3.13
- Git
- Docker Desktop (for Docker deployment)
- macOS, Windows, or Linux

## 2. Download the Project

Clone the GitHub repository:

```bash
git clone https://github.com/ReetVGit/purchase-intent-xai.git
cd purchase-intent-xai
python3 -m venv venv
source venv/bin/activate
cat > docs/installation_guide.md <<'EOF'
# Installation Guide

## 1. Project Requirements
- Python 3.13
- Git
- Docker Desktop (for Docker deployment)
- macOS, Windows, or Linux

## 2. Download the Project

    git clone https://github.com/ReetVGit/purchase-intent-xai.git
    cd purchase-intent-xai

## 3. Local Installation

Create a virtual environment:

    python3 -m venv venv

Activate on macOS or Linux:

    source venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    pip install -r requirements.txt

## 4. Run Locally

Start the API:

    uvicorn app.main:app --reload

In a second terminal, activate the environment and start the dashboard:

    streamlit run dashboard/app.py

Dashboard: http://localhost:8501
API: http://localhost:8000
API documentation: http://localhost:8000/docs

## 5. Docker Installation

Start Docker Desktop, then run:

    docker compose up -d --build

Check containers:

    docker compose ps

Stop the application:

    docker compose down

## 6. Run Tests

    python -m pytest -v

## 7. Project Documentation
- Architecture: docs/architecture.md
- Model Card: docs/model_card.md
- User Guide: docs/user_guide.md
