# AiCAR Project Makefile
# Convenient commands for development, training, and deployment

# Variables
PYTHON := python
PIP := pip
PYTEST := pytest
STREAMLIT := streamlit
DOCKER := docker

# Project directories
SRC_DIR := src
APP_DIR := app
TESTS_DIR := tests
DATA_DIR := data
ARTIFACTS_DIR := artifacts
REPORTS_DIR := reports
RUNS_DIR := runs

# Default target
.DEFAULT_GOAL := help

# Colors for output
RED := \033[0;31m
GREEN := \033[0;32m
YELLOW := \033[0;33m
BLUE := \033[0;34m
NC := \033[0m # No Color

##@ Help
.PHONY: help
help: ## Display this help message
	@echo "$(BLUE)AiCAR Project - Available Commands$(NC)"
	@echo ""
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make $(BLUE)<target>$(NC)\n"} /^[a-zA-Z_0-9-]+:.*?##/ { printf "  $(BLUE)%-20s$(NC) %s\n", $$1, $$2 } /^##@/ { printf "\n$(YELLOW)%s$(NC)\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Environment Setup
.PHONY: venv
venv: ## Create virtual environment
	@echo "$(GREEN)Creating virtual environment...$(NC)"
	$(PYTHON) -m venv venv
	@echo "$(YELLOW)Activate with: source venv/bin/activate (Linux/Mac) or venv\\Scripts\\activate (Windows)$(NC)"

.PHONY: install
install: ## Install project dependencies
	@echo "$(GREEN)Installing dependencies...$(NC)"
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "$(GREEN)Dependencies installed successfully!$(NC)"

.PHONY: install-dev
install-dev: install ## Install development dependencies
	@echo "$(GREEN)Installing development dependencies...$(NC)"
	$(PIP) install pytest pytest-cov black flake8 mypy jupyter notebook
	@echo "$(GREEN)Development dependencies installed!$(NC)"

.PHONY: setup
setup: venv install ## Complete environment setup
	@echo "$(GREEN)Environment setup complete!$(NC)"
	@echo "$(YELLOW)Don't forget to activate your virtual environment$(NC)"

##@ Data Management
.PHONY: download-data
download-data: ## Download datasets from Roboflow
	@echo "$(GREEN)Downloading datasets...$(NC)"
	$(PYTHON) $(SRC_DIR)/data_prep.py --download-only
	@echo "$(GREEN)Datasets downloaded successfully!$(NC)"

.PHONY: prepare-data
prepare-data: ## Prepare and preprocess datasets
	@echo "$(GREEN)Preparing datasets...$(NC)"
	$(PYTHON) $(SRC_DIR)/data_prep.py --prepare
	@echo "$(GREEN)Data preparation complete!$(NC)"

.PHONY: setup-data
setup-data: download-data prepare-data ## Download and prepare all data
	@echo "$(GREEN)Data setup complete!$(NC)"

##@ Training
.PHONY: train
train: ## Train the baseline model
	@echo "$(GREEN)Training baseline model...$(NC)"
	$(PYTHON) $(SRC_DIR)/train.py --model-type baseline
	@echo "$(GREEN)Training complete! Check $(ARTIFACTS_DIR)/baseline.pt$(NC)"

.PHONY: train-improved
train-improved: ## Train the improved model
	@echo "$(GREEN)Training improved model...$(NC)"
	$(PYTHON) $(SRC_DIR)/train.py --model-type improved
	@echo "$(GREEN)Training complete! Check $(ARTIFACTS_DIR)/improved.pt$(NC)"

.PHONY: train-all
train-all: train train-improved ## Train both baseline and improved models
	@echo "$(GREEN)All models trained successfully!$(NC)"

.PHONY: resume-training
resume-training: ## Resume training from checkpoint
	@echo "$(GREEN)Resuming training...$(NC)"
	$(PYTHON) $(SRC_DIR)/train.py --resume

##@ Evaluation
.PHONY: eval
eval: ## Evaluate the best model
	@echo "$(GREEN)Evaluating model...$(NC)"
	$(PYTHON) $(SRC_DIR)/evaluate.py --model-path $(ARTIFACTS_DIR)/best.pt
	@echo "$(GREEN)Evaluation complete! Check $(REPORTS_DIR)/$(NC)"

.PHONY: eval-baseline
eval-baseline: ## Evaluate baseline model
	@echo "$(GREEN)Evaluating baseline model...$(NC)"
	$(PYTHON) $(SRC_DIR)/evaluate.py --model-path $(ARTIFACTS_DIR)/baseline.pt

.PHONY: eval-improved
eval-improved: ## Evaluate improved model
	@echo "$(GREEN)Evaluating improved model...$(NC)"
	$(PYTHON) $(SRC_DIR)/evaluate.py --model-path $(ARTIFACTS_DIR)/improved.pt

.PHONY: eval-all
eval-all: eval-baseline eval-improved ## Evaluate all models
	@echo "$(GREEN)All models evaluated!$(NC)"

##@ Inference
.PHONY: infer
infer: ## Run inference on a single image (requires IMG variable)
	@if [ -z "$(IMG)" ]; then \
		echo "$(RED)Error: Please specify IMG variable$(NC)"; \
		echo "$(YELLOW)Usage: make infer IMG=path/to/image.jpg$(NC)"; \
		exit 1; \
	fi
	@echo "$(GREEN)Running inference on $(IMG)...$(NC)"
	$(PYTHON) $(SRC_DIR)/infer.py --img "$(IMG)"

.PHONY: infer-batch
infer-batch: ## Run batch inference on directory (requires DIR variable)
	@if [ -z "$(DIR)" ]; then \
		echo "$(RED)Error: Please specify DIR variable$(NC)"; \
		echo "$(YELLOW)Usage: make infer-batch DIR=path/to/images/$(NC)"; \
		exit 1; \
	fi
	@echo "$(GREEN)Running batch inference on $(DIR)...$(NC)"
	$(PYTHON) $(SRC_DIR)/infer.py --dir "$(DIR)" --output batch_results.json

.PHONY: infer-explain
infer-explain: ## Run inference with explanations (requires IMG variable)
	@if [ -z "$(IMG)" ]; then \
		echo "$(RED)Error: Please specify IMG variable$(NC)"; \
		echo "$(YELLOW)Usage: make infer-explain IMG=path/to/image.jpg$(NC)"; \
		exit 1; \
	fi
	@echo "$(GREEN)Running inference with explanations on $(IMG)...$(NC)"
	$(PYTHON) $(SRC_DIR)/infer.py --img "$(IMG)" --explain --output-dir explanations/

##@ Demo and UI
.PHONY: demo
demo: ## Launch Streamlit demo application
	@echo "$(GREEN)Launching Streamlit demo...$(NC)"
	@echo "$(YELLOW)Demo will be available at http://localhost:8501$(NC)"
	$(STREAMLIT) run $(APP_DIR)/demo.py

.PHONY: demo-public
demo-public: ## Launch Streamlit demo with public access
	@echo "$(GREEN)Launching public Streamlit demo...$(NC)"
	@echo "$(YELLOW)Demo will be available on your network$(NC)"
	$(STREAMLIT) run $(APP_DIR)/demo.py --server.address 0.0.0.0

##@ Testing
.PHONY: test
test: ## Run smoke tests
	@echo "$(GREEN)Running smoke tests...$(NC)"
	$(PYTHON) -m pytest $(TESTS_DIR)/test_smoke.py -v

.PHONY: test-verbose
test-verbose: ## Run tests with verbose output
	@echo "$(GREEN)Running tests with verbose output...$(NC)"
	$(PYTHON) -m pytest $(TESTS_DIR)/ -v -s

.PHONY: test-coverage
test-coverage: ## Run tests with coverage report
	@echo "$(GREEN)Running tests with coverage...$(NC)"
	$(PYTHON) -m pytest $(TESTS_DIR)/ --cov=$(SRC_DIR) --cov-report=html --cov-report=term
	@echo "$(YELLOW)Coverage report available at htmlcov/index.html$(NC)"

##@ Code Quality
.PHONY: format
format: ## Format code with black
	@echo "$(GREEN)Formatting code...$(NC)"
	black $(SRC_DIR)/ $(APP_DIR)/ $(TESTS_DIR)/
	@echo "$(GREEN)Code formatted successfully!$(NC)"

.PHONY: lint
lint: ## Lint code with flake8
	@echo "$(GREEN)Linting code...$(NC)"
	flake8 $(SRC_DIR)/ $(APP_DIR)/ $(TESTS_DIR)/ --max-line-length=88 --extend-ignore=E203,W503

.PHONY: type-check
type-check: ## Type check with mypy
	@echo "$(GREEN)Type checking...$(NC)"
	mypy $(SRC_DIR)/ --ignore-missing-imports

.PHONY: quality
quality: format lint type-check ## Run all code quality checks
	@echo "$(GREEN)All quality checks passed!$(NC)"

##@ Docker
.PHONY: docker-build
docker-build: ## Build Docker image
	@echo "$(GREEN)Building Docker image...$(NC)"
	$(DOCKER) build -t aicar:latest -f docker/Dockerfile .
	@echo "$(GREEN)Docker image built successfully!$(NC)"

.PHONY: docker-run
docker-run: ## Run Docker container
	@echo "$(GREEN)Running Docker container...$(NC)"
	$(DOCKER) run -p 8501:8501 -v $(PWD)/artifacts:/app/artifacts aicar:latest

.PHONY: docker-run-gpu
docker-run-gpu: ## Run Docker container with GPU support
	@echo "$(GREEN)Running Docker container with GPU...$(NC)"
	$(DOCKER) run --gpus all -p 8501:8501 -v $(PWD)/artifacts:/app/artifacts aicar:latest

.PHONY: docker-shell
docker-shell: ## Open shell in Docker container
	@echo "$(GREEN)Opening shell in Docker container...$(NC)"
	$(DOCKER) run -it --entrypoint /bin/bash aicar:latest

##@ Cleanup
.PHONY: clean
clean: ## Clean temporary files and caches
	@echo "$(GREEN)Cleaning temporary files...$(NC)"
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf .mypy_cache/
	@echo "$(GREEN)Cleanup complete!$(NC)"

.PHONY: clean-data
clean-data: ## Clean downloaded and processed data
	@echo "$(YELLOW)Warning: This will delete all data in $(DATA_DIR)/$(NC)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo ""; \
		echo "$(GREEN)Cleaning data directory...$(NC)"; \
		rm -rf $(DATA_DIR)/*; \
		echo "$(GREEN)Data directory cleaned!$(NC)"; \
	else \
		echo ""; \
		echo "$(YELLOW)Cancelled.$(NC)"; \
	fi

.PHONY: clean-artifacts
clean-artifacts: ## Clean model artifacts and checkpoints
	@echo "$(YELLOW)Warning: This will delete all models in $(ARTIFACTS_DIR)/$(NC)"
	@read -p "Are you sure? [y/N] " -n 1 -r; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		echo ""; \
		echo "$(GREEN)Cleaning artifacts directory...$(NC)"; \
		rm -rf $(ARTIFACTS_DIR)/*; \
		echo "$(GREEN)Artifacts directory cleaned!$(NC)"; \
	else \
		echo ""; \
		echo "$(YELLOW)Cancelled.$(NC)"; \
	fi

.PHONY: clean-all
clean-all: clean clean-data clean-artifacts ## Clean everything (use with caution!)
	@echo "$(GREEN)Complete cleanup finished!$(NC)"

##@ Utilities
.PHONY: dirs
dirs: ## Create necessary project directories
	@echo "$(GREEN)Creating project directories...$(NC)"
	mkdir -p $(DATA_DIR)/cleanliness/clean
	mkdir -p $(DATA_DIR)/cleanliness/dirty
	mkdir -p $(DATA_DIR)/integrity/intact
	mkdir -p $(DATA_DIR)/integrity/damaged
	mkdir -p $(ARTIFACTS_DIR)
	mkdir -p $(REPORTS_DIR)
	mkdir -p $(RUNS_DIR)
	mkdir -p logs
	mkdir -p temp_explanations
	@echo "$(GREEN)Directories created successfully!$(NC)"

.PHONY: status
status: ## Show project status
	@echo "$(BLUE)AiCAR Project Status$(NC)"
	@echo ""
	@echo "$(YELLOW)Environment:$(NC)"
	@$(PYTHON) --version 2>/dev/null || echo "  Python: Not found"
	@$(PIP) --version 2>/dev/null || echo "  Pip: Not found"
	@echo ""
	@echo "$(YELLOW)Project Structure:$(NC)"
	@ls -la | head -10
	@echo ""
	@echo "$(YELLOW)Data Directory:$(NC)"
	@if [ -d "$(DATA_DIR)" ]; then \
		echo "  Data directory exists"; \
		du -sh $(DATA_DIR)/* 2>/dev/null || echo "  No data found"; \
	else \
		echo "  Data directory not found"; \
	fi
	@echo ""
	@echo "$(YELLOW)Model Artifacts:$(NC)"
	@if [ -d "$(ARTIFACTS_DIR)" ]; then \
		echo "  Artifacts directory exists"; \
		ls -lh $(ARTIFACTS_DIR)/*.pt 2>/dev/null || echo "  No models found"; \
	else \
		echo "  Artifacts directory not found"; \
	fi

.PHONY: notebook
notebook: ## Launch Jupyter notebook
	@echo "$(GREEN)Launching Jupyter notebook...$(NC)"
	jupyter notebook

##@ Quick Start
.PHONY: quickstart
quickstart: setup dirs ## Complete project setup for new users
	@echo "$(GREEN)Quick start setup complete!$(NC)"
	@echo ""
	@echo "$(YELLOW)Next steps:$(NC)"
	@echo "  1. Activate virtual environment: source venv/bin/activate"
	@echo "  2. Download data: make setup-data"
	@echo "  3. Train model: make train"
	@echo "  4. Run demo: make demo"
	@echo ""
	@echo "$(BLUE)For help: make help$(NC)"

##@ CI/CD
.PHONY: ci
ci: install-dev quality test ## Run CI pipeline locally
	@echo "$(GREEN)CI pipeline completed successfully!$(NC)"

.PHONY: build-check
build-check: ## Check if project can be built
	@echo "$(GREEN)Checking build requirements...$(NC)"
	$(PYTHON) -c "import sys; print(f'Python version: {sys.version}')"
	$(PIP) check
	@echo "$(GREEN)Build check passed!$(NC)"

# Example usage targets
.PHONY: example-train
example-train: ## Example: Complete training workflow
	@echo "$(BLUE)Example: Complete Training Workflow$(NC)"
	@echo "$(YELLOW)This will run the complete training pipeline$(NC)"
	make setup-data
	make train
	make eval
	@echo "$(GREEN)Training workflow complete!$(NC)"

.PHONY: example-inference
example-inference: ## Example: Run inference on sample image
	@echo "$(BLUE)Example: Inference Workflow$(NC)"
	@echo "$(YELLOW)Make sure you have a trained model and sample image$(NC)"
	@echo "Usage: make example-inference IMG=path/to/your/image.jpg"
	@if [ -n "$(IMG)" ]; then \
		make infer-explain IMG="$(IMG)"; \
	else \
		echo "$(RED)Please provide IMG variable$(NC)"; \
	fi

# Help for specific workflows
.PHONY: help-training
help-training: ## Show training workflow help
	@echo "$(BLUE)Training Workflow Help$(NC)"
	@echo ""
	@echo "$(YELLOW)Basic Training:$(NC)"
	@echo "  make train          # Train baseline model"
	@echo "  make train-improved # Train improved model"
	@echo "  make train-all      # Train both models"
	@echo ""
	@echo "$(YELLOW)Evaluation:$(NC)"
	@echo "  make eval           # Evaluate best model"
	@echo "  make eval-all       # Evaluate all models"
	@echo ""
	@echo "$(YELLOW)Complete Workflow:$(NC)"
	@echo "  make example-train  # Run complete pipeline"

.PHONY: help-inference
help-inference: ## Show inference workflow help
	@echo "$(BLUE)Inference Workflow Help$(NC)"
	@echo ""
	@echo "$(YELLOW)Single Image:$(NC)"
	@echo "  make infer IMG=image.jpg"
	@echo "  make infer-explain IMG=image.jpg"
	@echo ""
	@echo "$(YELLOW)Batch Processing:$(NC)"
	@echo "  make infer-batch DIR=images/"
	@echo ""
	@echo "$(YELLOW)Interactive Demo:$(NC)"
	@echo "  make demo"

# Validation targets
.PHONY: validate-setup
validate-setup: ## Validate project setup
	@echo "$(GREEN)Validating project setup...$(NC)"
	@$(PYTHON) -c "import torch; print(f'PyTorch: {torch.__version__}')"
	@$(PYTHON) -c "import torchvision; print(f'torchvision: {torchvision.__version__}')"
	@$(PYTHON) -c "import streamlit; print(f'Streamlit: {streamlit.__version__}')"
	@$(PYTHON) $(TESTS_DIR)/test_smoke.py
	@echo "$(GREEN)Setup validation passed!$(NC)"

# Make sure intermediate files are not deleted
.PRECIOUS: %.pt %.json %.png %.jpg

# Declare phony targets
.PHONY: all clean install test help