# ====================================================
# Makefile
# docs: https://www.gnu.org/software/make/manual/make.html
# tutorial: https://makefiletutorial.com/
# ===================================================
# This Makefile is used to manage the project tasks and dependencies.
# It provides a set of commands to automate common tasks such as:
# - Building and running Docker containers
# - Managing environment variables
# - Running tests and linters
# - Managing project dependencies
# - Managing project configurations
# ====================================================

# ENVS

# Default environment
ENV ?= local

# VARS
$(info [Makefile] Loading commons variables from env/base.env ...)
include env/base.env

$(info [Makefile] Loading specific variables from env/$(ENV).env ...)
include env/$(ENV).env

# ========================================================
# TASKS
# ========================================================
# This section includes the tasks defined in the tasks directory.
# Each task is defined in a separate Makefile and can be executed
# using the make command.

$(info [Makefile] Loading all tasks from tasks/*.mk ...)
include tasks/inits.mk               # initialization tasks
include tasks/installers.mk          # installation tasks
include tasks/formatters.mk          # code formatting tasks
include tasks/checkers.mk		     # code checking tasks
include tasks/dockers.mk             # docker management tasks

include tasks/helpers.mk             # common helper tasks


.DEFAULT_GOAL := help

# help
.PHONY: help

help:
	@echo ""
	@echo "Docker Compose Command"
	@echo "------------------------------------------------"
	@echo " make up                  Start all services"
	@echo " make up SERVICE=mlflow   Start a specific service"
	@echo " make start               Alias for up"
	@echo " make stop SERVICE=mlflow Stop a specific service"
	@echo " make restart SERVICE=mlflow Restart specific service containers"
	@echo " make status              Show container status"
	@echo " make logs SERVICE=mlflow Follow service logs"
	@echo " make config              Validate/render Compose config"
	@echo " make build               Build services"
	@echo " make pull                Pull service images"
	@echo " make down                Stop and remove containers"
	@echo " make reset               Remove containers AND volumes"
	@echo " make exec SERVICE=mlflow COMMAND=bash"
	@echo " make ps                  List containers"
	@echo " make prune               Remove unused Docker resources"
	@echo "------------------------------------------------"
	@echo ""