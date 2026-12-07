# Configuration
SERVICE ?= all
ENV_FILE ?= env/local.env
COMMAND ?= bash
DOCKER_COMPOSE ?= docker compose
CONTAINER_NAME ?= all

SERVICE_ARGS = $(if $(filter all,$(SERVICE)),,$(SERVICE))
CONTAINER_NAME = $(if $(filter all,$(CONTAINER_NAME)),,$(CONTAINER_NAME))

COMPOSE = $(DOCKER_COMPOSE) --env-file "$(ENV_FILE)"

.PHONY: compose-config compose-up compose-ps compose-logs compose-stop \
        compose-start compose-restart compose-down compose-reset compose-build compose-pull compose-exec

.PHONY: docker-ps docker-stop docker-rm-all docker-prune docker-inspect docker-logs docker-exec docker-top

# ============================================================
# Docker Compose commands
# ============================================================
# Render and validate the resolved Compose configuration.
compose-config: isset-ENV_FILE
	@echo "Rendering Docker Compose configuration..."
	$(COMPOSE) config

# Start all services by default, or only the selected service(s).
compose-up: isset-ENV_FILE isset-SERVICE
	@echo "Creating and starting containers..."
	$(COMPOSE) up -d $(SERVICE_ARGS)

# status
compose-ps: isset-ENV_FILE
	@echo "Listing containers..."
	$(COMPOSE) ps

compose-logs: isset-SERVICE isset-ENV_FILE
	@echo "Following container logs..."
	$(COMPOSE) logs --follow $(SERVICE_ARGS)

compose-stop: isset-SERVICE isset-ENV_FILE
	@echo "Stopping services..."
	$(COMPOSE) stop $(SERVICE_ARGS)

# Start existing stopped containers; use up to create missing containers.
compose-start: isset-SERVICE isset-ENV_FILE
	@echo "Starting stopped containers..."
	$(COMPOSE) start $(SERVICE_ARGS)

compose-restart: isset-SERVICE isset-ENV_FILE
	@echo "Restarting service containers..."
	$(COMPOSE) restart $(SERVICE_ARGS)

compose-down: isset-ENV_FILE isset-SERVICE
	@echo "Stopping and removing containers and networks..."
	$(COMPOSE) down $(SERVICE_ARGS)

# Remove containers, networks, and volumes.
compose-reset: isset-ENV_FILE isset-SERVICE
	@echo "Stopping and removing containers, networks, and volumes..."
	$(COMPOSE) down --volumes $(SERVICE_ARGS)

compose-build: isset-ENV_FILE isset-SERVICE
	@echo "Building service images..."
	$(COMPOSE) build $(SERVICE_ARGS)

compose-pull: isset-ENV_FILE isset-SERVICE
	@echo "Pulling service images..."
	$(COMPOSE) pull $(SERVICE_ARGS)

compose-exec: isset-ENV_FILE isset-SERVICE isset-COMMAND
	@test "$(SERVICE)" != "all" || { echo "Set SERVICE to a specific service before using exec." >&2; exit 2; }
	@test -n "$(COMMAND)" || { echo "COMMAND must not be empty." >&2; exit 2; }
	$(COMPOSE) exec "$(SERVICE)" $(COMMAND)


# ==================================================================
# Equivalent Docker commands without depend docker-compose yaml file
# ==================================================================
# status
docker-ps:
	@echo "Listing active containers..."
	docker ps

# status
docker-ps-all:
	@echo "Listing all containers..."
	docker ps -a

docker-stop: isset-CONTAINER_NAME
	@echo "Stopping specific containers..."
	docker stop $(CONTAINER_NAME)

docker-rm-all:
	@echo "Remove one or more active containers..."
	docker rm -f CONTAINER $(shell docker ps -q)

docker-rm: isset-CONTAINER_NAME
	@echo "Removing specific containers..."
	docker rm -f $(CONTAINER_NAME)

docker-prune:
	@echo "Removing unused Docker resources..."
	docker system prune --force

docker-inspect: isset-CONTAINER_NAME
	@echo "Inspecting specific containers..."
	docker inspect $(CONTAINER_NAME)

docker-logs: isset-CONTAINER_NAME
	@echo "Following container logs..."
	docker logs --follow $(CONTAINER_NAME)

docker-exec: isset-CONTAINER_NAME isset-COMMAND
	@test -n "$(COMMAND)" || { echo "COMMAND must not be empty." >&2; exit 2; }
	docker exec -it $(CONTAINER_NAME) $(COMMAND)

docker-top: isset-CONTAINER_NAME
	@echo "Display the running processes of a container..."
	docker top $(CONTAINER_NAME)