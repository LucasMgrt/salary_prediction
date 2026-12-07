
# =========
# INITS
# =========

# Git

# Initialize the git repository.
init-git:
	git init
	git branch -M $(GITHUB_MAIN_BRANCH)


#  GitHub

# Initialize the GitHub repository.
init-github-repo:
	@echo "Creating new GitHub repository..."
	gh repo create $(GITHUB_OWNER)/$(GITHUB_REPOSITORY) \
		--$(GITHUB_REPO_VISIBILITY) \
		--source=. \
		--remote=origin

# Initialize the first GitHub push.
init-github-push:
	git add .
	git commit -m "feat(init): Initial commit - Project structure initialized"
	git push --no-verify --set-upstream origin $(GITHUB_MAIN_BRANCH)


# Initialize the GitHub Pages (docs).
init-github-pages:
	# NOTE: to be done after gh-pages branch is created by Github Actions
	gh api \
	   --method POST \
	   -H "Accept: application/vnd.github+json" \
	   "/repos/$(GITHUB_OWNER)/$(GITHUB_REPOSITORY)/pages" \
	  --input=.github/gh-pages/config.json


# Initialize the GitHub Rulesets (rules).
init-github-rulesets:
	@for file in .github/rulesets/*.json; do \
		echo "Creating ruleset from $$file..."; \
		gh api \
		   --method POST \
		   -H "Accept: application/vnd.github+json" \
		   "/repos/$(GITHUB_OWNER)/$(GITHUB_REPOSITORY)/rulesets" \
		   --input="$$file"; \
	done


init: init-git init-github-repo init-github-push init-github-rulesets  init-github-pages
	@echo "Project initialized successfully."



# Generate SSH keys
gen-ssh-key: isset-GITHUB_EMAIL
	@echo "Generating SSH keys..."
	ssh-keygen -t ed25519 -C "$(GITHUB_EMAIL)" -f ~/.ssh/id_$(GITHUB_EMAIL) -N ""
	@echo "SSH keys generated successfully."