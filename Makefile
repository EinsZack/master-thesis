.PHONY: pdf smoke check
pdf:
	bash scripts/build.sh main
smoke:
	bash scripts/build.sh smoke
check:
	bash scripts/check-env.sh
