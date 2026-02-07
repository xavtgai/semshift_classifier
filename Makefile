CODE = src

.PHONY: lint pretty


lint: black flake pylint mypy

black:
	black --target-version py310 --check --skip-string-normalization --line-length 119 $(CODE)

flake:
	flake8 --max-line-length 119 --jobs $(JOBS) --statistics $${CI:+--format=gl-codeclimate --output=codeclimate-flake8.json} $(CODE)

pylint:
	pylint --jobs $(JOBS) --rcfile=setup.cfg $${CI:+--output-format=pylint_gitlab.GitlabCodeClimateReporter --output=codeclimate-pylint.json} $(CODE)

mypy:
	mypy --config-file mypy.ini $(CODE) --show-traceback

dvc:
	dvc pull

pretty:
	black --target-version py310 --skip-string-normalization --line-length 119 $(CODE)
	isort $(CODE)
	unify --in-place --recursive $(CODE)
