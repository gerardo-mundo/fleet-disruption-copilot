# fleet-disruption-copilot

## Tests

Run the default offline test suite with `python -m pytest`. To include the
live integration tests, set `GOOGLE_API_KEY` and run
`python -m pytest -o addopts=`. These tests call external services.

The pull request workflow runs the full suite and requires a `GOOGLE_API_KEY`
repository secret. GitHub does not provide repository secrets to workflows
triggered by pull requests from forks, so the workflow fails its credential
check for those pull requests.