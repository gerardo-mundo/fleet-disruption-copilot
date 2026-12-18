# fleet-disruption-copilot

## Tests

Run the default offline test suite with `python -m pytest`. To include the
live integration tests, set `GOOGLE_API_KEY` and run
`python -m pytest -o addopts=`. These tests call external services.

The pull request workflow runs only the offline suite and does not use secrets.
Run the integration tests through the manually dispatched Integration Tests
workflow, using a trusted branch and the `GOOGLE_API_KEY` repository secret.