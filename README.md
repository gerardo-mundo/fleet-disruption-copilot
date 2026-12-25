# fleet-disruption-copilot

## Approval checkpoints

Set `CHECKPOINT_DATABASE_URL` to a PostgreSQL database shared by all workers.
The database must be persistent across restarts, and its user needs permission
to create and update LangGraph checkpoint tables. Workers initialize the schema
on first use. Checkpoints contain telemetry and dispatcher decisions; secure
the database and connection and manage retention appropriately. The agent
fails if the database is unavailable rather than falling back to memory.

## Tests

Run the default offline test suite with `python -m pytest`. To include the
live integration tests, set `GOOGLE_API_KEY` and `CHECKPOINT_DATABASE_URL` and run
`python -m pytest -o addopts=`. These tests call external services.

The pull request workflow runs only the offline suite and does not use secrets.
Run the integration tests through the manually dispatched Integration Tests
workflow, using a trusted branch and the `GOOGLE_API_KEY` repository secret.

To test checkpoint persistence, set `TEST_CHECKPOINT_DATABASE_URL` to a
dedicated PostgreSQL test database and run
`python -m pytest tests/test_tools_and_agent.py -k checkpoint`. The test creates
checkpoint tables and deletes its own thread afterwards.