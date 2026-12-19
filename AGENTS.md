# Repository instructions

Answer directly and concisely. Give honest feedback. If a recurring user behavior
helps or harms the work at least three times, explain the pattern and suggest
two or three concrete actions; do not attribute system-imposed behavior to users.

## Python

- Use **uv** for all Python dependency and environment management. Never use bare
  `pip`, `python -m pip`, Poetry or ad hoc virtual environments.
- `pyproject.toml` and `uv.lock` are authoritative. Use `uv add` / `uv remove` to
  change dependencies, `uv sync --locked` to install, and `uv run --locked` to run.
- Default groups include development tests, asset tooling and Daytona orchestration.
  CPU model inference is opt-in: `uv sync --locked --extra inference`.
- Run API tests with `uv run --locked pytest api -q`. For asset setup, run
  `scripts/setup-assets.ps1`. Keep Linux CUDA wheelhouse locks separate from the
  CPU development/deployment extra; never install Linux wheels on Windows.
- Requirements files are generated compatibility exports. Do not edit their
  dependency versions directly; regenerate them from uv after changing the project.
- On restricted Windows shells, set `UV_CACHE_DIR` to `.cache/uv` and
  `UV_PYTHON_INSTALL_DIR` to `.cache/python` in this workspace if needed.

## Project and data

- Frontend: `npm ci`, `npm run build`, `npm run test:web`.
- Daytona Python SDK uses `daytona` and its v2 namespace. Credentials belong in
  `DAYTONA_API_KEY`, never source control. Installing the SDK does not create a sandbox.
- Keep `.arena-private`, raw datasets, caches and benchmark audio out of public
  assets, Docker images and experiment agent inputs. Publish only an explicitly
  promoted checkpoint and separately authorized public examples.
- Do not invent fine-tune results or show illustrative text as actual inference.
- Preserve immutable source/model revisions. Speaker/recording separation remains
  unverified; text/PCM checks do not establish unseen-speaker generalization.
