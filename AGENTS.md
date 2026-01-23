# AGENTS.md

Instructions for AI coding agents working on this repository.

## Project Overview


## Build/Lint/Test Commands

### Python Environment Setup

```bash
# Create virtual environment (Python 3.14+)
uv venv --python 3.14 .venv

# Activate (required before running any command)
source .venv/bin/activate  # Linux/macOS
.venv\Scripts\Activate.ps1 # Windows PowerShell

# Install dependencies
uv sync              # Production deps
uv sync --group dev  # Include dev/test deps
```

### Running the Application

```bash
# Full app (NiceGUI + FastAPI, hot-reload) - main entrypoint
python src/client/main.py

# API-only (for debugging)
uvicorn server.api:app --reload --port 8000 --app-dir src
```

### Linting and Formatting (Python)

```bash
ruff check .         # Lint
ruff check . --fix   # Lint with auto-fix
ruff format .        # Format
```

### Testing

```bash
# Run all tests
pytest -v --tb=short

# Run a single test file
pytest tests/test_example.py -v

# Run a single test function
pytest tests/test_example.py::test_function_name -v

# With coverage
pytest --cov=. --cov-report=term-missing tests/
```
## Code Style Guidelines

### Python

- **Line length:** 150 characters
- **Quotes:** Single quotes (enforced by Ruff)
- **Type hints:** Required throughout
- **Linting rules:** flake8-bugbear enabled, E501 (line length) ignored

```python
# Good: Type hints, single quotes, absolute imports
from common.config import settings
from server.db_schema import User

def get_user(user_id: str) -> Optional[User]:
    '''Docstrings use single quotes.'''
    pass
```
## Agent Guidelines

1. **Always propose a plan** before implementing complex changes
2. **Ask for clarification** if requirements are ambiguous
3. **Break down large tasks** into smaller steps and confirm approach
4. **Add dependencies carefully** - ask before adding new npm/Python packages
5. **Create demos** in the component's `demo/` folder for testing
6. **Run linting** after code changes: `ruff check . --fix && ruff format .`
7. **Build Vue components** after changes: `pnpm run build`
8. You can use MCP and nost notably context7 to get documention about libraries AND Chrome DevTools MCP to test your code in the browser if needed. 
9. Non browser Tests: should pass with `pytest tests` at the root of the project or equivalent