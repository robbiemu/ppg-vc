# Development Scripts

This directory contains scripts to help with development tasks.

## Linting and Quality Checks

To run all linting and quality checks:

```bash
./scripts/lint.sh
```

This script runs:
1. **Ruff** - Linting and import sorting
2. **Black** - Code formatting
3. **MyPy** - Type checking
4. **Bandit** - Security checks

## Individual Tools

You can also run each tool individually:

```bash
# Run Ruff for linting
ruff check .

# Run Black for formatting
black --check .

# Run MyPy for type checking
mypy .

# Run Bandit for security checks
bandit -r .
```

## Fix Issues Automatically

Some tools can automatically fix issues:

```bash
# Run Ruff to fix issues
ruff check --fix .

# Run Black to format code
black .
```