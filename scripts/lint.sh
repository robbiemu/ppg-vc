#!/usr/bin/env bash
#
# Linting and security check script for PPG-VC project
#

set -e  # Exit on any error

echo "Running code quality checks..."

# 1. Run Ruff for linting and import sorting
echo "1. Running Ruff..."
ruff check .

# 2. Run Black for code formatting
echo "2. Running Black..."
black --check .

# 3. Run MyPy for type checking
echo "3. Running MyPy..."
mypy .

# 4. Run Bandit for security checks
echo "4. Running Bandit..."
bandit -c .bandit -r .

echo "All checks completed!"