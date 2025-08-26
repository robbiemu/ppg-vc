#!/usr/bin/env bash
#
# Setup script for development environment
#

set -e  # Exit on any error

echo "Setting up development environment..."

# Install pre-commit hook
echo "Installing pre-commit hook..."
ln -sf ../../scripts/pre-commit .git/hooks/pre-commit

echo "Development environment setup complete!"
echo ""
echo "Pre-commit hook installed. It will automatically run:"
echo "  - Ruff (linting and import sorting)"
echo "  - Black (code formatting)"
echo "  - MyPy (type checking)"
echo "  - Bandit (security scanning)"
echo ""
echo "To manually run all checks:"
echo "  ./scripts/lint.sh"
echo ""