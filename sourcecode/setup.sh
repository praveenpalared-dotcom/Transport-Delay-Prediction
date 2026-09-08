#!/bin/bash
# Transit-AI Setup Script
# Run: chmod +x setup.sh && ./setup.sh

set -e

echo "========================================"
echo "  Transit-AI Setup"
echo "========================================"

# Create virtual environment
echo ""
echo "[1/4] Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
echo ""
echo "[2/4] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Generate synthetic data
echo ""
echo "[3/4] Generating synthetic data..."
python3 src/data_generator.py

# Done
echo ""
echo "[4/4] Setup complete!"
echo ""
echo "========================================"
echo "  Next Steps"
echo "========================================"
echo ""
echo "  1. Activate the environment:"
echo "     source .venv/bin/activate"
echo ""
echo "  2. Run the full pipeline:"
echo "     python3 scripts/run_pipeline.py"
echo ""
echo "  3. Or run the notebooks:"
echo "     jupyter notebook notebooks/"
echo ""
echo "  4. Launch the dashboard:"
echo "     streamlit run dashboard/app.py"
echo "     Open http://localhost:8501"
echo ""
echo "========================================"
