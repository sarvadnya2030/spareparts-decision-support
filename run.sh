#!/bin/bash
# Tool 1 — Spare Parts XAI Decision-Support System
# Usage: bash run.sh

cd /home/admin-/Desktop/TE/tool1

echo "Starting Tool 1 — Spare Parts XAI on port 8503..."
echo "Open: http://localhost:8503"
echo ""

streamlit run app.py \
  --server.port 8503 \
  --server.headless true \
  --server.address 0.0.0.0 \
  --browser.gatherUsageStats false
