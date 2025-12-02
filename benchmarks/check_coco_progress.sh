#!/bin/bash
# Quick script to check COCO download progress

echo "COCO Download Progress:"
echo "======================"
tail -5 coco_download.log | grep -E "Downloading data:|✅|samples"
echo ""
echo "Full log: tail -f coco_download.log"
