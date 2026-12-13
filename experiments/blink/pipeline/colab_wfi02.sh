#!/usr/bin/env bash
source pipeline/colab_setup.sh
"$py" -I -u pipeline/run3.py --detectors wfi02 --download
echo "WFI02 report ready"
