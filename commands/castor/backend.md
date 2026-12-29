---
description: Switch castor's model tools between Claude Haiku (paid) and NVIDIA NIM (free).
argument-hint: haiku | nim (empty shows the current one)
disable-model-invocation: true
allowed-tools: Bash(python3 "{CASTOR_DIR}/castor/switch.py":*)
---

!`python3 "{CASTOR_DIR}/castor/switch.py" $ARGUMENTS`

The switch above has already run. Tell the user in one line which backend is active. Do nothing else.
