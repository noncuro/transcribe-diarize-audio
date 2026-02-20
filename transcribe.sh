#!/bin/bash

set +e

source .venv/bin/activate

python transcribe.py "$@"
