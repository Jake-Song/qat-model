#!/usr/bin/env bash
# Compatibility entry point for the L4 experiment.
exec "$(dirname "$0")/profile-decode.sh" "$@"
