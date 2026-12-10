#!/bin/sh
# Runs a command in the render image with this checkout at /app, as the calling user, so the files it
# writes stay the user's on a host without sudo. HOME=/tmp because that user has no home in the image.
cd "$(dirname "$0")/.." || exit 1
exec docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e LP_NUM_THREADS="${LP_NUM_THREADS:-2}" \
  --memory 12g -v "$PWD:/app" postluminal-render:dev "$@"
