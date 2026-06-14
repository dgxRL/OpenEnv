# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FastAPI application for the Chess Environment."""

import sys
from pathlib import Path

from openenv.core.env_server import create_app

# Support both package imports and direct script execution from the repo root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from envs.chess_env.models import ChessAction, ChessObservation
    from envs.chess_env.server.chess_environment import ChessEnvironment
else:
    from ..models import ChessAction, ChessObservation
    from .chess_environment import ChessEnvironment

# Create the FastAPI app
# Pass the class (factory) instead of an instance for WebSocket session support
app = create_app(ChessEnvironment, ChessAction, ChessObservation, env_name="chess_env")


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
