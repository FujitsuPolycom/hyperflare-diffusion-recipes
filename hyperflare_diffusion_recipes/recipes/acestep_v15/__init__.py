# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""ACE-Step v1.5 XL Turbo single-GPU 48 kHz stereo text-to-music recipe."""

from .recipe import RECIPE, AceStepParameters, parse_durations

__all__ = ["AceStepParameters", "RECIPE", "parse_durations"]
