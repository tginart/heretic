# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Purpose: Fit Heretic ARA adapters on Apple Silicon.
Input: An MLX-LM model and contrasting prompts.
Output: MLX-LM adapters and Optuna scores.
"""

import os

# MLX reads this once. Reduced precision can change the nearest neighbors
# and the cubic interpolation used by the strong Wolfe line search on M5.
os.environ.setdefault("MLX_ENABLE_TF32", "0")
