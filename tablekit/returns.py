#
# Copyright 2017 Quantopian, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified from alphalens-reloaded (src/alphalens/performance.py): the daily resampling in
# create_pyfolio_input is split into daily_returns and daily_positions.

def daily_returns(cumrets):
    """Daily returns from cumulative returns sampled at any frequency."""
    cumrets = cumrets.resample("1D").last().fillna(method="ffill")
    returns = cumrets.pct_change().fillna(0)
    return returns


def daily_positions(positions):
    """Daily position weights, with the remainder held as cash."""
    positions = positions.resample("1D").sum().fillna(method="ffill")
    positions = positions.div(positions.abs().sum(axis=1), axis=0).fillna(0)
    positions["cash"] = 1.0 - positions.sum(axis=1)
    return positions
