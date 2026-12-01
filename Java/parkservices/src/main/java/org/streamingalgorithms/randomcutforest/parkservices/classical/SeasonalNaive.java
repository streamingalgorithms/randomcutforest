/*
 * Copyright 2026 The streamingalgorithms authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * A copy of the License is located at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * or in the "license" file accompanying this file. This file is distributed
 * on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
 * express or implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

package org.streamingalgorithms.randomcutforest.parkservices.classical;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;

/**
 * The seasonal naive projection: the value at t + h is the latest value of the
 * same phase, y(t + h - k m) with k the smallest whole number of seasons that
 * reaches back into the observed past.
 *
 * <p>
 * Assumptions: the season length m is known and exact, and the latest season is
 * representative; any anomaly in that season is repeated a season later. It is
 * the usual benchmark of seasonal forecasting (Hyndman and Athanasopoulos,
 * Forecasting: Principles and Practice, 3rd edition, OTexts, 2021, section
 * 5.2).
 */
public final class SeasonalNaive implements Extrapolator {
    final int m;
    final History history;

    public SeasonalNaive(int m) {
        checkArgument(m > 0, "season length must be positive");
        this.m = m;
        history = new History(m);
    }

    @Override
    public String name() {
        return "seasonal naive";
    }

    @Override
    public void update(double value) {
        checkArgument(Double.isFinite(value), "values must be finite");
        history.add(value);
    }

    @Override
    public boolean ready() {
        return history.count >= m;
    }

    @Override
    public void extrapolate(int horizon, double[] into) {
        checkState(ready(), "seasonal naive has not seen enough values to project; check ready()");
        checkArgument(horizon > 0 && into.length >= horizon, "horizon positive, into at least horizon long");
        for (int h = 1; h <= horizon; h++) {
            int k = (h - 1) / m + 1;
            into[h - 1] = history.back(k * m - h);
        }
    }
}
