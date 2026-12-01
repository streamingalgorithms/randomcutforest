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
 * A linear autoregression of order p with an intercept, y(t) = c + a_1 y(t - 1)
 * + ... + a_p y(t - p) + e(t), fitted by ordinary least squares on the last
 * window values every refitEvery values, and iterated for projections beyond
 * one step (each projection becomes an input of the next). See Box, Jenkins,
 * Reinsel and Ljung (Time Series Analysis, 5th edition, Wiley, 2015, chapter
 * 3). With p the shingle size it is a linear predictor on the same lags the
 * forest sees.
 *
 * <p>
 * Assumptions: the stream is stationary (or the window short enough that it
 * looks so) and linear in its last p values, with errors of constant variance
 * and no outliers. Nothing constrains the fit to be stable, so an iterated
 * projection can grow with the horizon; a spike in an input moves the next p
 * projections, and spikes in the window move the coefficients.
 */
public final class LinearAutoregression implements Extrapolator {
    final int p, window, refitEvery;
    final History history;
    final double[] coefficients;
    long fittedAt = -1;

    // fitting and projection workspace
    final double[] values, row;
    final LeastSquares solver;
    double[] path = new double[0];

    /**
     * @param p          the order
     * @param window     the values fitted, more than p + 1
     * @param refitEvery the values between fits
     */
    public LinearAutoregression(int p, int window, int refitEvery) {
        checkArgument(p > 0, "the order must be positive");
        checkArgument(window > p + 1, "the window must be longer than p + 1");
        checkArgument(refitEvery > 0, "refitEvery must be positive");
        this.p = p;
        this.window = window;
        this.refitEvery = refitEvery;
        history = new History(window);
        coefficients = new double[p + 1];
        values = new double[window];
        row = new double[p + 1];
        solver = new LeastSquares(p + 1);
    }

    @Override
    public String name() {
        return "linear AR(" + p + ")";
    }

    @Override
    public void update(double value) {
        checkArgument(Double.isFinite(value), "values must be finite");
        history.add(value);
        long n = history.count;
        if (n >= 3L * (p + 1) && (fittedAt < 0 || n - fittedAt >= refitEvery)) {
            int w = (int) Math.min(n, window);
            double[] x = values;
            history.last(w, x);
            solver.reset();
            row[0] = 1;
            for (int i = p; i < w; i++) {
                for (int k = 1; k <= p; k++) {
                    row[k] = x[i - k];
                }
                solver.add(row, x[i]);
            }
            solver.solve(coefficients);
            fittedAt = n;
        }
    }

    @Override
    public boolean ready() {
        return fittedAt >= 0;
    }

    @Override
    public void extrapolate(int horizon, double[] into) {
        checkState(ready(), "the autoregression has not seen enough values to project; check ready()");
        checkArgument(horizon > 0 && into.length >= horizon, "horizon positive, into at least horizon long");
        if (path.length < p + horizon) {
            path = new double[p + horizon];
        }
        double[] y = path;
        for (int j = 0; j < p; j++) {
            y[j] = history.back(p - 1 - j);
        }
        double[] beta = coefficients;
        for (int h = 0; h < horizon; h++) {
            double s = beta[0];
            for (int k = 1; k <= p; k++) {
                s += beta[k] * y[p + h - k];
            }
            y[p + h] = s;
            into[h] = s;
        }
    }

    /** The intercept and the p lag coefficients, into into[0 .. p + 1). */
    public void getCoefficients(double[] into) {
        System.arraycopy(coefficients, 0, into, 0, p + 1);
    }
}
