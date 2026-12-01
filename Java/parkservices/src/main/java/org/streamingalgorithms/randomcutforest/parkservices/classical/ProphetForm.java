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
 * The model form of Prophet (S. J. Taylor and B. Letham, Forecasting at Scale,
 * The American Statistician 72(1), 2018, 37-45), written from that paper and
 * the package's documented defaults, not from its source code; this is not the
 * Prophet package and does not reproduce its numbers. The model is
 *
 * <pre>
 * y(u) = k u + c + sum_j delta_j max(0, u - u_j) + sum_i sum_k (a_ik cos(2 pi k t / P_i) + b_ik sin(2 pi k t / P_i)) + noise
 * </pre>
 *
 * with u the time scaled to [0, 1] over the history and the values scaled by
 * their largest magnitude: a piecewise linear trend with 25 potential
 * changepoints u_j spread uniformly over the first 80% of the history, a
 * Laplace prior of scale 0.05 on the rate changes delta_j, normal priors of
 * scale 5 on k and c and of scale 10 on the Fourier coefficients of the
 * declared periods P_i and orders, and a half-normal prior of scale 0.5 on the
 * noise. The fit is the maximum a posteriori one: coordinate descent on the
 * coefficients (soft thresholding for the rate changes), alternated with the
 * stationary point of the noise scale, warm started from the previous fit. It
 * is refitted every refitEvery values on the last window values; between fits
 * the curve is kept. The projection extends the trend at its last rate. There
 * are no holidays, regressors, logistic growth or uncertainty intervals.
 *
 * <p>
 * Assumptions: the periods are known and exact, the season is additive and the
 * trend piecewise linear; the noise is Gaussian with no outliers. The
 * projection of the trend is linear for any horizon, and a spike near the end
 * of the history can bend the last segment of the trend.
 */
public final class ProphetForm implements Extrapolator {
    static final int CHANGEPOINTS = 25;
    static final double RANGE = 0.8, TAU = 0.05, TREND_SCALE = 5, SEASONAL_SCALE = 10, SIGMA_SCALE = 0.5;
    final double[] periods;
    final int[] orders;
    final int window, refitEvery, minimum, columns;
    final History history;
    final double[] coefficients;
    final double[] changepoint = new double[CHANGEPOINTS];
    long start, end;
    double scale = 1;
    long fittedAt = -1;

    // fitting workspace: the design matrix of the window, the scaled values, the
    // squared column norms and the residuals; and a row for the projections
    final double[][] design;
    final double[] values, targets, norm, residual, row;

    /**
     * @param periods    the seasonal periods, in steps
     * @param orders     the Fourier order of each period
     * @param window     the values fitted
     * @param refitEvery the values between fits
     */
    public ProphetForm(double[] periods, int[] orders, int window, int refitEvery) {
        checkArgument(periods.length == orders.length, "one order per period");
        checkArgument(window > 1, "the window must hold two values");
        checkArgument(refitEvery > 0, "refitEvery must be positive");
        this.periods = periods.clone();
        this.orders = orders.clone();
        this.window = window;
        this.refitEvery = refitEvery;
        double shortest = Double.MAX_VALUE, longest = 0;
        int q = 2 + CHANGEPOINTS;
        for (int i = 0; i < periods.length; i++) {
            checkArgument(periods[i] > 0 && Double.isFinite(periods[i]) && orders[i] >= 0,
                    "periods must be positive and finite, orders non-negative");
            shortest = Math.min(shortest, periods[i]);
            longest = Math.max(longest, periods[i]);
            q += 2 * orders[i];
        }
        columns = q;
        minimum = (int) Math.max(3 * Math.ceil(shortest), 2 * Math.ceil(longest));
        history = new History(window);
        coefficients = new double[q];
        design = new double[window][q];
        values = new double[window];
        targets = new double[window];
        norm = new double[q];
        residual = new double[window];
        row = new double[q];
    }

    @Override
    public String name() {
        return "Prophet form";
    }

    void features(long tau, double[] z) {
        double u = (tau - start) / (double) Math.max(1, end - start);
        z[0] = 1;
        z[1] = u;
        for (int j = 0; j < CHANGEPOINTS; j++) {
            z[2 + j] = Math.max(0, u - changepoint[j]);
        }
        int at = 2 + CHANGEPOINTS;
        for (int i = 0; i < periods.length; i++) {
            for (int k = 1; k <= orders[i]; k++) {
                double a = 2 * Math.PI * k * tau / periods[i];
                z[at++] = Math.cos(a);
                z[at++] = Math.sin(a);
            }
        }
    }

    @Override
    public void update(double value) {
        checkArgument(Double.isFinite(value), "values must be finite");
        history.add(value);
        long n = history.count;
        if (n >= minimum && (fittedAt < 0 || n - fittedAt >= refitEvery)) {
            fit((int) Math.min(n, window));
            fittedAt = n;
        }
    }

    void fit(int size) {
        double[] x = values;
        history.last(size, x);
        long n = history.count;
        start = n - size;
        end = n - 1;
        scale = 0;
        for (int i = 0; i < size; i++) {
            scale = Math.max(scale, Math.abs(x[i]));
        }
        if (scale == 0) {
            scale = 1;
        }
        // changepoints at evenly spaced positions of the first 80% of the history
        int last = (int) Math.floor(RANGE * size) - 1;
        for (int j = 0; j < CHANGEPOINTS; j++) {
            long index = Math.round((j + 1) * (double) last / CHANGEPOINTS);
            changepoint[j] = index / (double) Math.max(1, size - 1);
        }
        int q = columns;
        double[][] z = design;
        double[] y = targets;
        for (int i = 0; i < size; i++) {
            features(start + i, z[i]);
            y[i] = x[i] / scale;
        }
        for (int j = 0; j < q; j++) {
            norm[j] = 0;
        }
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < q; j++) {
                norm[j] += z[i][j] * z[i][j];
            }
        }
        double[] w = coefficients;
        double[] r = residual;
        for (int i = 0; i < size; i++) {
            double f = 0;
            for (int j = 0; j < q; j++) {
                f += z[i][j] * w[j];
            }
            r[i] = y[i] - f;
        }
        double sigma2 = 0.01;
        for (int outer = 0; outer < 8; outer++) {
            for (int sweep = 0; sweep < 200; sweep++) {
                double moved = 0;
                for (int j = 0; j < q; j++) {
                    if (norm[j] == 0) {
                        continue;
                    }
                    double g = 0;
                    for (int i = 0; i < size; i++) {
                        g += z[i][j] * r[i];
                    }
                    double c = g + norm[j] * w[j];
                    double next;
                    if (j < 2) {
                        next = c / (norm[j] + sigma2 / (TREND_SCALE * TREND_SCALE));
                    } else if (j < 2 + CHANGEPOINTS) {
                        double lambda = sigma2 / TAU;
                        next = Math.signum(c) * Math.max(0, Math.abs(c) - lambda) / norm[j];
                    } else {
                        next = c / (norm[j] + sigma2 / (SEASONAL_SCALE * SEASONAL_SCALE));
                    }
                    double delta = next - w[j];
                    if (delta != 0) {
                        for (int i = 0; i < size; i++) {
                            r[i] -= z[i][j] * delta;
                        }
                        w[j] = next;
                        moved = Math.max(moved, Math.abs(delta) * Math.sqrt(norm[j]));
                    }
                }
                if (moved < 1e-9) {
                    break;
                }
            }
            // the noise scale: n log s + RSS / (2 s^2) + s^2 / (2 s0^2) is stationary at
            // s^4 / s0^2 + n s^2 - RSS = 0
            double rss = 0;
            for (int i = 0; i < size; i++) {
                rss += r[i] * r[i];
            }
            double s0 = SIGMA_SCALE * SIGMA_SCALE;
            double next = (-size + Math.sqrt((double) size * size + 4 * rss / s0)) / (2 / s0);
            if (Math.abs(next - sigma2) <= 1e-6 * sigma2) {
                break;
            }
            sigma2 = Math.max(next, 1e-12);
        }
    }

    @Override
    public boolean ready() {
        return fittedAt >= 0;
    }

    @Override
    public void extrapolate(int horizon, double[] into) {
        checkState(ready(), "the Prophet form has not seen enough values to project; check ready()");
        checkArgument(horizon > 0 && into.length >= horizon, "horizon positive, into at least horizon long");
        long t = history.count - 1;
        for (int h = 1; h <= horizon; h++) {
            features(t + h, row);
            double v = 0;
            for (int j = 0; j < columns; j++) {
                v += coefficients[j] * row[j];
            }
            into[h - 1] = v * scale;
        }
    }
}
