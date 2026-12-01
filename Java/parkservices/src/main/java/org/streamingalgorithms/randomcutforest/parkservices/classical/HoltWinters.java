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
 * Additive Holt-Winters exponential smoothing, ETS(A,A,A) in the notation of
 * Hyndman, Koehler, Ord and Snyder (Forecasting with Exponential Smoothing: The
 * State Space Approach, Springer, 2008): a level, a trend and m seasonal
 * states, after Holt (1957; reprinted in the International Journal of
 * Forecasting 20(1), 2004, 5-10) and Winters (Management Science 6(3), 1960,
 * 324-342). With one-step error e(t) = y(t) - (l + b + s(t - m)),
 *
 * <pre>
 * l(t) = alpha (y(t) - s(t - m)) + (1 - alpha) (l(t - 1) + b(t - 1))
 * b(t) = beta* (l(t) - l(t - 1)) + (1 - beta*) b(t - 1)
 * s(t) = gamma (y(t) - l(t - 1) - b(t - 1)) + (1 - gamma) s(t - m)
 * </pre>
 *
 * and the projection l + h b + s(t + h - m). The parameters are kept in the
 * usual region alpha in (0, 1), beta* = alpha times a share in (0, 1) and gamma
 * in (0, 1 - alpha) through logistic maps, and fitted by least squares of the
 * one-step errors on the last window values (the first season excluded) with
 * the Nelder-Mead simplex method, every refitEvery values, twice: from the
 * previous parameters and from the initial ones, keeping the lower sum. From
 * the previous parameters alone the fit can stay where the logistic maps are
 * flat after a run of anomalies. The states start from the means of the
 * window's first two seasons. Between fits the states follow every value.
 *
 * <p>
 * Assumptions: an additive season of a known, exact length m; a locally linear
 * level; errors of constant variance with no outliers. The least squares fit
 * gives every value full weight, so a spike moves the parameters as well as the
 * states, and a seasonal state keeps a share of a spike for several seasons.
 */
public final class HoltWinters implements Extrapolator {
    final int m, window, refitEvery;
    final History history;
    final double[] season;
    // unconstrained parameters; alpha 0.3, beta* 0.1 alpha, gamma 0.1 (1 - alpha)
    static final double[] START = { -0.85, -2.2, -2.2 };
    final double[] u = START.clone();
    final double[] parameters = new double[3]; // alpha, beta*, gamma of u
    double level, trend;
    long fittedAt = -1;

    // fitting workspace
    final double[] values, scratch, trialParameters, ends, restart = new double[3];
    final NelderMead optimizer = new NelderMead(3);
    final NelderMead.Objective objective;
    int fitSize;
    long fitStart;

    /**
     * @param m          the season length
     * @param window     the values fitted, at least 2 m
     * @param refitEvery the values between fits
     */
    public HoltWinters(int m, int window, int refitEvery) {
        checkArgument(m > 0, "season length must be positive");
        checkArgument(window >= 2 * m, "the window must hold two seasons");
        checkArgument(refitEvery > 0, "refitEvery must be positive");
        this.m = m;
        this.window = window;
        this.refitEvery = refitEvery;
        history = new History(window);
        season = new double[m];
        values = new double[window];
        scratch = new double[m];
        trialParameters = new double[3];
        ends = new double[2];
        objective = v -> filter(values, fitSize, fitStart, parameters(v, trialParameters), scratch, ends);
    }

    @Override
    public String name() {
        return "Holt-Winters";
    }

    static double sigmoid(double z) {
        return 1 / (1 + Math.exp(-z));
    }

    static double[] parameters(double[] v, double[] into) {
        double alpha = sigmoid(v[0]);
        into[0] = alpha;
        into[1] = alpha * sigmoid(v[1]);
        into[2] = (1 - alpha) * sigmoid(v[2]);
        return into;
    }

    // filters x[0 .. count), observed at times start, start + 1, ..., from the
    // initial states; leaves the end states in seasons and lt, and returns the sum
    // of the squared one-step errors after the first season
    double filter(double[] x, int count, long start, double[] p, double[] seasons, double[] lt) {
        double first = 0, second = 0;
        for (int j = 0; j < m; j++) {
            first += x[j];
            second += x[m + j];
        }
        first /= m;
        second /= m;
        double b = (second - first) / m;
        for (int j = 0; j < m; j++) {
            seasons[(int) ((start + j) % m)] = x[j] - (first + (j - (m - 1) / 2.0) * b);
        }
        double l = first - (m + 1) / 2.0 * b;
        double sse = 0;
        for (int j = 0; j < count; j++) {
            int phase = (int) ((start + j) % m);
            double s = seasons[phase];
            double e = x[j] - (l + b + s);
            if (j >= m) {
                sse += e * e;
            }
            double nl = p[0] * (x[j] - s) + (1 - p[0]) * (l + b);
            double nb = p[1] * (nl - l) + (1 - p[1]) * b;
            seasons[phase] = p[2] * (x[j] - l - b) + (1 - p[2]) * s;
            l = nl;
            b = nb;
        }
        lt[0] = l;
        lt[1] = b;
        return sse;
    }

    @Override
    public void update(double value) {
        checkArgument(Double.isFinite(value), "values must be finite");
        long t = history.count; // the time of value
        if (fittedAt >= 0) {
            double[] p = parameters;
            int phase = (int) (t % m);
            double s = season[phase];
            double nl = p[0] * (value - s) + (1 - p[0]) * (level + trend);
            double nb = p[1] * (nl - level) + (1 - p[1]) * trend;
            season[phase] = p[2] * (value - level - trend) + (1 - p[2]) * s;
            level = nl;
            trend = nb;
        }
        history.add(value);
        long n = history.count;
        if (n >= 3L * m && (fittedAt < 0 || n - fittedAt >= refitEvery)) {
            fitSize = (int) Math.min(n, window);
            fitStart = n - fitSize;
            history.last(fitSize, values);
            optimizer.minimize(objective, u, 1.0, 300, 1e-10);
            if (fittedAt >= 0) {
                double previous = objective.value(u);
                System.arraycopy(START, 0, restart, 0, 3);
                optimizer.minimize(objective, restart, 1.0, 300, 1e-10);
                if (objective.value(restart) < previous) {
                    System.arraycopy(restart, 0, u, 0, 3);
                }
            }
            parameters(u, parameters);
            filter(values, fitSize, fitStart, parameters, season, ends);
            level = ends[0];
            trend = ends[1];
            fittedAt = n;
        }
    }

    @Override
    public boolean ready() {
        return fittedAt >= 0;
    }

    @Override
    public void extrapolate(int horizon, double[] into) {
        checkState(ready(), "Holt-Winters has not seen enough values to project; check ready()");
        checkArgument(horizon > 0 && into.length >= horizon, "horizon positive, into at least horizon long");
        long t = history.count - 1;
        for (int h = 1; h <= horizon; h++) {
            into[h - 1] = level + h * trend + season[(int) ((t + h) % m)];
        }
    }

    /** The fitted alpha, beta* and gamma, into into[0 .. 3). */
    public void getParameters(double[] into) {
        System.arraycopy(parameters, 0, into, 0, 3);
    }
}
