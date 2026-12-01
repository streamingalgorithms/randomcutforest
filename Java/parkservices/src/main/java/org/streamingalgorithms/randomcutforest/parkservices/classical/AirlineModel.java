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
 * The airline model of Box and Jenkins (Time Series Analysis: Forecasting and
 * Control, Holden-Day, 1970; 5th edition with Reinsel and Ljung, Wiley, 2015,
 * chapter 9), the seasonal ARIMA(0,1,1)(0,1,1) with period m:
 *
 * <pre>
 * (1 - B)(1 - B^m) y(t) = (1 + theta B)(1 + Theta B^m) e(t)
 * </pre>
 *
 * with |theta|, |Theta| at most 0.99 through a scaled hyperbolic tangent. The
 * two parameters are fitted every refitEvery values by the conditional sum of
 * squares on the last window values, with the pre-sample errors zero, using the
 * Nelder-Mead simplex method twice, from the previous parameters and from the
 * initial ones (theta -0.4, Theta -0.6), keeping the lower sum. From the
 * previous parameters alone the fit can stay at the corner theta = Theta =
 * -0.99, where the hyperbolic tangent is flat, long after the data have left
 * it. Between fits the errors follow every value, and the projection sets the
 * future errors to zero.
 *
 * <p>
 * Assumptions: the doubly differenced stream is stationary, an exact season
 * length m, and Gaussian errors with no outliers. A spike enters two
 * differences and the moving average carries it a season ahead; the sum of
 * squares gives it full weight in the fit. A fixed season plus white noise is
 * over-differenced by (1 - B)(1 - B^m): its parameters are theta = Theta = -1,
 * on the boundary, where an error decays by one percent a step.
 */
public final class AirlineModel implements Extrapolator {
    final int m, window, refitEvery;
    final History history, residuals;
    static final double[] START = { unbound(-0.4), unbound(-0.6) };
    final double[] v = START.clone();
    double theta, seasonalTheta;
    long fittedAt = -1;

    // fitting and projection workspace
    final double[] values, errors, tail, restart = new double[2];
    final NelderMead optimizer = new NelderMead(2);
    final NelderMead.Objective objective;
    int fitSize;
    double[] pathValues = new double[0], pathErrors = new double[0];

    /**
     * @param m          the season length
     * @param window     the values fitted, at least 2 (m + 1)
     * @param refitEvery the values between fits
     */
    public AirlineModel(int m, int window, int refitEvery) {
        checkArgument(m > 0, "season length must be positive");
        checkArgument(window >= 2 * (m + 1), "the window must hold two seasons and two values");
        checkArgument(refitEvery > 0, "refitEvery must be positive");
        this.m = m;
        this.window = window;
        this.refitEvery = refitEvery;
        history = new History(window);
        residuals = new History(m + 1);
        values = new double[window];
        errors = new double[window];
        tail = new double[m + 1];
        objective = p -> css(values, fitSize, bound(p[0]), bound(p[1]), null);
    }

    @Override
    public String name() {
        return "airline SARIMA";
    }

    static double bound(double z) {
        return 0.99 * Math.tanh(z);
    }

    static double unbound(double x) {
        double y = x / 0.99;
        return 0.5 * Math.log((1 + y) / (1 - y));
    }

    // the conditional sum of squares on x[0 .. n); leaves the last m + 1 errors
    // in tail when tail is not null
    double css(double[] x, int n, double a, double b, double[] tail) {
        double[] e = errors;
        for (int i = 0; i <= m && i < n; i++) {
            e[i] = 0;
        }
        double sse = 0;
        for (int i = m + 1; i < n; i++) {
            double w = x[i] - x[i - 1] - x[i - m] + x[i - m - 1];
            double ei = w - a * e[i - 1] - b * e[i - m] - a * b * e[i - m - 1];
            e[i] = ei;
            sse += ei * ei;
        }
        if (tail != null) {
            System.arraycopy(e, n - m - 1, tail, 0, m + 1);
        }
        return sse;
    }

    @Override
    public void update(double value) {
        checkArgument(Double.isFinite(value), "values must be finite");
        history.add(value);
        long n = history.count;
        if (fittedAt >= 0) {
            double w = value - history.back(1) - history.back(m) + history.back(m + 1);
            residuals.add(w - theta * residuals.back(0) - seasonalTheta * residuals.back(m - 1)
                    - theta * seasonalTheta * residuals.back(m));
        }
        if (n >= 4L * m && (fittedAt < 0 || n - fittedAt >= refitEvery)) {
            fitSize = (int) Math.min(n, window);
            history.last(fitSize, values);
            optimizer.minimize(objective, v, 0.5, 200, 1e-10);
            if (fittedAt >= 0) {
                double previous = objective.value(v);
                System.arraycopy(START, 0, restart, 0, 2);
                optimizer.minimize(objective, restart, 0.5, 200, 1e-10);
                if (objective.value(restart) < previous) {
                    System.arraycopy(restart, 0, v, 0, 2);
                }
            }
            theta = bound(v[0]);
            seasonalTheta = bound(v[1]);
            css(values, fitSize, theta, seasonalTheta, tail);
            for (double e : tail) {
                residuals.add(e);
            }
            fittedAt = n;
        }
    }

    @Override
    public boolean ready() {
        return fittedAt >= 0;
    }

    @Override
    public void extrapolate(int horizon, double[] into) {
        checkState(ready(), "the airline model has not seen enough values to project; check ready()");
        checkArgument(horizon > 0 && into.length >= horizon, "horizon positive, into at least horizon long");
        int length = m + 1 + horizon;
        if (pathValues.length < length) {
            pathValues = new double[length];
            pathErrors = new double[length];
        }
        // times t - m .. t, then the projections; future errors are zero
        double[] y = pathValues;
        double[] e = pathErrors;
        for (int j = 0; j <= m; j++) {
            y[j] = history.back(m - j);
            e[j] = residuals.back(m - j);
        }
        for (int h = 1; h <= horizon; h++) {
            int j = m + h;
            e[j] = 0;
            double w = theta * e[j - 1] + seasonalTheta * e[j - m] + theta * seasonalTheta * e[j - m - 1];
            y[j] = y[j - 1] + y[j - m] - y[j - m - 1] + w;
            into[h - 1] = y[j];
        }
    }

    /** The fitted theta. */
    public double getTheta() {
        return theta;
    }

    /** The fitted seasonal Theta. */
    public double getSeasonalTheta() {
        return seasonalTheta;
    }
}
