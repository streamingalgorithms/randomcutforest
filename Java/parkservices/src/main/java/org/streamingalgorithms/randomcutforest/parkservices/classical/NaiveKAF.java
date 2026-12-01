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

import java.util.Arrays;

/**
 * Naive kernel analog forecasting, recomputed: the forecast of Giannakis,
 * Henriksen, Tropp and Ward (SIAM J. Appl. Dyn. Syst. 22(2), 2023, their Eq. 9)
 * from the exact kernel matrix, refitted on a window of recent pairs, as
 * Holt-Winters and the airline model are refitted on the last ten seasons.
 * <p>
 * A pair is the last shingle values before a point (the input x_i) and the
 * horizon values from it (the responses y_i). At a fit, on the n pairs of the
 * window, with K_ij = exp(-gamma |x_i - x_j|^2):
 * 
 * <pre>
 * f(x) = Y^T [[K + mu I]]_l^+ k(x),   k(x)_i = exp(-gamma |x - x_i|^2),
 * </pre>
 * 
 * where [[.]]_l keeps the l largest eigenpairs and mu = 1e-6 times the largest
 * eigenvalue of K, as in the paper; nothing is centered. The bandwidth is set
 * once, by the median heuristic on the first warmup inputs, unless given. The
 * first fit comes when the window is full, the next every refitEvery steps;
 * between fits the forecast uses the latest weights and the latest window's
 * inputs.
 * <p>
 * Costs: a fit O(n^2 shingle + n^3), a forecast O(n shingle + n horizon),
 * memory O(n^2) during a fit and O(n (shingle + horizon)) between fits. All of
 * it is allocated at construction, but the scratch of the median heuristic,
 * allocated once at the end of the warmup. Assumptions: those of StreamingKAF;
 * the window is all the model knows.
 */
public final class NaiveKAF implements Extrapolator {
    public static final double RIDGE = 1e-6;

    final int shingle, horizon, window, refitEvery, rank, warmup;
    final History history;
    final double[] input, response, forecast;
    final double[] x, y; // the inputs and responses of the latest fit's window, n by shingle and n by
                         // horizon
    final double[] kernel; // n by n
    final double[] weights; // horizon by n
    final double[] row; // n
    final SymmetricEigen eigen;
    double gamma;
    boolean fitted;
    long sinceFit;

    /**
     * @param shingle    the number of past values in an input
     * @param horizon    the number of future values forecast
     * @param window     the number n of the most recent pairs a fit reads
     * @param refitEvery the number of steps between fits
     * @param rank       the number l of eigenpairs kept
     * @param gamma      the inverse squared bandwidth, or NaN for the median
     *                   heuristic on the first warmup inputs
     * @param warmup     the number of first inputs that set the bandwidth
     */
    public NaiveKAF(int shingle, int horizon, int window, int refitEvery, int rank, double gamma, int warmup) {
        checkArgument(shingle > 0 && horizon > 0 && window > 1 && refitEvery > 0 && rank > 0 && warmup > 1,
                "sizes must be positive");
        checkArgument(Double.isNaN(gamma) || gamma > 0 && Double.isFinite(gamma),
                "gamma must be positive and finite, or NaN");
        this.shingle = shingle;
        this.horizon = horizon;
        this.window = window;
        this.refitEvery = refitEvery;
        this.rank = Math.min(rank, window);
        this.warmup = warmup;
        this.gamma = gamma;
        history = new History(Math.max(window, warmup) + shingle + horizon);
        input = new double[shingle];
        response = new double[horizon];
        forecast = new double[horizon];
        x = new double[window * shingle];
        y = new double[window * horizon];
        kernel = new double[window * window];
        weights = new double[horizon * window];
        row = new double[window];
        eigen = new SymmetricEigen(window);
    }

    @Override
    public String name() {
        return "Naive-Recompute KAF";
    }

    public double gamma() {
        return gamma;
    }

    /**
     * The doubles kept: the window's pairs, the kernel matrix, the weights and the
     * eigen workspace.
     */
    public long memory() {
        return (long) window * (shingle + horizon) + 2L * window * window + (long) horizon * window
                + (long) window * window + history.ring.length;
    }

    @Override
    public void update(double value) {
        checkArgument(Double.isFinite(value), "values must be finite");
        history.add(value);
        long pairs = history.count - shingle - horizon + 1;
        if (Double.isNaN(gamma) && pairs >= warmup) {
            gamma = medianHeuristic();
        }
        if (Double.isNaN(gamma) || pairs < window) {
            return;
        }
        if (!fitted || ++sinceFit >= refitEvery) {
            fit();
            sinceFit = 0;
        }
    }

    // the pair whose responses end back steps before the newest value
    void pair(int back) {
        for (int j = 0; j < horizon; j++) {
            response[j] = history.back(back + horizon - 1 - j);
        }
        for (int j = 0; j < shingle; j++) {
            input[j] = history.back(back + horizon + shingle - 1 - j);
        }
    }

    double medianHeuristic() {
        int w = warmup;
        double[][] first = new double[w][shingle];
        long pairs = history.count - shingle - horizon + 1;
        for (int i = 0; i < w; i++) {
            pair((int) (pairs - 1 - i)); // the oldest w pairs
            System.arraycopy(input, 0, first[i], 0, shingle);
        }
        double[] d2 = new double[w * (w - 1) / 2];
        int c = 0;
        for (int i = 0; i < w; i++) {
            for (int j = 0; j < i; j++) {
                double sum = 0;
                for (int k = 0; k < shingle; k++) {
                    double e = first[i][k] - first[j][k];
                    sum += e * e;
                }
                d2[c++] = sum;
            }
        }
        Arrays.sort(d2);
        double median = d2[d2.length / 2];
        checkArgument(median > 0, "the first inputs coincide; give gamma");
        return 1 / median;
    }

    void fit() {
        int n = window;
        for (int i = 0; i < n; i++) {
            pair(n - 1 - i);
            System.arraycopy(input, 0, x, i * shingle, shingle);
            System.arraycopy(response, 0, y, i * horizon, horizon);
        }
        for (int i = 0; i < n; i++) {
            kernel[i * n + i] = 1;
            for (int j = 0; j < i; j++) {
                double k = kernelOf(x, i * shingle, x, j * shingle);
                kernel[i * n + j] = k;
                kernel[j * n + i] = k;
            }
        }
        eigen.decompose(kernel, n, n);
        double top = Math.max(0, eigen.value(n - 1));
        double mu = RIDGE * top;
        Arrays.fill(weights, 0);
        // weights = Y^T U (Lambda + mu)^-1 U^T over the l largest eigenpairs
        for (int e = n - 1; e >= n - rank; e--) {
            double denominator = Math.max(0, eigen.value(e)) + mu;
            if (!(denominator > 0)) {
                continue;
            }
            double[] u = eigen.vector(e);
            for (int h = 0; h < horizon; h++) {
                double a = 0;
                for (int i = 0; i < n; i++) {
                    a += y[i * horizon + h] * u[i];
                }
                a /= denominator;
                int o = h * n;
                for (int j = 0; j < n; j++) {
                    weights[o + j] += a * u[j];
                }
            }
        }
        fitted = true;
    }

    double kernelOf(double[] a, int ao, double[] b, int bo) {
        double sum = 0;
        for (int k = 0; k < shingle; k++) {
            double e = a[ao + k] - b[bo + k];
            sum += e * e;
        }
        return Math.exp(-gamma * sum);
    }

    @Override
    public boolean ready() {
        return fitted;
    }

    @Override
    public void extrapolate(int h, double[] into) {
        checkState(ready(), "naive KAF has not been fitted; check ready()");
        checkArgument(h > 0 && h <= horizon, "the horizon exceeds the model's");
        checkArgument(into.length >= h, "into must be at least h long");
        for (int j = 0; j < shingle; j++) {
            input[j] = history.back(shingle - 1 - j);
        }
        int n = window;
        for (int i = 0; i < n; i++) {
            row[i] = kernelOf(input, 0, x, i * shingle);
        }
        for (int k = 0; k < h; k++) {
            double f = 0;
            int o = k * n;
            for (int i = 0; i < n; i++) {
                f += weights[o + i] * row[i];
            }
            into[k] = f;
        }
    }
}
