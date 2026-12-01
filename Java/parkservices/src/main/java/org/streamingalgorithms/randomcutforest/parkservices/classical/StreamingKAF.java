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

import java.util.Random;

/**
 * Streaming kernel analog forecasting (KAF) after Giannakis, Henriksen, Tropp
 * and Ward, Learning to forecast dynamical systems from streaming data, SIAM J.
 * Appl. Dyn. Syst. 22(2), 2023, their Algorithm 3: ridge regression of the
 * responses on random Fourier features of the input, with the feature
 * covariance kept as a one-pass Nystrom sketch and truncated to its leading
 * eigendirections.
 * <ul>
 * <li>Features: phi(x) = sqrt(2 / s) cos(theta_i + w_i . x), i &lt; s, with w_i
 * ~ N(0, 2 gamma I) and theta_i uniform on [0, 2 pi), drawn once (Rahimi and
 * Recht, 2007), so that phi(x) . phi(x') approximates the Gaussian kernel
 * exp(-gamma |x - x'|^2).</li>
 * <li>Training: each pair (x, g), g the m responses of x (for instance its
 * future values at several leads), adds phi phi^T Omega to the sketch Y of C =
 * sum phi phi^T, with Omega a fixed s by r Gaussian test matrix, and g phi^T to
 * G = sum g phi^T. Nothing else of the pair is kept.</li>
 * <li>Fit: the stable Nystrom approximation of Tropp, Yurtsever, Udell and
 * Cevher (SIAM J. Matrix Anal. Appl. 38(4), 2017, Algorithm 3) gives C ~ U
 * Lambda U^T; the leading l eigenpairs are kept and W = G U (Lambda + mu
 * max(Lambda))^-1 U^T, with mu = 1e-6 as in Giannakis et al.</li>
 * <li>Forecast: W phi(x), in O(s d + s l + m l), with no training data.</li>
 * </ul>
 * With centered set, phi and g are centered by their training means: C and G
 * become the centered cross products (exactly, from the kept sums), and the
 * forecast is mean(g) + W (phi(x) - mean(phi)); the paper does not center.
 * <p>
 * Assumptions, as in the paper: the pairs are representative of the queries
 * (stationary and on the same support), and gamma is chosen for the data. Far
 * from the training inputs the exact kernel vanishes, but the finite random
 * features oscillate, so nothing guarantees that the forecast reverts: it is W
 * phi(x), or mean(g) + W (phi(x) - mean(phi)) when centered, and even where W
 * phi(x) is small the centered forecast keeps the offset mean(g) - W mean(phi).
 * The sketch costs O(s r) per pair and O(s r) memory; a fit costs O(s r^2 +
 * r^3). Allocates at construction; fits reuse their buffers. Not thread safe.
 */
public final class StreamingKAF {
    public static final double RIDGE = 1e-6;

    final int d, m, s, r, l;
    final boolean centered;
    final double[] w; // s by d, row-major
    final double[] theta;
    final double[] omega; // s by r
    final double[] y; // the sketch C Omega, s by r
    final double[] g; // sum of g phi^T, m by s
    final double[] sumPhi, sumV, sumG;
    long count;
    // per pair
    final double[] phi, v;
    // the fit
    final double[] u; // s by l, the kept eigenvectors of C, row-major
    final double[] p; // m by l: G U (Lambda + mu max)^-1
    final double[] meanPhi, meanG;
    final double[] lambda;
    final double[] work; // s by r
    final double[] b, chol; // r by r
    final double[] z; // l
    final SymmetricEigen eigen;
    boolean fitted;
    double nu;

    /**
     * @param dimension the length d of an input
     * @param responses the number m of responses of each pair
     * @param features  the number s of random features
     * @param rank      the number l of eigendirections kept, at most features; the
     *                  sketch has r = min(2 l, s) columns (twofold oversampling, as
     *                  in the paper), and min(l, r) directions are kept
     * @param gamma     the inverse squared bandwidth of the Gaussian kernel
     * @param centered  whether to center features and responses
     * @param seed      the seed of the features and of the test matrix
     */
    public StreamingKAF(int dimension, int responses, int features, int rank, double gamma, boolean centered,
            long seed) {
        checkArgument(dimension > 0 && responses > 0 && features > 0, "dimensions must be positive");
        checkArgument(rank > 0 && rank <= features, "the rank must be in [1, features]");
        checkArgument(gamma > 0 && Double.isFinite(gamma), "gamma must be positive");
        this.d = dimension;
        this.m = responses;
        this.s = features;
        this.r = Math.min(2 * rank, features);
        this.l = Math.min(rank, r);
        this.centered = centered;
        Random random = new Random(seed);
        w = new double[s * d];
        theta = new double[s];
        double scale = Math.sqrt(2 * gamma);
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < d; j++) {
                w[i * d + j] = scale * random.nextGaussian();
            }
            theta[i] = 2 * Math.PI * random.nextDouble();
        }
        omega = new double[s * r];
        for (int i = 0; i < omega.length; i++) {
            omega[i] = random.nextGaussian();
        }
        y = new double[s * r];
        g = new double[m * s];
        sumPhi = new double[s];
        sumV = new double[r];
        sumG = new double[m];
        phi = new double[s];
        v = new double[r];
        u = new double[s * l];
        p = new double[m * l];
        meanPhi = new double[s];
        meanG = new double[m];
        lambda = new double[l];
        work = new double[s * r];
        b = new double[r * r];
        chol = new double[r * r];
        z = new double[l];
        eigen = new SymmetricEigen(r);
    }

    public int features() {
        return s;
    }

    public int rank() {
        return l;
    }

    public int sketchColumns() {
        return r;
    }

    public long pairs() {
        return count;
    }

    public boolean fitted() {
        return fitted;
    }

    /** The doubles kept between pairs: features, test matrix, sketch, sums, fit. */
    public long memory() {
        return (long) s * d + s + 2L * s * r + (long) m * s + s + r + m + (long) s * l + (long) m * l + s + m + l;
    }

    // phi(x) into into
    void features(double[] x, double[] into) {
        double norm = Math.sqrt(2.0 / s);
        for (int i = 0; i < s; i++) {
            double a = theta[i];
            int o = i * d;
            for (int j = 0; j < d; j++) {
                a += w[o + j] * x[j];
            }
            into[i] = norm * Math.cos(a);
        }
    }

    /** Adds one pair: input x[0 .. d), responses response[0 .. m). */
    public void train(double[] x, double[] response) {
        features(x, phi);
        java.util.Arrays.fill(v, 0);
        for (int i = 0; i < s; i++) {
            double f = phi[i];
            int o = i * r;
            for (int j = 0; j < r; j++) {
                v[j] += omega[o + j] * f;
            }
        }
        for (int i = 0; i < s; i++) {
            double f = phi[i];
            int o = i * r;
            for (int j = 0; j < r; j++) {
                y[o + j] += f * v[j];
            }
            sumPhi[i] += f;
        }
        for (int j = 0; j < r; j++) {
            sumV[j] += v[j];
        }
        for (int q = 0; q < m; q++) {
            double gq = response[q];
            int o = q * s;
            for (int i = 0; i < s; i++) {
                g[o + i] += gq * phi[i];
            }
            sumG[q] += gq;
        }
        count++;
    }

    /** Fits W from the pairs so far; forecasts use the latest fit. */
    public void fit() {
        checkState(count > 0, "no pairs to fit");
        double n = count;
        // the sketch of the (centered) covariance
        double norm = 0;
        for (int i = 0; i < s; i++) {
            int o = i * r;
            double c = centered ? sumPhi[i] / n : 0;
            for (int j = 0; j < r; j++) {
                double x = y[o + j] - c * sumV[j];
                work[o + j] = x;
                norm += x * x;
            }
        }
        if (!(norm > 0)) {
            java.util.Arrays.fill(p, 0);
            java.util.Arrays.fill(u, 0);
            finishMeans(n);
            fitted = true;
            return;
        }
        // shift nu = sqrt(s) eps(|Y|): Y_nu = Y + nu Omega, B = Omega^T Y_nu; grown
        // tenfold until B is numerically positive definite
        nu = Math.sqrt(s) * Math.ulp(Math.sqrt(norm));
        double added = 0;
        while (true) {
            for (int i = 0; i < work.length; i++) {
                work[i] += (nu - added) * omega[i];
            }
            added = nu;
            java.util.Arrays.fill(b, 0);
            for (int i = 0; i < s; i++) {
                int o = i * r;
                for (int a = 0; a < r; a++) {
                    double om = omega[o + a];
                    if (om == 0) {
                        continue;
                    }
                    int ob = a * r;
                    for (int c = 0; c <= a; c++) {
                        b[ob + c] += om * work[o + c];
                    }
                }
            }
            // B is symmetric; its lower triangle, computed directly, is all the
            // factorization reads
            if (cholesky()) {
                break;
            }
            checkState(nu < 1e300, "the sketch has no positive definite core");
            nu = Math.max(10 * nu, Math.ulp(1.0) * Math.sqrt(norm));
        }
        // F = Y_nu R^-1, R the upper Cholesky factor (B = R^T R, R^T = chol lower)
        for (int i = 0; i < s; i++) {
            int o = i * r;
            for (int c = 0; c < r; c++) {
                double x = work[o + c];
                for (int k = 0; k < c; k++) {
                    x -= work[o + k] * chol[c * r + k];
                }
                work[o + c] = x / chol[c * r + c];
            }
        }
        // F^T F = V Sigma^2 V^T; the eigenvalues of C are Sigma^2 - nu
        java.util.Arrays.fill(b, 0);
        for (int i = 0; i < s; i++) {
            int o = i * r;
            for (int a = 0; a < r; a++) {
                double fa = work[o + a];
                if (fa == 0) {
                    continue;
                }
                int ob = a * r;
                for (int c = 0; c <= a; c++) {
                    b[ob + c] += fa * work[o + c];
                }
            }
        }
        eigen.decompose(b, r, r);
        double top = Math.max(0, eigen.value(r - 1) - nu);
        // U = F V Sigma^-1 for the leading l, and the regularized inverse
        for (int k = 0; k < l; k++) {
            int e = r - 1 - k;
            double sigma2 = eigen.value(e);
            lambda[k] = Math.max(0, sigma2 - nu);
            double[] vec = eigen.vector(e);
            double inv = (sigma2 > 0) ? 1 / Math.sqrt(sigma2) : 0;
            for (int i = 0; i < s; i++) {
                int o = i * r;
                double x = 0;
                for (int c = 0; c < r; c++) {
                    x += work[o + c] * vec[c];
                }
                u[i * l + k] = x * inv;
            }
        }
        finishMeans(n);
        // P = G_c U D, G_c = G - sum(g) mean(phi)^T when centered
        for (int q = 0; q < m; q++) {
            int og = q * s;
            for (int k = 0; k < l; k++) {
                double x = 0;
                for (int i = 0; i < s; i++) {
                    double gi = g[og + i] - (centered ? sumG[q] * meanPhi[i] : 0);
                    x += gi * u[i * l + k];
                }
                double denominator = lambda[k] + RIDGE * top;
                p[q * l + k] = (denominator > 0) ? x / denominator : 0;
            }
        }
        fitted = true;
    }

    // the lower Cholesky factor of b into chol; false unless positive definite
    boolean cholesky() {
        for (int a = 0; a < r; a++) {
            for (int c = 0; c <= a; c++) {
                double x = b[a * r + c];
                for (int k = 0; k < c; k++) {
                    x -= chol[a * r + k] * chol[c * r + k];
                }
                if (a == c) {
                    if (!(x > 0)) {
                        return false;
                    }
                    chol[a * r + a] = Math.sqrt(x);
                } else {
                    chol[a * r + c] = x / chol[c * r + c];
                }
            }
        }
        return true;
    }

    void finishMeans(double n) {
        for (int i = 0; i < s; i++) {
            meanPhi[i] = centered ? sumPhi[i] / n : 0;
        }
        for (int q = 0; q < m; q++) {
            meanG[q] = centered ? sumG[q] / n : 0;
        }
    }

    /** Writes the m forecasts of input x into into[0 .. m), from the latest fit. */
    public void forecast(double[] x, double[] into) {
        checkState(fitted, "not fitted");
        features(x, phi);
        java.util.Arrays.fill(z, 0);
        for (int i = 0; i < s; i++) {
            double f = phi[i] - meanPhi[i];
            int o = i * l;
            for (int k = 0; k < l; k++) {
                z[k] += u[o + k] * f;
            }
        }
        for (int q = 0; q < m; q++) {
            double x0 = meanG[q];
            int o = q * l;
            for (int k = 0; k < l; k++) {
                x0 += p[o + k] * z[k];
            }
            into[q] = x0;
        }
    }

    /**
     * The k-th largest eigenvalue of the (centered) feature covariance in the
     * latest fit.
     */
    public double eigenvalue(int k) {
        return lambda[k];
    }
}
