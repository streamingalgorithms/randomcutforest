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
 * The two-scale Lorenz '96 system (Lorenz, Predictability, 1996), with K slow
 * variables x(k) and J fast variables z(j, k) for each:
 * 
 * <pre>
 * dx(k)/dt   = -x(k-1) (x(k-2) - x(k+1)) - x(k) + F + (hx / J) sum_j z(j, k),
 * dz(j,k)/dt = (-z(j+1,k) (z(j+2,k) - z(j-1,k)) - z(j,k) + hy x(k)) / epsilon,
 * </pre>
 * 
 * x periodic in k, and the fast variables joined in one helix: z(j + J, k) =
 * z(j, k + 1). The defaults are those of Giannakis et al. (2023): K = 9, J = 8,
 * epsilon = 1/128, hx = -0.8, hy = 1; their regimes are F = 5 (periodic), 6.9
 * (quasi-periodic) and 10 (chaotic). The state is laid out as their
 * TwoPhaseLorenz96.m lays it out, reshape(y, [K, J + 1]) in MATLAB: x(k) at k,
 * then z(j, k) at K + j K + k, for k in [0, K) and j in [0, J). The slow
 * variables are the first K entries.
 */
public final class TwoScaleLorenz96 implements OdeSystem {
    public final int slow, fast;
    public final double forcing, epsilon, hx, hy;
    final int dimension;

    public TwoScaleLorenz96(double forcing) {
        this(9, 8, forcing, 1.0 / 128, -0.8, 1.0);
    }

    public TwoScaleLorenz96(int slow, int fast, double forcing, double epsilon, double hx, double hy) {
        checkArgument(slow >= 3 && fast >= 3, "K and J must each be at least 3");
        checkArgument(epsilon > 0 && Double.isFinite(epsilon) && Double.isFinite(forcing) && Double.isFinite(hx)
                && Double.isFinite(hy), "epsilon positive, all finite");
        this.slow = slow;
        this.fast = fast;
        this.forcing = forcing;
        this.epsilon = epsilon;
        this.hx = hx;
        this.hy = hy;
        this.dimension = slow * (fast + 1);
    }

    @Override
    public int dimension() {
        return dimension;
    }

    /** The index of z(j, k) for any integer j and k, through the helix. */
    public int fastIndex(int k, int j) {
        int kk = Math.floorMod(k + Math.floorDiv(j, fast), slow);
        return slow + Math.floorMod(j, fast) * slow + kk;
    }

    @Override
    public void derivative(double[] y, double[] d) {
        int K = slow, J = fast;
        for (int k = 0; k < K; k++) {
            int km1 = (k + K - 1) % K, km2 = (k + K - 2) % K, kp1 = (k + 1) % K;
            double sum = 0;
            for (int j = 0; j < J; j++) {
                sum += y[K + j * K + k];
            }
            d[k] = -y[km1] * (y[km2] - y[kp1]) - y[k] + forcing + (hx / J) * sum;
            for (int j = 0; j < J; j++) {
                int at = K + j * K + k;
                d[at] = (-y[fastIndex(k, j + 1)] * (y[fastIndex(k, j + 2)] - y[fastIndex(k, j - 1)]) - y[at]
                        + hy * y[k]) / epsilon;
            }
        }
    }

    /**
     * The uniform equilibrium: every x(k) = F / (1 - hx hy), every z(j, k) = hy
     * x(k). There is none when hx hy = 1 and F is not 0, and a line of them when F
     * is 0.
     */
    public double[] equilibrium() {
        checkState(1 - hx * hy != 0, "hx hy = 1: no single uniform equilibrium");
        double x = forcing / (1 - hx * hy);
        double[] e = new double[dimension];
        for (int i = 0; i < dimension; i++) {
            e[i] = (i < slow) ? x : hy * x;
        }
        return e;
    }
}
