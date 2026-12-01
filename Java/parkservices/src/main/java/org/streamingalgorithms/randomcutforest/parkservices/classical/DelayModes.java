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

/**
 * The three-point discrete Legendre modes of a delay vector of a scalar series
 * observed on a fixed clock. For a = x(t), b = x(t - r) and c = x(t - 2r) they
 * are
 *
 * <pre>
 *   level      (a + b + c) / sqrt(3)
 *   difference (a - c) / sqrt(2)
 *   bend       (a - 2b + c) / sqrt(6)
 * </pre>
 *
 * an orthonormal rotation of (a, b, c). Every mode is in the units of x: values
 * are added and subtracted, never divided by the time between them, so no time
 * scale is chosen and none is needed. The rotation keeps every Euclidean
 * distance between delay vectors, so any method that sees only those distances
 * (a radial kernel, a nearest-neighbour rule) reads the modes and the delays
 * alike, while a method that cuts along axes does not. To leading order in the
 * window w = r dt the modes are sqrt(3) x, sqrt(2) w x' and w^2 x'' / sqrt(6):
 * the window, through the delay r, sets how much of the motion the difference
 * and the bend show, against the level and against the noise.
 * <p>
 * Delay coordinates and their choice: Packard, Crutchfield, Farmer and Shaw,
 * Geometry from a time series, Phys. Rev. Lett. 45 (1980); Takens, Detecting
 * strange attractors in turbulence, Lecture Notes in Math. 898 (1981); Sauer,
 * Yorke and Casdagli, Embedology, J. Stat. Phys. 65 (1991). Principal
 * coordinates of delay vectors: Broomhead and King, Extracting qualitative
 * dynamics from experimental data, Physica D 20 (1986). The delay: Fraser and
 * Swinney, Independent coordinates for strange attractors from mutual
 * information, Phys. Rev. A 33 (1986). The dimension: Kennel, Brown and
 * Abarbanel, Determining embedding dimension for phase-space reconstruction
 * using a geometrical construction, Phys. Rev. A 45 (1992). The window under
 * noise, with a prediction experiment on the x coordinate of Lorenz '63:
 * Casdagli, Eubank, Farmer and Gibson, State space reconstruction in the
 * presence of noise, Physica D 51 (1991). The Legendre modes as the principal
 * directions of short windows: Gibson, Farmer, Casdagli and Eubank, An analytic
 * approach to practical state space reconstruction, Physica D 57 (1992). Delays
 * of x for kernel analog forecasting of Lorenz '63 at spacing 0.01: Alexander
 * and Giannakis, Operator-theoretic framework for forecasting nonlinear time
 * series with kernel analog techniques, Physica D (2020), arXiv:1906.00464.
 */
public final class DelayModes {

    /** The number of modes. */
    public static final int WIDTH = 3;

    static final double R2 = Math.sqrt(2), R3 = Math.sqrt(3), R6 = Math.sqrt(6);

    private DelayModes() {
    }

    /**
     * The modes of (a, b, c) = (x(t), x(t - r), x(t - 2r)), written at
     * into[offset..offset+2].
     */
    public static void modes(double a, double b, double c, double[] into, int offset) {
        into[offset] = (a + b + c) / R3;
        into[offset + 1] = (a - c) / R2;
        into[offset + 2] = (a - 2 * b + c) / R6;
    }

    /**
     * The modes of a series at index t with delay r; the first values of the series
     * stand in for those before it.
     */
    public static void modes(double[] series, int t, int r, double[] into, int offset) {
        checkArgument(r > 0, "the delay must be positive");
        checkArgument(t >= 0 && t < series.length, "index outside the series");
        modes(series[t], series[Math.max(0, t - r)], series[Math.max(0, t - 2 * r)], into, offset);
    }

    /**
     * x(t) from modes at m[offset..offset+2]: the inverse rotation's first value.
     */
    public static double current(double[] m, int offset) {
        return m[offset] / R3 + m[offset + 1] / R2 + m[offset + 2] / R6;
    }

    /** x(t - r) from modes at m[offset..offset+2]. */
    public static double lagged(double[] m, int offset) {
        return m[offset] / R3 - 2 * m[offset + 2] / R6;
    }

    /** x(t - 2r) from modes at m[offset..offset+2]. */
    public static double twiceLagged(double[] m, int offset) {
        return m[offset] / R3 - m[offset + 1] / R2 + m[offset + 2] / R6;
    }
}
