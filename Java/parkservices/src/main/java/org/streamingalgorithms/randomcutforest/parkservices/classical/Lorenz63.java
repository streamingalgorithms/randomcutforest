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
 * The Lorenz '63 system (Lorenz, J. Atmos. Sci. 20, 1963),
 * 
 * <pre>
 * dx/dt = sigma (y - x), dy/dt = x (rho - z) - y, dz/dt = x y - beta z,
 * </pre>
 * 
 * with the classical sigma = 10, rho = 28, beta = 8/3 by default. In the
 * shifted coordinates of the generators of Giannakis et al., Learning to
 * forecast dynamical systems from streaming data, SIAM J. Appl. Dyn. Syst.
 * 22(2), 2023 (their Lorenz63.m), the third coordinate is z - rho: the same
 * system translated, with dy/dt = -y - x z and dz/dt = x y - beta z - beta rho.
 */
public final class Lorenz63 implements OdeSystem {

    public enum Coordinates {
        /** (x, y, z) as Lorenz wrote them. */
        STANDARD,
        /** (x, y, z - rho), as the StreamingKAF generators write them. */
        SHIFTED
    }

    public final double sigma, rho, beta;
    public final Coordinates coordinates;

    public Lorenz63(Coordinates coordinates) {
        this(10, 28, 8.0 / 3.0, coordinates);
    }

    public Lorenz63(double sigma, double rho, double beta, Coordinates coordinates) {
        checkArgument(sigma > 0 && beta > 0 && Double.isFinite(sigma) && Double.isFinite(beta) && Double.isFinite(rho),
                "sigma and beta positive, all finite");
        checkArgument(coordinates != null, "coordinates are null");
        this.sigma = sigma;
        this.rho = rho;
        this.beta = beta;
        this.coordinates = coordinates;
    }

    @Override
    public int dimension() {
        return 3;
    }

    @Override
    public void derivative(double[] s, double[] d) {
        double x = s[0], y = s[1], z = s[2];
        d[0] = sigma * (y - x);
        if (coordinates == Coordinates.STANDARD) {
            d[1] = x * (rho - z) - y;
            d[2] = x * y - beta * z;
        } else {
            d[1] = -y - x * z;
            d[2] = x * y - beta * z - beta * rho;
        }
    }
}
