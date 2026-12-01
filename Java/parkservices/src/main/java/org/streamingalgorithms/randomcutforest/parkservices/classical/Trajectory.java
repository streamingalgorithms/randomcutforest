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
 * Observations of an OdeSystem at fixed intervals dt, integrated by
 * DormandPrince. The first observation is the state after burnIn intervals (the
 * initial state itself when burnIn is 0); each later one is dt further.
 * Observation j is taken at time (burnIn + j) dt, a product rather than a sum,
 * so that the times do not drift. One Trajectory continues one path: training
 * and test blocks read from it in turn are contiguous.
 */
public final class Trajectory {
    /** The tolerances of the generators of Giannakis et al. (2023). */
    public static final double RTOL = 1e-6, ATOL = 1e-8;

    final DormandPrince integrator;
    final double dt;
    final long burnIn;
    long emitted;

    public Trajectory(OdeSystem system, double[] initial, double dt, long burnIn) {
        this(system, initial, dt, burnIn, RTOL, ATOL, dt);
    }

    public Trajectory(OdeSystem system, double[] initial, double dt, long burnIn, double rtol, double atol,
            double maxStep) {
        checkArgument(dt > 0 && Double.isFinite(dt), "the interval must be positive");
        checkArgument(burnIn >= 0, "the burn-in cannot be negative");
        this.dt = dt;
        this.burnIn = burnIn;
        integrator = new DormandPrince(system, initial, rtol, atol, maxStep);
        for (long j = 1; j <= burnIn; j++) {
            integrator.advanceTo(j * dt);
        }
    }

    /** Writes the next observation, the full state, into into[0 .. dimension). */
    public void next(double[] into) {
        integrator.advanceTo((burnIn + emitted) * dt);
        integrator.state(into);
        emitted++;
    }

    /** The time of the latest observation. */
    public double time() {
        return integrator.time();
    }

    public long emitted() {
        return emitted;
    }

    public long acceptedSteps() {
        return integrator.acceptedSteps();
    }
}
