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

/**
 * A classical model of a scalar stream, fed one value at a time, that projects
 * the next values from what it has seen. The models of this package are the
 * textbook ones, kept for comparison with the forest: each states, in its own
 * description, the assumptions under which its projections mean anything. They
 * do not screen their input for anomalies, and they do not report how far to
 * trust a projection; pair one with a
 * {@link org.streamingalgorithms.randomcutforest.parkservices.calibration.QuantileErrorHandler}
 * for bands.
 *
 * <p>
 * Implementations allocate at construction and, for the projections, on the
 * first call with a longer horizon than before; updates and refits reuse their
 * buffers. They are not thread safe.
 */
public interface Extrapolator {

    /** A short name, as tables print it. */
    String name();

    /** Observes the next value of the stream. */
    void update(double value);

    /** Whether the model has seen enough to project; once true, it stays true. */
    boolean ready();

    /**
     * Writes the projections of the next horizon values into into[0 .. horizon).
     *
     * @param horizon the number of values projected, at least 1
     * @param into    an array of at least horizon entries
     */
    void extrapolate(int horizon, double[] into);

    /** As extrapolate(horizon, into), into a new array. */
    default double[] extrapolate(int horizon) {
        double[] answer = new double[horizon];
        extrapolate(horizon, answer);
        return answer;
    }
}
