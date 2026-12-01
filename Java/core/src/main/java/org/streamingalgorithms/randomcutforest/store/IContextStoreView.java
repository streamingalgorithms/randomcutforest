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

package org.streamingalgorithms.randomcutforest.store;

/**
 * A point store whose stored shingles are contexts: each carries the next
 * {@link #getHorizon()} blocks of the stream that followed it (its
 * continuation, or marks), and each stored block carries one byte with the
 * score energy of the shingle that ended at it.
 *
 * <p>
 * Step k of the continuation of a shingle (k = 0, ..., horizon - 1) is the
 * block of baseDimension values that arrived k + 1 steps after the shingle's
 * last block. A context is mature when all horizon steps have arrived.
 */
public interface IContextStoreView extends IPointStoreView<float[]> {

    /**
     * @return the number of steps of continuation a context carries
     */
    int getHorizon();

    /**
     * @return the number of values in one block of the stream (the input dimension
     *         before shingling)
     */
    int getBaseDimension();

    /**
     * The time of a stored point: the number of blocks the store had received
     * before the last block of its shingle (0 for the first block). Step k of its
     * continuation arrived at getSequence(index) + k + 1.
     *
     * @param index a stored point
     * @return its time
     */
    long getSequence(int index);

    /**
     * The number of steps of the continuation of a stored point that have arrived,
     * without a break in the stream (an update that advanced the shingle without
     * storing it), at most the horizon.
     *
     * @param index a stored point
     * @return the available steps, 0 to horizon
     */
    int availableSteps(int index);

    /**
     * @param index a stored point
     * @return true when all horizon steps of its continuation are available
     */
    default boolean isMature(int index) {
        return availableSteps(index) == getHorizon();
    }

    /**
     * @param index a stored point
     * @param step  0 to availableSteps(index) - 1
     * @param coord 0 to baseDimension - 1
     * @return the value of coordinate coord at that step of the continuation
     */
    float continuationAt(int index, int step, int coord);

    /**
     * Copies the first steps blocks of the continuation, steps * baseDimension
     * values, into answer from offset; no allocation.
     *
     * @param index  a stored point
     * @param steps  at most availableSteps(index)
     * @param answer the destination
     * @param offset the first position written
     */
    void getContinuationInto(int index, int steps, float[] answer, int offset);

    /**
     * The score energy of the shingle that ended at step k of the continuation: the
     * excess of its score over 1, as stored (in steps of
     * {@link ContextStore#ENERGY_STEP}, saturating at
     * {@link ContextStore#MAX_ENERGY}); 0 if no score was recorded.
     *
     * @param index a stored point
     * @param step  0 to availableSteps(index) - 1
     * @return the stored energy
     */
    double markEnergy(int index, int step);

    /**
     * @param index a stored point
     * @param steps at most availableSteps(index)
     * @return the sum of the stored energies of the first steps marks
     */
    default double markEnergySum(int index, int steps) {
        double sum = 0;
        for (int k = 0; k < steps; k++) {
            sum += markEnergy(index, k);
        }
        return sum;
    }
}