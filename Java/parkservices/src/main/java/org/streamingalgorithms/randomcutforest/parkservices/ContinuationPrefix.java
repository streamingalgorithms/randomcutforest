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

package org.streamingalgorithms.randomcutforest.parkservices;

import java.util.Arrays;
import java.util.function.LongToDoubleFunction;

import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Copies;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.store.ContextStore;

/**
 * Local Laplace forecasts from the observed portions of stored continuations.
 */
final class ContinuationPrefix {
    private ContinuationPrefix() {
    }

    static int read(ContextStore store, Copies local, Copies candidates, RangeVector answer, int blockSize,
            int minimumSteps, double analogFraction, double minimumSupport, boolean scoreEnergy,
            LongToDoubleFunction perturbation, double spreadMultiplier) {
        if (candidates.count < minimumSupport) {
            return 0;
        }
        double[] localDistances = new double[local.count];
        double[] localMasses = new double[local.count];
        double[] medianBlock = new double[4];
        double[] weights = new double[candidates.count];
        double[] score = new double[candidates.count];
        double[] first = new double[blockSize];
        double[] second = new double[blockSize];
        int horizon = answer.values.length / blockSize;
        for (int step = 0; step < horizon; step++) {
            int needed = Math.max(step + 1, minimumSteps);
            double distance = bandwidthDistance(local, candidates, needed, localDistances, localMasses, medianBlock);
            if (!Double.isFinite(distance)) {
                return step;
            }
            double scale = Math.max(Double.MIN_NORMAL, Math.sqrt(analogFraction) * Math.sqrt(distance));
            double closest = Double.POSITIVE_INFINITY;
            for (int i = 0; i < candidates.count; i++) {
                if (candidates.steps[i] >= needed) {
                    closest = Math.min(closest, candidates.l1[i]);
                }
            }
            double best = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < candidates.count; i++) {
                double logWeight = candidates.steps[i] >= needed
                        ? Math.log(candidates.mass[i]) - (candidates.l1[i] - closest) / scale - score[i]
                        : Double.NEGATIVE_INFINITY;
                weights[i] = logWeight;
                best = Math.max(best, logWeight);
            }
            double total = 0, squareTotal = 0;
            for (int i = 0; i < candidates.count; i++) {
                double weight = Math.exp(weights[i] - best);
                weights[i] = weight;
                total += weight;
                squareTotal += weight * weight;
            }
            if (!(squareTotal > 0) || total / Math.sqrt(squareTotal) < Math.sqrt(minimumSupport) - 1e-12) {
                return step;
            }
            Arrays.fill(first, 0);
            Arrays.fill(second, 0);
            for (int i = 0; i < candidates.count; i++) {
                int index = candidates.index[i];
                double weight = weights[i] / total;
                if (weight > 0) {
                    double delta = perturbation == null ? 0
                            : perturbation.applyAsDouble(store.getSequence(index) + step + 1);
                    for (int j = 0; j < blockSize; j++) {
                        double value = store.continuationAt(index, step, j) + delta;
                        first[j] += weight * value;
                        second[j] += weight * value * value;
                    }
                }
                // The mark for this lead enters the energy only on the next lead.
                if (scoreEnergy && candidates.steps[i] > step + 1) {
                    score[i] += store.markEnergy(index, step);
                }
            }
            for (int j = 0; j < blockSize; j++) {
                int offset = step * blockSize + j;
                double width = spreadMultiplier * Math.sqrt(Math.max(0, second[j] - first[j] * first[j]));
                answer.values[offset] = (float) first[j];
                answer.lower[offset] = (float) (first[j] - width);
                answer.upper[offset] = (float) (first[j] + width);
            }
        }
        return horizon;
    }

    private static double bandwidthDistance(Copies local, Copies candidates, int needed, double[] distances,
            double[] masses, double[] medianBlock) {
        int count = 0;
        double mass = 0;
        for (int i = 0; i < local.count; i++) {
            if (local.steps[i] >= needed) {
                distances[count] = local.d2[i];
                masses[count++] = local.mass[i];
                mass += local.mass[i];
            }
        }
        if (count > 0) {
            return ContinuationDiffusion.weightedSplit(distances, masses, 0, count - 1, Math.floor(mass / 2) + 1,
                    medianBlock);
        }
        // An immature query leaf can hide other candidates. In that case the
        // second nearest eligible history supplies the squared bandwidth distance.
        double closest = Double.POSITIVE_INFINITY, second = Double.POSITIVE_INFINITY;
        for (int i = 0; i < candidates.count; i++) {
            if (candidates.steps[i] >= needed) {
                double distance = candidates.d2[i];
                if (distance < closest) {
                    second = closest;
                    closest = distance;
                } else if (distance < second) {
                    second = distance;
                }
            }
        }
        return Double.isFinite(second) ? second : closest;
    }
}
