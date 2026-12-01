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

package org.streamingalgorithms.randomcutforest.imputation;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.List;

import org.streamingalgorithms.randomcutforest.returntypes.ConditionalTreeSample;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.returntypes.SampleSummary;

/**
 * How a forest fills a missing block from its trees' completions: each tree's
 * walk settles on a leaf, the query with its missing values taken from that
 * leaf is the tree's completion, and the {@link Combination} turns the
 * completions into the block. Immutable; {@link #DEFAULT} is MEDIAN. The forest
 * keeps no such setting: a caller passes one to
 * {@code RandomCutForest.imputeMissingValues} and
 * {@code RandomCutForest.extrapolateWithRanges}, whose overloads without one
 * use DEFAULT. Centrality stays an argument of those calls, as it is per call.
 *
 * <p>
 * The static methods are the combinations and the copies of a block into the
 * query and the ranges, shared by the forest's paths.
 */
public final class ImputeConfig {

    /**
     * How the trees' completions are combined into the block.
     */
    public enum Combination {
        /**
         * Each missing coordinate is the median over all the trees on its own
         * (coordinatewise); for a block of several coordinates this can combine values
         * of distant points, and the block filled need not be one any tree proposed.
         */
        MEDIAN,
        /**
         * The heaviest cluster of the conditional summary's typical points (addTypical:
         * the completions nearest the query, clustered), read as its representative,
         * the per-coordinate weighted median of the cluster's members: its values come
         * from the cluster's members, but the block filled need not be one any tree
         * proposed.
         */
        TYPICAL,
        /**
         * The heaviest cell of an epsilon net over the completions the centrality
         * filter keeps, read as the weighted mean of its members
         * (ConditionalSampleSummarizer.heaviestCellMean, EpsilonNet); each tree's
         * completion weighs one. The block filled is an average and need not be one any
         * tree proposed.
         */
        NET,
        /**
         * As NET, each tree's completion weighed by exp(-energy / E): its partition
         * energy (ConditionalTreeSample.energy) over the weighted median energy of the
         * completions kept.
         */
        ENERGY_NET
    }

    /**
     * MEDIAN.
     */
    public static final ImputeConfig DEFAULT = new ImputeConfig(Combination.MEDIAN);

    private final Combination combination;

    public ImputeConfig(Combination combination) {
        checkArgument(combination != null, "combination cannot be null");
        this.combination = combination;
    }

    /**
     * The configuration of a combination: DEFAULT for MEDIAN.
     */
    public static ImputeConfig of(Combination combination) {
        return (combination == Combination.MEDIAN) ? DEFAULT : new ImputeConfig(combination);
    }

    public Combination getCombination() {
        return combination;
    }

    /**
     * True when the block is the coordinatewise median, which the forest reads from
     * the leaves the walks settle on without building a summary.
     */
    public boolean isMedian() {
        return combination == Combination.MEDIAN;
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof ImputeConfig && ((ImputeConfig) o).combination == combination;
    }

    @Override
    public int hashCode() {
        return combination.hashCode();
    }

    @Override
    public String toString() {
        return "ImputeConfig[" + combination + "]";
    }

    /**
     * A conditional summary and the values that fill the missing coordinates, over
     * the summary's coordinates.
     */
    public static final class Completion {
        public final SampleSummary summary;
        public final float[] values;

        public Completion(SampleSummary summary, float[] values) {
            this.summary = summary;
            this.values = values;
        }
    }

    /**
     * The completion of a conditional field under a combination: the summary of the
     * field, and the block the combination reads from it (its median when the
     * combination has no reading). NET and ENERGY_NET read the field before it is
     * summarized, since summarizing merges duplicate samples in place.
     *
     * @param combination how the completions are combined
     * @param summarizer  the summarizer of the field's query and missing indexes
     * @param field       the trees' completions, one per tree
     * @return the summary and the values
     */
    public static Completion complete(Combination combination, ConditionalSampleSummarizer summarizer,
            List<ConditionalTreeSample> field) {
        if (combination == Combination.NET || combination == Combination.ENERGY_NET) {
            float[] net = summarizer.heaviestCellMean(field, combination == Combination.ENERGY_NET);
            SampleSummary summary = summarizer.summarize(field, false);
            return new Completion(summary, (net != null) ? net : summary.median);
        }
        boolean typical = (combination == Combination.TYPICAL);
        return read(combination, summarizer.summarize(field, typical));
    }

    /**
     * The block a combination reads from a conditional summary: TYPICAL its
     * heaviest representative, any other its median (and TYPICAL too when the
     * summary has no representative). For MEDIAN and TYPICAL the summary is the
     * whole completion; NET and ENERGY_NET read the field, see {@link #complete}.
     */
    public static Completion read(Combination combination, SampleSummary summary) {
        float[] values = (combination == Combination.TYPICAL) ? typical(summary) : null;
        return new Completion(summary, (values != null) ? values : summary.median);
    }

    /**
     * The representative of the summary's heaviest cluster, or null when it has
     * none.
     */
    public static float[] typical(SampleSummary summary) {
        if (summary.summaryPoints == null || summary.summaryPoints.length == 0 || summary.relativeWeight == null) {
            return null;
        }
        int best = 0;
        for (int k = 1; k < summary.summaryPoints.length; k++) {
            if (summary.relativeWeight[k] > summary.relativeWeight[best]) {
                best = k;
            }
        }
        return summary.summaryPoints[best];
    }

    /**
     * The MEDIAN combination of one coordinate: lower, median and upper over the
     * trees' values, each tree of weight one, as the conditional summary picks them
     * at the percentile. keys holds at least n entries of scratch; writes out[0],
     * out[1], out[2].
     */
    public static void quantiles(float[] values, int n, double percentile, long[] keys, float[] out) {
        SampleSummary.pickUnitWeights(values, n, percentile, keys, out);
    }

    /**
     * Copies length values of a block, from position from of its value, lower and
     * upper arrays (lower and upper may be the summary's ranges, or the same arrays
     * as the values), into the query at queryAt and into the ranges at resultAt.
     */
    public static void copyBlock(float[] values, float[] lower, float[] upper, int from, int length, float[] query,
            int queryAt, RangeVector result, int resultAt) {
        System.arraycopy(values, from, query, queryAt, length);
        System.arraycopy(values, from, result.values, resultAt, length);
        System.arraycopy(lower, from, result.lower, resultAt, length);
        System.arraycopy(upper, from, result.upper, resultAt, length);
    }
}