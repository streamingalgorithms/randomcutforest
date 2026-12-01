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
 *
 * This file has changed significantly from its original form which carried
 * this notice.
 *
 * Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

import static java.lang.Math.min;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.streamingalgorithms.randomcutforest.returntypes.ConditionalTreeSample;
import org.streamingalgorithms.randomcutforest.returntypes.SampleSummary;
import org.streamingalgorithms.randomcutforest.store.IPointStoreView;
import org.streamingalgorithms.randomcutforest.summarization.EpsilonNet;
import org.streamingalgorithms.randomcutforest.summarization.Summarizer;
import org.streamingalgorithms.randomcutforest.util.Weighted;

public class ConditionalSampleSummarizer {

    /**
     * this limits the number of valueswe would see per dimension; note that it may
     * be hard to interpret a larger list
     */
    public static int MAX_NUMBER_OF_TYPICAL_PER_DIMENSION = 2;

    /**
     * the maximum size of the typical points array, irrespective of the number of
     * missing dimensions
     */
    public static int MAX_NUMBER_OF_TYPICAL_ELEMENTS = 5;

    /**
     * the array of missing dimension indices
     */
    protected int[] missingDimensions;

    /**
     * the query point, where we are inferring the missing values indicated by
     * missingDimensions[0], missingDimensions[1], ... etc.
     */
    protected float[] queryPoint;

    /**
     * a control parameter; =0 corresponds to (near) random samples and =1
     * correponds to more central (low anomaly score) samples
     */
    protected double centrality;

    /**
     * a boolean that determines if the summarization should use the missing
     * dimensions or the full dimensions.
     */
    protected boolean project = false;

    protected int numberOfReps = 1;

    protected double shrinkage = 0;

    protected int shingleSize = 1;

    protected final IPointStoreView<float[]> store;
    protected final boolean[] isMissing;

    public ConditionalSampleSummarizer(int[] missingDimensions, float[] queryPoint, double centrality, boolean project,
            int numberOfReps, double shrinkage, int shingleSize, IPointStoreView<float[]> store) {
        this.missingDimensions = Arrays.copyOf(missingDimensions, missingDimensions.length);
        this.queryPoint = Arrays.copyOf(queryPoint, queryPoint.length);
        this.centrality = centrality;
        this.project = project;
        this.numberOfReps = numberOfReps;
        this.shrinkage = shrinkage;
        this.shingleSize = shingleSize;
        this.store = store;
        this.isMissing = new boolean[queryPoint.length];
        for (int d : this.missingDimensions) {
            this.isMissing[d] = true;
        }
    }

    private float coord(ConditionalTreeSample e, int i) {
        if (store == null) {
            return e.leafPoint[i]; // test/legacy path: sample carries its own coords
        }
        return isMissing[i] ? store.valueAt(e.pointStoreIndex, i) : queryPoint[i];
    }

    // the coordinate indices the summary is computed over (identity / last-block /
    // projected-to-missing), computed ONCE per summarize call.
    private int[] outputIndices() {
        int dimension = queryPoint.length;
        if (project) {
            return missingDimensions; // summary over the missing coords only
        }
        if (shingleSize == 1) {
            int[] all = new int[dimension];
            for (int i = 0; i < dimension; i++) {
                all[i] = i;
            }
            return all;
        }
        int block = dimension / shingleSize; // last shingle block
        int[] tail = new int[block];
        for (int j = 0; j < block; j++) {
            tail[j] = dimension - block + j;
        }
        return tail;
    }

    // one sample -> its coordinate row over outIdx, read query-or-store (owned
    // array).
    private float[] rowOf(ConditionalTreeSample e, int[] outIdx) {
        float[] r = new float[outIdx.length];
        for (int j = 0; j < outIdx.length; j++) {
            r[j] = coord(e, outIdx[j]);
        }
        return r;
    }

    public SampleSummary summarize(List<ConditionalTreeSample> alist) {
        checkArgument(alist.size() > 0, "incorrect call to summarize");
        return summarize(alist, true);
    }

    // the centrality filter: how many of the samples, sorted by distance, are kept
    private int central(List<ConditionalTreeSample> sorted, double totalWeight) {
        int num = 0;
        if (centrality > 0) {
            double threshold = centrality * sorted.get(0).distance + 1e-6;
            double currentWeight = 0;
            int alwaysInclude = 0;
            double remainderWeight = totalWeight;
            while (sorted.get(alwaysInclude).distance == 0) {
                remainderWeight -= sorted.get(alwaysInclude).weight;
                ++alwaysInclude;
                if (alwaysInclude == sorted.size()) {
                    break;
                }
            }
            for (int j = 1; j < sorted.size(); j++) {
                if ((currentWeight < remainderWeight / 3 && currentWeight + sorted.get(j).weight >= remainderWeight / 3)
                        || (currentWeight < remainderWeight / 2
                                && currentWeight + sorted.get(j).weight >= remainderWeight / 2)) {
                    threshold = centrality * sorted.get(j).distance;
                }
                currentWeight += sorted.get(j).weight;
            }
            threshold += (1 - centrality) * sorted.get(sorted.size() - 1).distance;
            while (num < sorted.size() && sorted.get(num).distance <= threshold) {
                ++num;
            }
        } else {
            num = sorted.size();
        }
        return num;
    }

    /**
     * The epsilon-net reading of the conditional field ({@link EpsilonNet}): the
     * samples the centrality filter keeps, each a row over the summary's
     * coordinates (the query's values, the missing ones from the sample's leaf),
     * weighted by its weight and, with energy weights, also by exp(-energy / E), E
     * the weighted median energy of the kept samples; the weighted mean of the
     * net's heaviest cell. Each tree's sample counts on its own, with its own
     * energy. The samples are read, not changed: call this before summarize, which
     * merges duplicate samples in place.
     *
     * @param alist         the conditional field
     * @param energyWeights whether the partition energy weighs the samples
     * @return a row over the summary's coordinates, or null for no samples
     */
    public float[] heaviestCellMean(List<ConditionalTreeSample> alist, boolean energyWeights) {
        if (alist.isEmpty()) {
            return null;
        }
        ArrayList<ConditionalTreeSample> sorted = new ArrayList<>(alist);
        sorted.sort((o1, o2) -> Double.compare(o1.distance, o2.distance));
        double totalWeight = 0;
        for (ConditionalTreeSample e : sorted) {
            totalWeight += e.weight;
        }
        int num = central(sorted, totalWeight);
        int[] outIdx = outputIndices();
        float[][] rows = new float[num][];
        double[] weights = new double[num];
        for (int j = 0; j < num; j++) {
            rows[j] = rowOf(sorted.get(j), outIdx);
            weights[j] = sorted.get(j).weight;
        }
        if (energyWeights) {
            double scale = medianEnergy(sorted, num);
            if (scale > 0 && Double.isFinite(scale)) {
                for (int j = 0; j < num; j++) {
                    double energy = sorted.get(j).energy;
                    if (!Double.isNaN(energy)) {
                        weights[j] *= Math.exp(-energy / scale);
                    }
                }
            }
        }
        return EpsilonNet.heaviestCellMean(rows, weights, num);
    }

    // the weighted median energy of the first num samples; NaN when none has one
    private static double medianEnergy(List<ConditionalTreeSample> samples, int num) {
        double[][] pairs = new double[num][];
        int m = 0;
        double total = 0;
        for (int j = 0; j < num; j++) {
            ConditionalTreeSample e = samples.get(j);
            if (!Double.isNaN(e.energy)) {
                pairs[m++] = new double[] { e.energy, e.weight };
                total += e.weight;
            }
        }
        if (m == 0) {
            return Double.NaN;
        }
        Arrays.sort(pairs, 0, m, (a, b) -> Double.compare(a[0], b[0]));
        double running = 0;
        for (int j = 0; j < m; j++) {
            running += pairs[j][1];
            if (running >= total / 2) {
                return pairs[j][0];
            }
        }
        return pairs[m - 1][0];
    }

    public SampleSummary summarize(List<ConditionalTreeSample> alist, boolean addTypical) {
        double totalWeight = alist.size();
        List<ConditionalTreeSample> newList = ConditionalTreeSample.dedup(alist);
        newList.sort((o1, o2) -> Double.compare(o1.distance, o2.distance));

        final int[] outIdx = outputIndices();

        if (!addTypical) {
            final List<ConditionalTreeSample> samples = newList;
            final int[] out = outIdx;
            return new SampleSummary(new SampleSummary.CoordReader() {
                public int count() {
                    return samples.size();
                }

                public int dimension() {
                    return out.length;
                }

                public float value(int k, int j) {
                    return coord(samples.get(k), out[j]); // query-or-store, zero copy
                }

                public float weight(int k) {
                    return (float) samples.get(k).weight;
                }
            }, SampleSummary.DEFAULT_PERCENTILE);
        }

        // ---- centrality filtering: distance/weight only, coordinates untouched ----
        int num = central(newList, totalWeight);

        // typical points still wrap in Weighted for Summarizer.summarize (clustering).
        // That Weighted stays until the deferred columnar PR; the rows are now built
        // from the store (owned arrays), so nothing reads leafPoint here either.
        ArrayList<Weighted<float[]>> typicalPoints = new ArrayList<>();
        for (int j = 0; j < num; j++) {
            ConditionalTreeSample e = newList.get(j);
            typicalPoints.add(new Weighted<>(rowOf(e, outIdx), (float) e.weight));
        }
        int maxAllowed = min(queryPoint.length * MAX_NUMBER_OF_TYPICAL_PER_DIMENSION, MAX_NUMBER_OF_TYPICAL_ELEMENTS);
        maxAllowed = min(maxAllowed, num);

        SampleSummary projectedSummary = Summarizer.summarize(typicalPoints, maxAllowed, num, false,
                Summarizer::L2distance, 72, false, numberOfReps, shrinkage);

        return new SampleSummary(typicalPoints, projectedSummary);
    }

}
