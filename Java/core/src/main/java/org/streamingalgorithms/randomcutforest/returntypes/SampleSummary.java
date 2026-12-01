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
 * This file is significantly modified from its original version which had the
 * following notice.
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

package org.streamingalgorithms.randomcutforest.returntypes;

import static java.lang.Math.max;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.toDoubleArray;
import static org.streamingalgorithms.randomcutforest.CommonUtils.toFloatArray;

import java.util.Arrays;
import java.util.List;

import org.streamingalgorithms.randomcutforest.util.Weighted;

public class SampleSummary {

    public static double DEFAULT_PERCENTILE = 0.9;

    /**
     * a collection of summarized points (reminiscent of typical sets from the
     * perspective of information theory, Cover and Thomas, Chapter 3) which should
     * be the mean/median of a spatially continuous distribution with central
     * tendency. If the input is a collection of samples that correspond to an union
     * of two such well separated distributions, for example as in the example data
     * of RCF paper then the output should be the two corresponding central points.
     */
    public float[][] summaryPoints;

    /**
     * a measure of comparison among the typical points;
     */
    public float[] relativeWeight;

    // some measure of the extent of the points
    public float[][] measure;

    /**
     * number of samples, often the number of summary
     */
    public double weightOfSamples;
    /**
     * the global mean
     */
    public float[] mean;

    public float[] median;

    /**
     * This is the global deviation, without any filtering on the TreeSamples
     */
    public float[] deviation;

    /**
     * an upper percentile corresponding to the points, computed agnostic to
     * dimension
     */
    public float[] upper;

    /**
     * a lower percentile corresponding to the points
     */
    public float[] lower;

    public SampleSummary(int dimensions) {
        this.weightOfSamples = 0;
        this.summaryPoints = new float[1][];
        this.summaryPoints[0] = new float[dimensions];
        this.relativeWeight = new float[1];
        this.measure = new float[1][];
        this.measure[0] = new float[dimensions];
        this.median = new float[dimensions];
        this.mean = new float[dimensions];
        this.deviation = new float[dimensions];
        this.upper = new float[dimensions];
        this.lower = new float[dimensions];
    }

    // for older tests
    public SampleSummary(float[] point) {
        this(toDoubleArray(point), 1.0f);
    }

    public SampleSummary(double[] point, float weight) {
        this(point.length);
        this.weightOfSamples = weight;
        this.summaryPoints[0] = toFloatArray(point);
        this.relativeWeight[0] = weight;
        this.measure[0] = new float[point.length];
        System.arraycopy(this.summaryPoints[0], 0, this.median, 0, point.length);
        System.arraycopy(this.summaryPoints[0], 0, this.mean, 0, point.length);
        System.arraycopy(this.summaryPoints[0], 0, this.upper, 0, point.length);
        System.arraycopy(this.summaryPoints[0], 0, this.lower, 0, point.length);
    }

    void addTypical(float[][] summaryPoints, float[] relativeWeight, float[][] measure) {
        checkArgument(summaryPoints.length == relativeWeight.length, "incorrect lengths of fields");
        checkArgument(summaryPoints.length == measure.length, "incorrect lengths of fields");
        if (summaryPoints.length > 0) {
            int dimension = summaryPoints[0].length;
            this.summaryPoints = new float[summaryPoints.length][];
            this.measure = new float[summaryPoints.length][];
            for (int i = 0; i < summaryPoints.length; i++) {
                checkArgument(dimension == summaryPoints[i].length, " incorrect length points");
                checkArgument(dimension == measure[i].length, " incorrect length points");
                this.summaryPoints[i] = Arrays.copyOf(summaryPoints[i], dimension);
                this.measure[i] = Arrays.copyOf(measure[i], dimension);
            }
            this.relativeWeight = Arrays.copyOf(relativeWeight, relativeWeight.length);
        }
    }

    public SampleSummary(List<Weighted<float[]>> points, SampleSummary clusters) {
        this(points, DEFAULT_PERCENTILE);
        this.addTypical(clusters.summaryPoints, clusters.relativeWeight, clusters.measure);
    }

    public SampleSummary(List<Weighted<float[]>> points, float[][] summaryPoints, float[] relativeWeight,
            float[] measure, double percentile) {
        this(points, percentile);
        float[][] transformedMeasure = new float[measure.length][];
        double factor = 0;
        for (int j = 0; j < this.upper.length; j++) {
            factor += max(0, this.upper[j] - this.lower[j]);
        }
        for (int i = 0; i < measure.length; i++) {
            transformedMeasure[i] = new float[this.upper.length];
            for (int j = 0; j < this.upper.length; j++) {
                transformedMeasure[i][j] = (factor == 0) ? 0
                        : (float) (max(0, this.upper[j] - this.lower[j]) * measure[i] / factor);
            }
        }
        this.addTypical(summaryPoints, relativeWeight, transformedMeasure);
    }

    public SampleSummary(List<Weighted<float[]>> points, float[][] summaryPoints, float[] relativeWeight,
            float[] measure) {
        this(points, summaryPoints, relativeWeight, measure, DEFAULT_PERCENTILE);
    }

    public SampleSummary(List<Weighted<float[]>> points) {
        this(points, DEFAULT_PERCENTILE);
    }

    // ---- helpers (add as private static members) ----

    protected static int sortableInt(float f) {
        int b = Float.floatToIntBits(f);
        return b ^ ((b >> 31) & 0x7fffffff);
    }

    protected static float decodeValue(long key) {
        int sk = (int) (key >> 32);
        int bits = sk ^ ((sk >> 31) & 0x7fffffff); // inverse of sortableInt
        return Float.intBitsToFloat(bits);
    }

    // Weighted prefix quantile over the sorted packed keys.

    /**
     * The lower, median and upper picks of n samples of weight one, exactly as the
     * constructors pick them at this percentile: the same keys, the same sort and
     * the same prefix rule. A weighted pick depends only on the multiset of (value,
     * weight), so merging equal samples into one of their summed weight, as the
     * conditional summary does before it summarizes, picks the same values. keys
     * holds at least n entries of scratch, ones at least n entries of 1f. Writes
     * out[0], out[1], out[2]: lower, median, upper.
     *
     * @deprecated the weights are one; use
     *             {@link #pickUnitWeights(float[], int, double, long[], float[])}
     */
    @Deprecated
    public static void pickUnitWeights(float[] values, int n, double percentile, long[] keys, float[] ones,
            float[] out) {
        pickUnitWeights(values, n, percentile, keys, out);
    }

    /**
     * The lower, median and upper picks of n samples of weight one, exactly as the
     * constructors pick them at this percentile: the same keys, the same sort and
     * the same prefix rule, whose running sum of ones reaches a target at a known
     * position, so each pick is read there. keys holds at least n entries of
     * scratch. Writes out[0], out[1], out[2]: lower, median, upper.
     */
    public static void pickUnitWeights(float[] values, int n, double percentile, long[] keys, float[] out) {
        checkArgument(n > 0, "point list cannot be empty");
        for (int k = 0; k < n; k++) {
            float v = values[k];
            if (Float.isNaN(v) || !Float.isFinite(v)) {
                throw new IllegalArgumentException(" improper input, must be finite, non-NaN values");
            }
            keys[k] = ((long) sortableInt(v) << 32) | (k & 0xffffffffL);
        }
        Arrays.sort(keys, 0, n);
        double totalWeight = n;
        out[0] = decodeValue(keys[unitPick(n, totalWeight * (1.0 - percentile))]);
        out[1] = decodeValue(keys[unitPick(n, totalWeight / 2.0)]);
        out[2] = decodeValue(keys[unitPick(n, totalWeight * percentile)]);
    }

    // the position weightedPick stops at over n weights of one: the first t with
    // t + 1 >= target, and the last when none is (a target beyond n, or NaN)
    private static int unitPick(int n, double target) {
        if (!(target <= n)) {
            return n - 1;
        }
        if (target <= 1) {
            return 0;
        }
        return (int) Math.ceil(target) - 1;
    }

    protected static float weightedPick(long[] sorted, float[] w, int n, double target) {
        double cumulative = 0.0;
        for (int t = 0; t < n; t++) {
            cumulative += w[(int) (sorted[t] & 0xffffffffL)];
            if (cumulative >= target) {
                return decodeValue(sorted[t]);
            }
        }
        return decodeValue(sorted[n - 1]); // target beyond total weight -> max value
    }

    public SampleSummary(float[][] coords, float[] weights, double percentile) {
        checkArgument(coords.length > 0, "point list cannot be empty");
        checkArgument(coords.length == weights.length, "coords and weights length mismatch");
        checkArgument(percentile > 0.5, " has to be more than 0.5");
        checkArgument(percentile < 1.0, "has to be less than 1");

        final int n = coords.length;
        final int dimension = coords[0].length;

        final double[] coordinateSum = new double[dimension];
        final double[] coordinateSumSquare = new double[dimension];
        double totalWeight = 0;
        for (int k = 0; k < n; k++) {
            float[] row = coords[k];
            checkArgument(row.length == dimension, "points have to be of same length");
            float weight = weights[k];
            checkArgument(!Float.isNaN(weight), " weights must be non-NaN values ");
            checkArgument(Float.isFinite(weight), " weights must be finite ");
            checkArgument(weight >= 0, "weights have to be non-negative");
            totalWeight += weight;
            for (int i = 0; i < dimension; i++) {
                float v = row[i];
                // plain branch, not checkArgument(cond, () -> ...): the lazy supplier was a
                // per-coordinate closure alloc (n x dimension per summary).
                if (Float.isNaN(v) || !Float.isFinite(v)) {
                    throw new IllegalArgumentException(
                            " improper input, in coordinate, must be finite, non-NaN values");
                }
                coordinateSum[i] += v * weight;
                coordinateSumSquare[i] += v * v * weight;
            }
        }
        checkArgument(totalWeight > 0, " weights cannot all be 0");

        this.weightOfSamples = totalWeight;
        this.mean = new float[dimension];
        this.deviation = new float[dimension];
        this.median = new float[dimension];
        this.upper = new float[dimension];
        this.lower = new float[dimension];
        for (int i = 0; i < dimension; i++) {
            this.mean[i] = (float) (coordinateSum[i] / totalWeight);
            this.deviation[i] = (float) Math.sqrt(max(0.0, coordinateSumSquare[i] / totalWeight - mean[i] * mean[i]));
        }

        final long[] packed = new long[n]; // reused across dimensions
        final double lowerTarget = totalWeight * (1.0 - percentile);
        final double medianTarget = totalWeight / 2.0;
        final double upperTarget = totalWeight * percentile;
        for (int i = 0; i < dimension; i++) {
            for (int k = 0; k < n; k++) {
                packed[k] = ((long) sortableInt(coords[k][i]) << 32) | (k & 0xffffffffL);
            }
            Arrays.sort(packed); // signed long sort == ascending float order (stable by index)
            this.lower[i] = weightedPick(packed, weights, n, lowerTarget);
            this.median[i] = weightedPick(packed, weights, n, medianTarget);
            this.upper[i] = weightedPick(packed, weights, n, upperTarget);
        }
    }

    // --- ADAPTER
    public SampleSummary(List<Weighted<float[]>> points, double percentile) {
        this(coordsOf(points), weightsOf(points), percentile);
    }

    private static float[][] coordsOf(List<Weighted<float[]>> points) {
        final int n = points.size();
        final float[][] c = new float[n][];
        for (int k = 0; k < n; k++) {
            c[k] = points.get(k).index; // shared by reference (SoA ctor does not retain it)
        }
        return c;
    }

    private static float[] weightsOf(List<Weighted<float[]>> points) {
        final int n = points.size();
        final float[] w = new float[n];
        for (int k = 0; k < n; k++) {
            w[k] = points.get(k).weight;
        }
        return w;
    }

    public interface CoordReader {
        int count(); // number of samples

        int dimension(); // number of output coordinates

        float value(int k, int j); // coordinate j of sample k, read on demand

        float weight(int k);
    }

    public SampleSummary(CoordReader r, double percentile) {
        final int n = r.count();
        final int dimension = r.dimension();
        checkArgument(n > 0, "point list cannot be empty");
        checkArgument(percentile > 0.5, " has to be more than 0.5");
        checkArgument(percentile < 1.0, "has to be less than 1");

        final double[] coordinateSum = new double[dimension];
        final double[] coordinateSumSquare = new double[dimension];
        double totalWeight = 0;
        for (int k = 0; k < n; k++) {
            float weight = r.weight(k);
            checkArgument(!Float.isNaN(weight) && Float.isFinite(weight) && weight >= 0, "bad weight");
            totalWeight += weight;
            for (int i = 0; i < dimension; i++) {
                float v = r.value(k, i);
                if (Float.isNaN(v) || !Float.isFinite(v)) {
                    throw new IllegalArgumentException(" improper input, must be finite, non-NaN values");
                }
                coordinateSum[i] += v * weight;
                coordinateSumSquare[i] += v * v * weight;
            }
        }
        checkArgument(totalWeight > 0, " weights cannot all be 0");

        this.weightOfSamples = totalWeight;
        this.mean = new float[dimension];
        this.deviation = new float[dimension];
        this.median = new float[dimension];
        this.upper = new float[dimension];
        this.lower = new float[dimension];
        for (int i = 0; i < dimension; i++) {
            this.mean[i] = (float) (coordinateSum[i] / totalWeight);
            this.deviation[i] = (float) Math.sqrt(max(0.0, coordinateSumSquare[i] / totalWeight - mean[i] * mean[i]));
        }

        final long[] packed = new long[n];
        final double lowerTarget = totalWeight * (1.0 - percentile);
        final double medianTarget = totalWeight / 2.0;
        final double upperTarget = totalWeight * percentile;
        final float[] weights = new float[n];
        for (int k = 0; k < n; k++) {
            weights[k] = r.weight(k);
        }
        for (int i = 0; i < dimension; i++) {
            for (int k = 0; k < n; k++) {
                packed[k] = ((long) sortableInt(r.value(k, i)) << 32) | (k & 0xffffffffL);
            }
            Arrays.sort(packed);
            this.lower[i] = weightedPick(packed, weights, n, lowerTarget);
            this.median[i] = weightedPick(packed, weights, n, medianTarget);
            this.upper[i] = weightedPick(packed, weights, n, upperTarget);
        }
    }

}