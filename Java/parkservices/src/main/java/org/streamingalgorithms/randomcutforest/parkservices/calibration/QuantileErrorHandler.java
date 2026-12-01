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

package org.streamingalgorithms.randomcutforest.parkservices.calibration;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.Arrays;

import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * Bands for the projections of any forecaster, from the errors of its own past
 * projections. At every step the handler is given the actual value and then the
 * forecaster's projections of the next forecastHorizon values; it returns the
 * projections with a lower and an upper band.
 *
 * <ul>
 * <li>Each step k of the horizon and each input coordinate keeps a window of
 * the last errorHorizon errors of the projections made k + 1 steps before their
 * actual, error = actual - projection, in order of arrival and sorted. A new
 * error replaces the oldest by one shift of the sorted window: nothing is
 * sorted again and nothing is allocated after construction.</li>
 * <li>The band of a projection v at step k is [v + q(a), v + q(b)], with q the
 * quantiles of the step's window. The levels start at a = lowerProbability and
 * b = 1 - upperProbability, so that a fraction lowerProbability of the actuals
 * is expected below the band and upperProbability above it.</li>
 * <li>With shiftToMedian, the published point is v + q(1/2): the projection
 * corrected so that its error has median zero at every step. The errors are
 * always those of the projections as given, so the correction does not feed
 * back into them. The median is used and not the mean: the actuals can carry
 * anomalies, and the mean would follow them.</li>
 * <li>With a positive adaptationRate g, each level moves after every settled
 * actual by the misses of its own side, a += g (lowerProbability - miss below)
 * and b -= g (upperProbability - miss above), held in [0, 1], as adaptive
 * conformal inference does; with g = 0 the levels stay fixed.</li>
 * <li>A projection may come with positive scales. The windows then hold error /
 * scale, and the band is v + scale [q(a), q(b)].</li>
 * <li>An actual given with include false settles nothing: its errors do not
 * enter the windows and do not move the levels. A forecaster that flags
 * anomalies can keep them out this way.</li>
 * <li>Until a step's window holds minimumErrors errors, the band of that step
 * is the projection alone (zero width) and isCalibrated is false.</li>
 * </ul>
 * The handler expects one call of update and then one of issue per step, in
 * that order; the projection issued k + 1 calls of issue ago is the one settled
 * at step k.
 */
public class QuantileErrorHandler {

    public static final double DEFAULT_PROBABILITY = 0.1;
    public static final int DEFAULT_ERROR_HORIZON = 256;
    public static final int DEFAULT_MINIMUM_ERRORS = 20;

    final int inputLength;
    final int forecastHorizon;
    final int errorHorizon;
    final double lowerProbability;
    final double upperProbability;
    final double adaptationRate;
    final boolean shiftToMedian;
    final int minimumErrors;

    // the last forecastHorizon issues, slot = issue number mod forecastHorizon:
    // projection, scale, and the band issued (NaN while uncalibrated); each slot
    // holds forecastHorizon * inputLength entries
    final float[] pastValues;
    final float[] pastScales;
    final float[] pastLower;
    final float[] pastUpper;
    long issued;

    // per index = step * inputLength + coordinate: the window of errors, in order
    // of arrival (a ring) and sorted; its size and the ring position of the next
    final float[] errors;
    final float[] sorted;
    final int[] size;
    final int[] next;
    // per index: the lower and upper levels
    final double[] levels;
    // per index: settled actuals with a calibrated band, misses below and above
    final long[] settled;
    final long[] below;
    final long[] above;

    public QuantileErrorHandler(Builder builder) {
        checkArgument(builder.inputLength > 0, "input length must be positive");
        checkArgument(builder.forecastHorizon > 0, "forecast horizon must be positive");
        checkArgument(builder.errorHorizon > 0, "error horizon must be positive");
        checkArgument(
                builder.lowerProbability > 0 && builder.upperProbability > 0
                        && builder.lowerProbability + builder.upperProbability < 1,
                "probabilities in (0, 1), sum below 1");
        checkArgument(builder.adaptationRate >= 0 && builder.adaptationRate < 1, "adaptation rate in [0, 1)");
        checkArgument(builder.minimumErrors > 0 && builder.minimumErrors <= builder.errorHorizon,
                "minimum errors in [1, error horizon]");
        inputLength = builder.inputLength;
        forecastHorizon = builder.forecastHorizon;
        errorHorizon = builder.errorHorizon;
        lowerProbability = builder.lowerProbability;
        upperProbability = builder.upperProbability;
        adaptationRate = builder.adaptationRate;
        shiftToMedian = builder.shiftToMedian;
        minimumErrors = builder.minimumErrors;
        int length = forecastHorizon * inputLength;
        pastValues = new float[forecastHorizon * length];
        pastScales = new float[forecastHorizon * length];
        pastLower = new float[forecastHorizon * length];
        pastUpper = new float[forecastHorizon * length];
        errors = new float[length * errorHorizon];
        sorted = new float[length * errorHorizon];
        size = new int[length];
        next = new int[length];
        levels = new double[2 * length];
        for (int idx = 0; idx < length; idx++) {
            levels[2 * idx] = lowerProbability;
            levels[2 * idx + 1] = 1 - upperProbability;
        }
        settled = new long[length];
        below = new long[length];
        above = new long[length];
    }

    /**
     * For mappers: the state as saved. The sorted windows are rebuilt from the
     * windows in order of arrival.
     */
    public QuantileErrorHandler(Builder builder, long issued, float[] pastValues, float[] pastScales, float[] pastLower,
            float[] pastUpper, float[] errors, int[] size, int[] next, double[] levels, long[] settled, long[] below,
            long[] above) {
        this(builder);
        int length = forecastHorizon * inputLength;
        checkArgument(issued >= 0, "issued cannot be negative");
        checkArgument(
                pastValues.length == forecastHorizon * length && pastScales.length == pastValues.length
                        && pastLower.length == pastValues.length && pastUpper.length == pastValues.length,
                "incorrect length of past issues");
        checkArgument(errors.length == length * errorHorizon, "incorrect length of errors");
        checkArgument(
                size.length == length && next.length == length && levels.length == 2 * length
                        && settled.length == length && below.length == length && above.length == length,
                "incorrect length of counts");
        this.issued = issued;
        System.arraycopy(pastValues, 0, this.pastValues, 0, pastValues.length);
        System.arraycopy(pastScales, 0, this.pastScales, 0, pastScales.length);
        System.arraycopy(pastLower, 0, this.pastLower, 0, pastLower.length);
        System.arraycopy(pastUpper, 0, this.pastUpper, 0, pastUpper.length);
        System.arraycopy(errors, 0, this.errors, 0, errors.length);
        System.arraycopy(levels, 0, this.levels, 0, levels.length);
        System.arraycopy(settled, 0, this.settled, 0, length);
        System.arraycopy(below, 0, this.below, 0, length);
        System.arraycopy(above, 0, this.above, 0, length);
        for (int idx = 0; idx < length; idx++) {
            checkArgument(size[idx] >= 0 && size[idx] <= errorHorizon, "incorrect window size");
            checkArgument(next[idx] >= 0 && next[idx] < errorHorizon, "incorrect window position");
            checkArgument(size[idx] == errorHorizon || next[idx] == size[idx], "a window fills from its start");
            this.size[idx] = size[idx];
            this.next[idx] = next[idx];
            int base = idx * errorHorizon;
            System.arraycopy(errors, base, sorted, base, size[idx]);
            Arrays.sort(sorted, base, base + size[idx]);
        }
    }

    /** As update(actual, true), for a single input coordinate. */
    public void update(double actual) {
        checkArgument(inputLength == 1, "use update(float[], boolean)");
        settle(0, (float) actual, true);
        settleLevels(0, (float) actual, true);
    }

    /**
     * Settles the projections issued 1 .. forecastHorizon steps ago against the
     * actual: each enters the window of the step it was made for, unless include is
     * false. A NaN coordinate of the actual settles nothing.
     *
     * @param actual  the actual values, one per input coordinate
     * @param include false to keep this actual out of the windows and the levels
     */
    public void update(float[] actual, boolean include) {
        checkArgument(actual.length == inputLength, "incorrect input length");
        for (int j = 0; j < inputLength; j++) {
            settle(j, actual[j], include);
            settleLevels(j, actual[j], include);
        }
    }

    // the misses of the issued bands move the levels and the counts
    private void settleLevels(int j, float actual, boolean include) {
        if (!include || Float.isNaN(actual)) {
            return;
        }
        int length = forecastHorizon * inputLength;
        for (int k = 0; k < forecastHorizon && k < issued; k++) {
            int idx = k * inputLength + j;
            int at = (int) ((issued - 1 - k) % forecastHorizon) * length + idx;
            float lower = pastLower[at];
            if (Float.isNaN(lower)) {
                continue;
            }
            int missBelow = (actual < lower) ? 1 : 0;
            int missAbove = (actual > pastUpper[at]) ? 1 : 0;
            settled[idx]++;
            below[idx] += missBelow;
            above[idx] += missAbove;
            if (adaptationRate > 0) {
                levels[2 * idx] = clamp(levels[2 * idx] + adaptationRate * (lowerProbability - missBelow));
                levels[2 * idx + 1] = clamp(levels[2 * idx + 1] - adaptationRate * (upperProbability - missAbove));
            }
        }
    }

    private static double clamp(double level) {
        return Math.min(1, Math.max(0, level));
    }

    // the errors of the projections of coordinate j enter their windows
    private void settle(int j, float actual, boolean include) {
        if (!include || Float.isNaN(actual)) {
            return;
        }
        int length = forecastHorizon * inputLength;
        for (int k = 0; k < forecastHorizon && k < issued; k++) {
            int idx = k * inputLength + j;
            int at = (int) ((issued - 1 - k) % forecastHorizon) * length + idx;
            float value = pastValues[at];
            if (!Float.isNaN(value)) {
                add(idx, (actual - value) / pastScales[at]);
            }
        }
    }

    // one error into the window of idx, replacing the oldest when it is full
    private void add(int idx, float error) {
        int base = idx * errorHorizon;
        int n = size[idx];
        if (n == errorHorizon) {
            float oldest = errors[base + next[idx]];
            int i = Arrays.binarySearch(sorted, base, base + n, oldest);
            System.arraycopy(sorted, i + 1, sorted, i, base + n - i - 1);
            n--;
        }
        errors[base + next[idx]] = error;
        next[idx] = (next[idx] + 1) % errorHorizon;
        int pos = Arrays.binarySearch(sorted, base, base + n, error);
        if (pos < 0) {
            pos = -pos - 1;
        }
        System.arraycopy(sorted, pos, sorted, pos + 1, base + n - pos);
        sorted[pos] = error;
        size[idx] = n + 1;
    }

    /**
     * The quantile at level p of the window of a step and coordinate, by linear
     * interpolation; NaN for an empty window.
     */
    public double quantile(int step, int coordinate, double p) {
        checkArgument(step >= 0 && step < forecastHorizon, "incorrect step");
        checkArgument(coordinate >= 0 && coordinate < inputLength, "incorrect coordinate");
        checkArgument(p >= 0 && p <= 1, "level in [0, 1]");
        return quantile(step * inputLength + coordinate, p);
    }

    private double quantile(int idx, double p) {
        int n = size[idx];
        if (n == 0) {
            return Double.NaN;
        }
        int base = idx * errorHorizon;
        double x = p * (n - 1);
        int i = (int) Math.floor(x);
        return (i + 1 < n) ? sorted[base + i] + (x - i) * (sorted[base + i + 1] - sorted[base + i]) : sorted[base + i];
    }

    /** As issue(projection, null, into), into a new RangeVector. */
    public RangeVector issue(float[] projection) {
        RangeVector answer = new RangeVector(projection.length);
        issue(projection, null, answer);
        return answer;
    }

    /**
     * Stores a projection and writes it, with its bands, into a RangeVector. The
     * projection is indexed step * inputLength + coordinate, as a forecast is.
     *
     * @param projection the forecaster's projections of the next forecastHorizon
     *                   values
     * @param scale      positive scales, one per entry of the projection, or null
     *                   for errors in the input's units
     * @param into       the answer, of the projection's length: the point (the
     *                   projection, or with shiftToMedian the projection plus the
     *                   median error) and the band, which always holds the point
     */
    public void issue(float[] projection, float[] scale, RangeVector into) {
        int length = forecastHorizon * inputLength;
        checkArgument(projection.length == length, "incorrect projection length");
        checkArgument(scale == null || scale.length == length, "incorrect scale length");
        checkArgument(into.values.length == length, "incorrect answer length");
        int slot = (int) (issued % forecastHorizon) * length;
        for (int idx = 0; idx < length; idx++) {
            float v = projection[idx];
            float s = (scale == null) ? 1 : scale[idx];
            checkArgument(s > 0, "scales must be positive");
            pastValues[slot + idx] = v;
            pastScales[slot + idx] = s;
            float point = v, lower = v, upper = v;
            if (size[idx] >= minimumErrors && !Float.isNaN(v)) {
                lower = (float) (v + s * quantile(idx, levels[2 * idx]));
                upper = (float) (v + s * quantile(idx, levels[2 * idx + 1]));
                if (shiftToMedian) {
                    point = (float) (v + s * quantile(idx, 0.5));
                }
                lower = Math.min(lower, point);
                upper = Math.max(upper, point);
                pastLower[slot + idx] = lower;
                pastUpper[slot + idx] = upper;
            } else {
                pastLower[slot + idx] = pastUpper[slot + idx] = Float.NaN;
            }
            into.values[idx] = point;
            into.lower[idx] = lower;
            into.upper[idx] = upper;
        }
        issued++;
    }

    /** Whether the bands of a step and coordinate come from enough errors. */
    public boolean isCalibrated(int step, int coordinate) {
        return size[step * inputLength + coordinate] >= minimumErrors;
    }

    /** The errors in the window of a step and coordinate. */
    public int getErrorCount(int step, int coordinate) {
        return size[step * inputLength + coordinate];
    }

    /**
     * The fraction of the settled actuals, of a step and coordinate, below the band
     * issued for them; NaN before any.
     */
    public double getMissRateBelow(int step, int coordinate) {
        int idx = step * inputLength + coordinate;
        return (settled[idx] == 0) ? Double.NaN : (double) below[idx] / settled[idx];
    }

    /** As getMissRateBelow, above the band. */
    public double getMissRateAbove(int step, int coordinate) {
        int idx = step * inputLength + coordinate;
        return (settled[idx] == 0) ? Double.NaN : (double) above[idx] / settled[idx];
    }

    /** The current lower and upper levels of a step and coordinate. */
    public double[] getLevels(int step, int coordinate) {
        int idx = step * inputLength + coordinate;
        return new double[] { levels[2 * idx], levels[2 * idx + 1] };
    }

    public int getInputLength() {
        return inputLength;
    }

    public int getForecastHorizon() {
        return forecastHorizon;
    }

    public int getErrorHorizon() {
        return errorHorizon;
    }

    public double getLowerProbability() {
        return lowerProbability;
    }

    public double getUpperProbability() {
        return upperProbability;
    }

    public double getAdaptationRate() {
        return adaptationRate;
    }

    public boolean isShiftToMedian() {
        return shiftToMedian;
    }

    public int getMinimumErrors() {
        return minimumErrors;
    }

    public long getIssued() {
        return issued;
    }

    // copies, for the mapper
    float[] copyOf(float[] array) {
        return Arrays.copyOf(array, array.length);
    }

    public float[] getPastValues() {
        return copyOf(pastValues);
    }

    public float[] getPastScales() {
        return copyOf(pastScales);
    }

    public float[] getPastLower() {
        return copyOf(pastLower);
    }

    public float[] getPastUpper() {
        return copyOf(pastUpper);
    }

    /** The windows in order of arrival; the sorted copies are not saved. */
    public float[] getErrors() {
        return copyOf(errors);
    }

    public int[] getSize() {
        return Arrays.copyOf(size, size.length);
    }

    public int[] getNext() {
        return Arrays.copyOf(next, next.length);
    }

    public double[] getLevels() {
        return Arrays.copyOf(levels, levels.length);
    }

    public long[] getSettled() {
        return Arrays.copyOf(settled, settled.length);
    }

    public long[] getBelow() {
        return Arrays.copyOf(below, below.length);
    }

    public long[] getAbove() {
        return Arrays.copyOf(above, above.length);
    }

    public static Builder builder() {
        return new Builder();
    }

    public static class Builder {
        protected int inputLength = 1;
        protected int forecastHorizon;
        protected int errorHorizon = DEFAULT_ERROR_HORIZON;
        protected double lowerProbability = DEFAULT_PROBABILITY;
        protected double upperProbability = DEFAULT_PROBABILITY;
        protected double adaptationRate = 0;
        protected boolean shiftToMedian = false;
        protected int minimumErrors = DEFAULT_MINIMUM_ERRORS;

        public Builder inputLength(int inputLength) {
            this.inputLength = inputLength;
            return this;
        }

        public Builder forecastHorizon(int forecastHorizon) {
            this.forecastHorizon = forecastHorizon;
            return this;
        }

        public Builder errorHorizon(int errorHorizon) {
            this.errorHorizon = errorHorizon;
            return this;
        }

        /** The probability expected below the band. */
        public Builder lowerProbability(double lowerProbability) {
            this.lowerProbability = lowerProbability;
            return this;
        }

        /** The probability expected above the band. */
        public Builder upperProbability(double upperProbability) {
            this.upperProbability = upperProbability;
            return this;
        }

        public Builder adaptationRate(double adaptationRate) {
            this.adaptationRate = adaptationRate;
            return this;
        }

        public Builder shiftToMedian(boolean shiftToMedian) {
            this.shiftToMedian = shiftToMedian;
            return this;
        }

        public Builder minimumErrors(int minimumErrors) {
            this.minimumErrors = minimumErrors;
            return this;
        }

        public QuantileErrorHandler build() {
            return new QuantileErrorHandler(this);
        }
    }
}