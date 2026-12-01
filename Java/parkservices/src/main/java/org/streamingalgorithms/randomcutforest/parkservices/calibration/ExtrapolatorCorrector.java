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

import static java.lang.Math.max;
import static java.lang.Math.min;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

/**
 * Corrects the projections of one forecaster, the anchor, by those of another,
 * the correction, from the record of their past errors. Where the
 * PredictorCorrector of ThresholdedRandomCutForest corrects the query from the
 * anomaly record, this corrects the answer from the forecast record.
 *
 * <ul>
 * <li>At step k of the horizon and input coordinate j the published value is w
 * a + (1 - w) c, with a the anchor's projection and c the correction's. The
 * weight w minimizes the squared error of such combinations over the past
 * projections made k + 1 steps before their actual: w = (M_cc - M_ac) / (M_aa +
 * M_cc - 2 M_ac), held in [0, 1], where M are the second moments of the errors
 * e = actual - projection about zero, so that a bias counts as error (the
 * combination of forecasts of Bates and Granger, Operational Research Quarterly
 * 20(4), 1969, uses the variances and the covariance of unbiased forecasts
 * instead).</li>
 * <li>Every moment is discounted by 1 - 1 / errorHorizon per settled
 * actual.</li>
 * <li>Until a step holds minimumErrors errors, and wherever the denominator is
 * not positive (the two projections have agreed throughout), w = 1: the anchor
 * is published unchanged.</li>
 * <li>An actual given with include false settles nothing: its errors do not
 * enter the moments and are not counted. A forecaster that flags anomalies can
 * keep them out this way.</li>
 * </ul>
 * The weights are estimated from the past; they do not guarantee the best
 * combination at the next step, where the published value can be worse than the
 * better of the two projections. The combination is unbounded in the sense that
 * a gross error of the correction passes into the answer in proportion to 1 -
 * w.
 *
 * <p>
 * The corrector expects one call of update and then one of issue per step, in
 * that order, from the first issue on; the projections issued k + 1 calls of
 * issue ago are the ones settled at step k. Nothing is allocated after
 * construction. The published value is that of EnergyCast's CORRECTED rule when
 * the anchor is its masked completion and the correction its direct probe.
 */
public class ExtrapolatorCorrector {

    public static final int DEFAULT_ERROR_HORIZON = 256;
    public static final int DEFAULT_MINIMUM_ERRORS = 20;

    final int inputLength;
    final int forecastHorizon;
    final int errorHorizon;
    final int minimumErrors;
    final int length;

    // the last forecastHorizon issues of each projection, slot = issue number mod
    // forecastHorizon; each slot holds forecastHorizon * inputLength entries
    final float[] pastAnchor;
    final float[] pastCorrection;
    // the discounted moments, per step and input coordinate
    final double[] sumAA;
    final double[] sumCC;
    final double[] sumAC;
    // the errors settled at each step
    final int[] errors;
    long issued;
    // the actual of update(double)
    final double[] scalar = new double[1];

    public ExtrapolatorCorrector(Builder builder) {
        checkArgument(builder.inputLength > 0, "a positive input length is needed");
        checkArgument(builder.forecastHorizon > 0, "a positive forecast horizon is needed");
        checkArgument(builder.errorHorizon > 1, "an error horizon above 1 is needed");
        checkArgument(builder.minimumErrors >= 0, "a nonnegative number of errors is needed");
        inputLength = builder.inputLength;
        forecastHorizon = builder.forecastHorizon;
        errorHorizon = builder.errorHorizon;
        minimumErrors = builder.minimumErrors;
        length = forecastHorizon * inputLength;
        pastAnchor = new float[forecastHorizon * length];
        pastCorrection = new float[forecastHorizon * length];
        sumAA = new double[length];
        sumCC = new double[length];
        sumAC = new double[length];
        errors = new int[forecastHorizon];
    }

    /** As update(actual, true), for a single input coordinate. */
    public void update(double actual) {
        checkArgument(inputLength == 1, "use update(double[], boolean)");
        scalar[0] = actual;
        update(scalar, true);
    }

    /**
     * Settles the projections issued 1 .. forecastHorizon steps ago against the
     * actual, unless include is false.
     *
     * @param actual  the actual values, one per input coordinate
     * @param include false to keep this actual out of the moments
     */
    public void update(double[] actual, boolean include) {
        checkArgument(actual.length == inputLength, "incorrect input length");
        if (!include) {
            return;
        }
        double factor = 1.0 - 1.0 / errorHorizon;
        for (int k = 0; k < forecastHorizon && k < issued; k++) {
            int slot = (int) ((issued - 1 - k) % forecastHorizon);
            errors[k]++;
            for (int j = 0; j < inputLength; j++) {
                int idx = k * inputLength + j;
                double ea = actual[j] - pastAnchor[slot * length + idx];
                double ec = actual[j] - pastCorrection[slot * length + idx];
                sumAA[idx] = sumAA[idx] * factor + ea * ea;
                sumCC[idx] = sumCC[idx] * factor + ec * ec;
                sumAC[idx] = sumAC[idx] * factor + ea * ec;
            }
        }
    }

    /**
     * Records the two projections of the next forecastHorizon steps and writes the
     * corrected ones into into, which may be the anchor's own array.
     *
     * @param anchor     forecastHorizon * inputLength projections, step by step
     * @param correction the same number of projections of the other forecaster
     * @param into       the corrected projections, of the same length
     */
    public void issue(float[] anchor, float[] correction, float[] into) {
        checkArgument(anchor.length == length && correction.length == length && into.length == length,
                "incorrect length of the projections");
        int slot = (int) (issued % forecastHorizon);
        System.arraycopy(anchor, 0, pastAnchor, slot * length, length);
        System.arraycopy(correction, 0, pastCorrection, slot * length, length);
        issued++;
        for (int idx = 0; idx < length; idx++) {
            double w = weight(idx);
            into[idx] = (float) (w * anchor[idx] + (1 - w) * correction[idx]);
        }
    }

    // the weight of the anchor at one entry of the horizon
    private double weight(int idx) {
        if (errors[idx / inputLength] < minimumErrors) {
            return 1;
        }
        double denominator = sumAA[idx] + sumCC[idx] - 2 * sumAC[idx];
        if (!(denominator > 0)) {
            return 1;
        }
        return min(1, max(0, (sumCC[idx] - sumAC[idx]) / denominator));
    }

    /** The weight of the anchor at the next issue, step from 0. */
    public double getWeight(int step, int coordinate) {
        checkArgument(step >= 0 && step < forecastHorizon, "incorrect step");
        checkArgument(coordinate >= 0 && coordinate < inputLength, "incorrect coordinate");
        return weight(step * inputLength + coordinate);
    }

    /** The errors settled at a step, step from 0. */
    public int getErrorCount(int step) {
        checkArgument(step >= 0 && step < forecastHorizon, "incorrect step");
        return errors[step];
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

    public int getMinimumErrors() {
        return minimumErrors;
    }

    public long getIssued() {
        return issued;
    }

    public static Builder builder() {
        return new Builder();
    }

    public static class Builder {
        protected int inputLength = 1;
        protected int forecastHorizon;
        protected int errorHorizon = DEFAULT_ERROR_HORIZON;
        protected int minimumErrors = DEFAULT_MINIMUM_ERRORS;

        public Builder inputLength(int inputLength) {
            this.inputLength = inputLength;
            return this;
        }

        public Builder forecastHorizon(int forecastHorizon) {
            this.forecastHorizon = forecastHorizon;
            return this;
        }

        /** The discount of the moments is 1 - 1 / errorHorizon per settled actual. */
        public Builder errorHorizon(int errorHorizon) {
            this.errorHorizon = errorHorizon;
            return this;
        }

        /** Errors a step needs before its weight moves away from the anchor. */
        public Builder minimumErrors(int minimumErrors) {
            this.minimumErrors = minimumErrors;
            return this;
        }

        public ExtrapolatorCorrector build() {
            return new ExtrapolatorCorrector(this);
        }
    }
}