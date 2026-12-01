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

package org.streamingalgorithms.randomcutforest.parkservices.state.errorhandler;

import static org.streamingalgorithms.randomcutforest.state.Version.V4_1;

import java.io.Serializable;

import lombok.Data;

/**
 * The state of a QuantileErrorHandler. The windows are saved in order of
 * arrival; their sorted copies are rebuilt. The bands of the past issues are
 * saved with a flag for whether each was calibrated, so that the state holds no
 * NaN for an uncalibrated band.
 */
@Data
public class QuantileErrorHandlerState implements Serializable {
    private static final long serialVersionUID = 1L;
    private String version = V4_1;
    private int inputLength;
    private int forecastHorizon;
    private int errorHorizon;
    private double lowerProbability;
    private double upperProbability;
    private double adaptationRate;
    private boolean shiftToMedian;
    private int minimumErrors;
    private long issued;
    private float[] pastValues;
    private float[] pastScales;
    private float[] pastLower;
    private float[] pastUpper;
    private boolean[] pastCalibrated;
    private float[] errors;
    private int[] size;
    private int[] next;
    private double[] levels;
    private long[] settled;
    private long[] below;
    private long[] above;
}