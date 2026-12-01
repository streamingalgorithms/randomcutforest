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

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import org.streamingalgorithms.randomcutforest.parkservices.calibration.QuantileErrorHandler;
import org.streamingalgorithms.randomcutforest.state.IStateMapper;

public class QuantileErrorHandlerMapper implements IStateMapper<QuantileErrorHandler, QuantileErrorHandlerState> {

    @Override
    public QuantileErrorHandlerState toState(QuantileErrorHandler model) {
        QuantileErrorHandlerState state = new QuantileErrorHandlerState();
        state.setInputLength(model.getInputLength());
        state.setForecastHorizon(model.getForecastHorizon());
        state.setErrorHorizon(model.getErrorHorizon());
        state.setLowerProbability(model.getLowerProbability());
        state.setUpperProbability(model.getUpperProbability());
        state.setAdaptationRate(model.getAdaptationRate());
        state.setShiftToMedian(model.isShiftToMedian());
        state.setMinimumErrors(model.getMinimumErrors());
        state.setIssued(model.getIssued());
        float[] values = model.getPastValues();
        float[] lower = model.getPastLower();
        float[] upper = model.getPastUpper();
        boolean[] calibrated = new boolean[lower.length];
        for (int i = 0; i < lower.length; i++) {
            calibrated[i] = !Float.isNaN(lower[i]);
            if (!calibrated[i]) {
                lower[i] = upper[i] = Float.isNaN(values[i]) ? 0 : values[i];
            }
        }
        state.setPastValues(values);
        state.setPastScales(model.getPastScales());
        state.setPastLower(lower);
        state.setPastUpper(upper);
        state.setPastCalibrated(calibrated);
        state.setErrors(model.getErrors());
        state.setSize(model.getSize());
        state.setNext(model.getNext());
        state.setLevels(model.getLevels());
        state.setSettled(model.getSettled());
        state.setBelow(model.getBelow());
        state.setAbove(model.getAbove());
        return state;
    }

    @Override
    public QuantileErrorHandler toModel(QuantileErrorHandlerState state, long seed) {
        QuantileErrorHandler.Builder builder = QuantileErrorHandler.builder().inputLength(state.getInputLength())
                .forecastHorizon(state.getForecastHorizon()).errorHorizon(state.getErrorHorizon())
                .lowerProbability(state.getLowerProbability()).upperProbability(state.getUpperProbability())
                .adaptationRate(state.getAdaptationRate()).shiftToMedian(state.isShiftToMedian())
                .minimumErrors(state.getMinimumErrors());
        float[] lower = state.getPastLower().clone();
        float[] upper = state.getPastUpper().clone();
        boolean[] calibrated = state.getPastCalibrated();
        checkArgument(calibrated.length == lower.length, "incorrect length of flags");
        for (int i = 0; i < lower.length; i++) {
            if (!calibrated[i]) {
                lower[i] = upper[i] = Float.NaN;
            }
        }
        return new QuantileErrorHandler(builder, state.getIssued(), state.getPastValues(), state.getPastScales(), lower,
                upper, state.getErrors(), state.getSize(), state.getNext(), state.getLevels(), state.getSettled(),
                state.getBelow(), state.getAbove());
    }
}