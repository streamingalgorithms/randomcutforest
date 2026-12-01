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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.streamingalgorithms.randomcutforest.parkservices.calibration.QuantileErrorHandler;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * A handler restored from its state continues exactly as the original, whether
 * saved before its windows fill, while they fill, or after.
 */
public class QuantileErrorHandlerMapperTest {

    @ParameterizedTest
    @ValueSource(ints = { 0, 3, 30, 300 })
    public void aRestoredHandlerContinuesAsTheOriginal(int steps) {
        int H = 4, L = 2;
        QuantileErrorHandler original = QuantileErrorHandler.builder().inputLength(L).forecastHorizon(H)
                .errorHorizon(64).minimumErrors(8).shiftToMedian(true).adaptationRate(0.01).build();
        Random random = new Random(5);
        RangeVector band = new RangeVector(H * L);
        for (int t = 0; t < steps; t++) {
            original.update(new float[] { (float) random.nextGaussian(), (float) (3 * random.nextGaussian()) },
                    random.nextInt(10) > 0);
            original.issue(projection(random, H * L), scale(random, H * L), band);
        }
        QuantileErrorHandlerMapper mapper = new QuantileErrorHandlerMapper();
        QuantileErrorHandler restored = mapper.toModel(mapper.toState(original));
        assertEquals(original.getIssued(), restored.getIssued());
        RangeVector a = new RangeVector(H * L);
        RangeVector b = new RangeVector(H * L);
        for (int t = 0; t < 200; t++) {
            float[] actual = { (float) random.nextGaussian(), (float) (3 * random.nextGaussian()) };
            boolean include = random.nextInt(10) > 0;
            float[] projection = projection(random, H * L);
            float[] scale = scale(random, H * L);
            original.update(actual, include);
            restored.update(actual, include);
            original.issue(projection, scale, a);
            restored.issue(projection, scale, b);
            assertArrayEquals(a.values, b.values);
            assertArrayEquals(a.lower, b.lower);
            assertArrayEquals(a.upper, b.upper);
        }
        assertArrayEquals(original.getLevels(), restored.getLevels());
        assertArrayEquals(original.getBelow(), restored.getBelow());
        assertArrayEquals(original.getAbove(), restored.getAbove());
    }

    static float[] projection(Random random, int length) {
        float[] p = new float[length];
        for (int i = 0; i < length; i++) {
            p[i] = (float) random.nextGaussian();
        }
        return p;
    }

    static float[] scale(Random random, int length) {
        float[] s = new float[length];
        for (int i = 0; i < length; i++) {
            s[i] = 0.5f + random.nextFloat();
        }
        return s;
    }
}
