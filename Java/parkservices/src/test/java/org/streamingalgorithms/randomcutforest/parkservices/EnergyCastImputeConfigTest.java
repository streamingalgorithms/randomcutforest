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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Arrays;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.parkservices.EnergyCast.Rule;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;

/**
 * The combination an EnergyCast is built with reaches every completion of its
 * forest, and the forest keeps none of its own.
 */
public class EnergyCastImputeConfigTest {

    private static EnergyCast model(ImputeConfig config) {
        EnergyCast.Builder builder = EnergyCast.builder();
        if (config != null) {
            builder.imputeConfig(config);
        }
        return EnergyCast.build(builder.dimensions(8).shingleSize(8).numberOfTrees(20).sampleSize(128).randomSeed(11)
                .forecastHorizon(4), Rule.CORRECTED);
    }

    private static EnergyCast fed(ImputeConfig config) {
        EnergyCast model = model(config);
        Random random = new Random(3);
        for (int t = 0; t < 1200; t++) {
            model.process(new double[] { 10 * Math.sin(2 * Math.PI * t / 40) + random.nextGaussian() }, t);
        }
        return model;
    }

    @Test
    public void theDefaultIsTheMedian() {
        assertSame(ImputeConfig.DEFAULT, model(null).imputeConfig());
        ImputeConfig net = ImputeConfig.of(ImputeConfig.Combination.NET);
        assertSame(net, model(net).imputeConfig());
        assertThrows(IllegalArgumentException.class, () -> EnergyCast.builder().imputeConfig(null));
        ThresholdedRandomCutForest plain = ThresholdedRandomCutForest.builder().dimensions(8).shingleSize(8)
                .randomSeed(1).build();
        assertSame(ImputeConfig.DEFAULT, plain.imputeConfig());
    }

    @Test
    public void theDefaultForecastsAsAModelBuiltWithoutOne() {
        EnergyCast built = fed(null);
        EnergyCast median = fed(ImputeConfig.DEFAULT);
        for (Rule rule : new Rule[] { Rule.IMPUTE, Rule.CORRECTED, Rule.PROBE }) {
            RangeVector a = built.forecast(rule, 4, true, 1.0).rangeVector;
            RangeVector b = median.forecast(rule, 4, true, 1.0).rangeVector;
            assertArrayEquals(a.values, b.values, rule.toString());
            assertArrayEquals(a.lower, b.lower, rule.toString());
            assertArrayEquals(a.upper, b.upper, rule.toString());
        }
    }

    @Test
    public void theCombinationReachesTheMaskedCompletion() {
        EnergyCast median = fed(ImputeConfig.DEFAULT);
        float[] base = median.forecast(Rule.IMPUTE, 4, true, 1.0).rangeVector.values;
        for (ImputeConfig.Combination combination : new ImputeConfig.Combination[] { ImputeConfig.Combination.TYPICAL,
                ImputeConfig.Combination.NET, ImputeConfig.Combination.ENERGY_NET }) {
            EnergyCast other = fed(ImputeConfig.of(combination));
            float[] values = other.forecast(Rule.IMPUTE, 4, true, 1.0).rangeVector.values;
            assertFalse(Arrays.equals(base, values), combination + " forecasts as the median");
            // the stored continuations are the same: the probe reads no combination
            assertArrayEquals(median.forecast(Rule.PROBE, 4, true, 1.0).rangeVector.values,
                    other.forecast(Rule.PROBE, 4, true, 1.0).rangeVector.values, combination.toString());
        }
    }
}
