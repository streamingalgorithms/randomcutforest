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

package org.streamingalgorithms.randomcutforest.parkservices.classical;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.H;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.M;

import org.junit.jupiter.api.Test;

public class KAFExtrapolatorTest {

    static KAFExtrapolator make() {
        return new KAFExtrapolator(M, H, 120, 40, 2 * M, Double.NaN, 1);
    }

    @Test
    public void isReadyOnceTheWarmupPairsHaveArrived() {
        KAFExtrapolator f = make();
        assertEquals("streaming KAF", f.name());
        int needed = KAFExtrapolator.DEFAULT_WARMUP + M + H - 1;
        for (int t = 0; t < needed - 1; t++) {
            f.update(ExtrapolatorChecks.trendAndSeason(t) + Math.sin(t));
            assertFalse(f.ready());
        }
        f.update(1);
        assertTrue(f.ready());
        assertTrue(f.gamma() > 0);
        assertEquals(KAFExtrapolator.DEFAULT_WARMUP, f.model().pairs());
    }

    @Test
    public void forecastsANoisySeasonWell() {
        // a season of M in noise of deviation 0.5: the forecast should be close to
        // the noiseless season, well inside the noise
        double[] y = new double[30 * M + H];
        java.util.Random random = new java.util.Random(2);
        for (int t = 0; t < y.length; t++) {
            y[t] = 10 + 3 * Math.sin(2 * Math.PI * t / M) + 0.5 * random.nextGaussian();
        }
        KAFExtrapolator f = make();
        int n = 30 * M;
        for (int t = 0; t < n; t++) {
            f.update(y[t]);
        }
        double[] p = f.extrapolate(H);
        double se = 0;
        for (int h = 1; h <= H; h++) {
            double truth = 10 + 3 * Math.sin(2 * Math.PI * (n - 1 + h) / M);
            se += (p[h - 1] - truth) * (p[h - 1] - truth);
        }
        assertTrue(Math.sqrt(se / H) < 0.4, "rmse " + Math.sqrt(se / H));
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(40 * M, 1, 3);
        ExtrapolatorChecks.assertProjectionsConsistent(make(), y);
        ExtrapolatorChecks.assertTwinsAgree(KAFExtrapolatorTest::make, y);
        ExtrapolatorChecks.assertStaysReady(make(), y);
    }

    @Test
    public void streamingInferenceStopsLearningAtItsOneFit() {
        int first = 400;
        KAFExtrapolator f = KAFExtrapolator.streamingInference(M, H, 80, 30, first, 2);
        assertEquals("Streaming Inference KAF", f.name());
        double[] y = ExtrapolatorChecks.noisy(60 * M, 1, 7);
        for (int t = 0; t < y.length; t++) {
            f.update(y[t]);
            long pairs = t + 1 - M - H + 1;
            assertEquals(pairs >= first, f.ready(), "ready at " + t);
        }
        assertEquals(first, f.model().pairs()); // nothing after the fit
    }

    @Test
    public void sketchRecomputeLearnsEveryPairAndSolvesOnSchedule() {
        KAFExtrapolator f = KAFExtrapolator.sketchRecompute(M, H, 80, 30, M, 2);
        assertEquals("Sketch-Recompute KAF", f.name());
        double[] y = ExtrapolatorChecks.noisy(60 * M, 1, 8);
        for (double v : y) {
            f.update(v);
        }
        assertEquals(y.length - M - H + 1, f.model().pairs());
        assertTrue(f.ready());
        // the weights in use are those of the latest solve: a fresh fit on the same
        // pairs changes nothing only when the schedule has just solved
        KAFExtrapolator g = KAFExtrapolator.sketchRecompute(M, H, 80, 30, M, 2);
        int n = KAFExtrapolator.DEFAULT_WARMUP + M + H - 1 + 5 * M; // five schedules after the first solve
        for (int t = 0; t < n; t++) {
            g.update(y[t]);
        }
        double[] before = g.extrapolate(H);
        g.model().fit();
        double[] after = g.extrapolate(H);
        for (int h = 0; h < H; h++) {
            assertEquals(after[h], before[h], 1e-9 * (1 + Math.abs(after[h])));
        }
    }

    @Test
    public void suggestsTheFeaturesOfThePaper() {
        assertEquals(922, KAFExtrapolator.featuresFor(10000)); // sqrt(n) ln(n) = 921.03
    }
}
