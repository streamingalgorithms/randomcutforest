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
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.H;
import static org.streamingalgorithms.randomcutforest.parkservices.classical.ExtrapolatorChecks.M;

import org.junit.jupiter.api.Test;

public class SeasonalNaiveTest {

    @Test
    public void isReadyAfterOneSeason() {
        SeasonalNaive f = new SeasonalNaive(M);
        assertEquals("seasonal naive", f.name());
        for (int t = 0; t < M - 1; t++) {
            f.update(t);
            assertFalse(f.ready());
        }
        f.update(M - 1);
        assertTrue(f.ready());
    }

    @Test
    public void repeatsTheLastSeasonOverSeveralSeasons() {
        // a level that rises by 100 each season: every step of the horizon, even past
        // one season, takes the latest value of its phase
        double[] p = ExtrapolatorChecks.feed(new SeasonalNaive(M), t -> t % M + 100 * (t / M), 5 * M);
        for (int h = 1; h <= H; h++) {
            assertEquals((5 * M - 1 + h) % M + 100 * 4, p[h - 1], 0);
        }
    }

    @Test
    public void aSeasonOfOneRepeatsTheLastValue() {
        double[] p = ExtrapolatorChecks.feed(new SeasonalNaive(1), t -> t * t, 10);
        for (double v : p) {
            assertEquals(81, v, 0);
        }
    }

    @Test
    public void aSpikeIsRepeatedOneSeasonLater() {
        // the documented assumption: the latest season is taken as it is
        SeasonalNaive f = new SeasonalNaive(M);
        for (int t = 0; t < 3 * M; t++) {
            f.update((t == 3 * M - 5) ? 1000 : 1);
        }
        double[] p = f.extrapolate(H);
        for (int h = 1; h <= H; h++) {
            assertEquals(((h - 1) % M == M - 5) ? 1000 : 1, p[h - 1], 0, "step " + h);
        }
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(10 * M, 1, 3);
        ExtrapolatorChecks.assertProjectionsConsistent(new SeasonalNaive(M), y);
        ExtrapolatorChecks.assertTwinsAgree(() -> new SeasonalNaive(M), y);
        ExtrapolatorChecks.assertStaysReady(new SeasonalNaive(M), y);
    }

    @Test
    public void rejectsANonPositiveSeason() {
        assertThrows(IllegalArgumentException.class, () -> new SeasonalNaive(0));
        assertThrows(IllegalArgumentException.class, () -> new SeasonalNaive(-3));
    }
}
