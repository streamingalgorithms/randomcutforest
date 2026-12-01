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

public class HoltWintersTest {

    @Test
    public void isReadyAfterThreeSeasons() {
        HoltWinters f = new HoltWinters(M, 10 * M, M);
        assertEquals("Holt-Winters", f.name());
        for (int t = 0; t < 3 * M - 1; t++) {
            f.update(ExtrapolatorChecks.trendAndSeason(t));
            assertFalse(f.ready());
        }
        f.update(ExtrapolatorChecks.trendAndSeason(3 * M - 1));
        assertTrue(f.ready());
    }

    @Test
    public void projectsATrendAndASeasonExactly() {
        int n = 10 * M;
        double[] p = ExtrapolatorChecks.feed(new HoltWinters(M, 10 * M, M), ExtrapolatorChecks::trendAndSeason, n);
        ExtrapolatorChecks.assertFuture(p, ExtrapolatorChecks::trendAndSeason, n, 1e-6);
    }

    @Test
    public void projectsAConstantAsAConstant() {
        double[] p = ExtrapolatorChecks.feed(new HoltWinters(M, 10 * M, M), t -> 4.5, 6 * M);
        for (double v : p) {
            assertEquals(4.5, v, 1e-9);
        }
    }

    @Test
    public void theParametersStayInTheirRegion() {
        HoltWinters f = new HoltWinters(M, 10 * M, M);
        double[] p = new double[3];
        for (double v : ExtrapolatorChecks.noisy(40 * M, 2, 11)) {
            f.update(v);
            if (f.ready()) {
                f.getParameters(p);
                assertTrue(0 < p[0] && p[0] < 1, "alpha " + p[0]);
                assertTrue(0 < p[1] && p[1] < p[0], "beta " + p[1]);
                assertTrue(0 < p[2] && p[2] < 1 - p[0], "gamma " + p[2]);
            }
        }
    }

    @Test
    public void refitsDoNotStayWhereTheMapsAreFlatAfterSpikes() {
        // from the previous parameters alone, seed 1 of this stream ends at an RMSE
        // of 3.26
        for (long seed = 1; seed <= 25; seed++) {
            double rmse = ExtrapolatorChecks.spikedOneStepRmse(new HoltWinters(24, 240, 24), seed);
            assertTrue(rmse < 3, "seed " + seed + ": " + rmse);
        }
    }

    @Test
    public void projectionsAreConsistentAndTwinsAgree() {
        double[] y = ExtrapolatorChecks.noisy(30 * M, 1, 17);
        ExtrapolatorChecks.assertProjectionsConsistent(new HoltWinters(M, 10 * M, M), y);
        ExtrapolatorChecks.assertTwinsAgree(() -> new HoltWinters(M, 10 * M, M), y);
        ExtrapolatorChecks.assertStaysReady(new HoltWinters(M, 10 * M, M), y);
    }

    @Test
    public void theWindowBoundsTheFit() {
        // values before the last window do not matter once the window is full and
        // a refit falls on the same step: two streams that differ only early agree
        double[] a = ExtrapolatorChecks.noisy(30 * M, 1, 5), b = a.clone();
        for (int t = 0; t < 5 * M; t++) {
            b[t] += 30;
        }
        HoltWinters fa = new HoltWinters(M, 10 * M, 1), fb = new HoltWinters(M, 10 * M, 1);
        for (int t = 0; t < a.length; t++) {
            fa.update(a[t]);
            fb.update(b[t]);
        }
        double[] pa = fa.extrapolate(H), pb = fb.extrapolate(H);
        for (int h = 0; h < H; h++) {
            assertEquals(pa[h], pb[h], 1e-6 * (1 + Math.abs(pa[h])), "step " + (h + 1));
        }
    }

    @Test
    public void rejectsWindowsItCannotFit() {
        assertThrows(IllegalArgumentException.class, () -> new HoltWinters(0, 10, 1));
        assertThrows(IllegalArgumentException.class, () -> new HoltWinters(M, 2 * M - 1, M));
        assertThrows(IllegalArgumentException.class, () -> new HoltWinters(M, 10 * M, 0));
    }
}
