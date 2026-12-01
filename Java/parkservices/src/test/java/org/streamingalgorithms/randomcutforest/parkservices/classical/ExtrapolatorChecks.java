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

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import java.util.function.IntToDoubleFunction;
import java.util.function.Supplier;

/** Streams and checks shared by the tests of the models of this package. */
final class ExtrapolatorChecks {
    static final int M = 12, H = 24;

    private ExtrapolatorChecks() {
    }

    /** A linear trend plus a season of length M that sums to zero. */
    static double trendAndSeason(int t) {
        return 50 + 0.3 * t + 4 * Math.sin(2 * Math.PI * (t % M) / M) + ((t % M == 3) ? 2 : 0) - ((t % M == 9) ? 2 : 0);
    }

    /** The trend and season with Gaussian noise of standard deviation sigma. */
    static double[] noisy(int n, double sigma, long seed) {
        Random random = new Random(seed);
        double[] y = new double[n];
        for (int t = 0; t < n; t++) {
            y[t] = trendAndSeason(t) + sigma * random.nextGaussian();
        }
        return y;
    }

    /** Feeds y(0) .. y(n - 1) and returns the H projections made then. */
    static double[] feed(Extrapolator f, IntToDoubleFunction y, int n) {
        for (int t = 0; t < n; t++) {
            f.update(y.applyAsDouble(t));
        }
        assertTrue(f.ready(), f.name() + " should be ready");
        double[] projection = f.extrapolate(H);
        assertEquals(H, projection.length);
        return projection;
    }

    /** The projections made after n values are y(n) .. y(n + H - 1). */
    static void assertFuture(double[] projection, IntToDoubleFunction y, int n, double tolerance) {
        for (int h = 1; h <= H; h++) {
            assertEquals(y.applyAsDouble(n - 1 + h), projection[h - 1], tolerance, "step " + h);
        }
    }

    /**
     * After the values: a shorter horizon gives a prefix of a longer one, the array
     * written into agrees with the one returned, entries past the horizon are left
     * alone, and asking again changes nothing.
     */
    static void assertProjectionsConsistent(Extrapolator f, double[] values) {
        for (double v : values) {
            f.update(v);
        }
        assertTrue(f.ready(), f.name());
        double[] longer = f.extrapolate(H);
        double[] into = new double[H + 3];
        into[H] = into[H + 1] = into[H + 2] = -7;
        f.extrapolate(3, into);
        for (int h = 0; h < 3; h++) {
            assertEquals(longer[h], into[h], 0, f.name() + " prefix");
        }
        f.extrapolate(H, into);
        for (int h = 0; h < H; h++) {
            assertEquals(longer[h], into[h], 0, f.name() + " into");
        }
        assertEquals(-7, into[H], 0, f.name() + " past the horizon");
        assertArrayEquals(longer, f.extrapolate(H), 0, f.name() + " again");
    }

    /**
     * Two instances fed the same values project exactly the same at every step, so
     * nothing in the reused workspaces leaks between instances or between fits.
     */
    static void assertTwinsAgree(Supplier<Extrapolator> make, double[] values) {
        Extrapolator a = make.get(), b = make.get();
        for (double v : values) {
            a.update(v);
            b.update(v);
            assertEquals(a.ready(), b.ready());
            if (a.ready()) {
                assertArrayEquals(a.extrapolate(H), b.extrapolate(H), 0, a.name());
            }
        }
        assertTrue(a.ready(), a.name());
    }

    /** Once ready, a model stays ready. */
    static void assertStaysReady(Extrapolator f, double[] values) {
        boolean was = false;
        for (double v : values) {
            f.update(v);
            assertTrue(!was || f.ready(), f.name());
            was = f.ready();
        }
        assertTrue(was, f.name());
    }

    /**
     * A fixed season of 24 plus white noise, with a spike of +40 in each block of
     * 200 steps: the RMSE of the one-step projections against the clean stream,
     * from step 1500.
     */
    static double spikedOneStepRmse(Extrapolator f, long seed) {
        Random noise = new Random(seed), at = new Random(seed + 1);
        int n = 6000;
        double[] clean = new double[n], spiked = new double[n];
        for (int t = 0; t < n; t++) {
            double a = 2 * Math.PI * t / 24;
            clean[t] = spiked[t] = 10 + 5 * Math.sin(a) + 2 * Math.sin(2 * a + 1) + noise.nextGaussian();
        }
        for (int block = 750; block < n; block += 200) {
            int t = block + at.nextInt(200);
            if (t < n) {
                spiked[t] += 40;
            }
        }
        double se = 0;
        double[] p = new double[1];
        int c = 0;
        for (int t = 0; t + 1 < n; t++) {
            f.update(spiked[t]);
            if (t >= 1500 && f.ready()) {
                f.extrapolate(1, p);
                se += (clean[t + 1] - p[0]) * (clean[t + 1] - p[0]);
                c++;
            }
        }
        return Math.sqrt(se / c);
    }
}
