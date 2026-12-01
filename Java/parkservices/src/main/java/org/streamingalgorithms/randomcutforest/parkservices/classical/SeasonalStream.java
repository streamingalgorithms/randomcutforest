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

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.Random;

/**
 * The seasonal streams of the forecasting comparisons: the shape 10 + 5 sin(a)
 * + 2 sin(2a + 1) at phase a, plus independent normal noise.
 * <ul>
 * <li>periodic: phase 2 pi t / period at step t;</li>
 * <li>calendar months: one value a day, over months of 31, 28, 31, 30, 31, 30,
 * 31, 31, 30, 31, 30 and 31 days, without leap years, phase 2 pi d / L on day d
 * (counted from 0) of a month of L days, so the cycle is 28 to 31 days, 365/12
 * on average.</li>
 * </ul>
 * The noise is drawn from the given Random, one nextGaussian per step, in
 * order.
 */
public final class SeasonalStream {
    static final int[] MONTHS = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };

    private SeasonalStream() {
    }

    /** The noiseless shape at phase a. */
    public static double shape(double a) {
        return 10 + 5 * Math.sin(a) + 2 * Math.sin(2 * a + 1);
    }

    public static double[] periodic(double period, int n, double noise, Random random) {
        checkArgument(period > 0 && Double.isFinite(period) && n >= 0 && noise >= 0 && Double.isFinite(noise),
                "period positive, length and noise not negative, all finite");
        double[] y = new double[n];
        for (int t = 0; t < n; t++) {
            double a = 2 * Math.PI * t / period;
            y[t] = 10 + 5 * Math.sin(a) + 2 * Math.sin(2 * a + 1) + noise * random.nextGaussian();
        }
        return y;
    }

    public static double[] calendarMonths(int n, double noise, Random random) {
        checkArgument(n >= 0 && noise >= 0 && Double.isFinite(noise), "length and noise not negative, noise finite");
        double[] y = new double[n];
        int month = 0, day = 0;
        for (int t = 0; t < n; t++) {
            double a = 2 * Math.PI * day / MONTHS[month];
            y[t] = 10 + 5 * Math.sin(a) + 2 * Math.sin(2 * a + 1) + noise * random.nextGaussian();
            if (++day == MONTHS[month]) {
                day = 0;
                month = (month + 1) % MONTHS.length;
            }
        }
        return y;
    }
}
