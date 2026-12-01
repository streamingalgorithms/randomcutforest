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

import static java.lang.Math.max;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.Arrays;

import org.streamingalgorithms.randomcutforest.config.TransformMethod;

/**
 * Evaluation baseline for a separate forest per lead. The caller can supply the
 * shingle to query. With a delay of d blocks and a forecast horizon of h,
 * complete continuations are available for contexts ending at least d + h
 * blocks before the current shingle. Forecast timestamps use the forest's last
 * input as their origin.
 *
 * <p>
 * The given shingle is in the forest's input space, oldest block first; with no
 * transform (the only transform this class accepts) that is the stream's own
 * values. Use the rules that read stored continuations (PROBE, GML1, the point
 * readings, GMD1, GMD2). With {@link Context#OBSERVED OBSERVED}, a fallback
 * completes the delayed forest's newest shingle. Check
 * {@link #lastForecastFellBack()} before using the values as a forecast from
 * the given shingle. This class is not serialized.
 */
public class LaggedEnergyCast extends EnergyCast {

    private final int lag;
    private float[] given;

    protected LaggedEnergyCast(RCFCaster.Builder builder, Rule rule, int lag) {
        super(builder, rule);
        this.lag = lag;
    }

    /**
     * A forest read lag blocks ahead: the builder's forecast horizon must be lag,
     * its transform NONE, and its rule one that reads the stored continuations.
     */
    public static LaggedEnergyCast build(RCFCaster.Builder builder, Rule rule, int lag) {
        checkArgument(builder instanceof EnergyCast.Builder, "build from EnergyCast.builder()");
        checkArgument(lag > 0 && builder.forecastHorizon == lag, "the forecast horizon must be the lag");
        checkArgument(builder.dimensions > 1, "need more than one dimension");
        checkArgument(rule != null && !masks(rule), "a lagged forest is read through its stored continuations");
        checkArgument(builder.transformMethod == TransformMethod.NONE,
                "the given shingle is read as it is: transform NONE");
        checkArgument(!builder.internalShinglingEnabled.isPresent() || builder.internalShinglingEnabled.get(),
                "internal shingling only");
        if (builder.errorHorizon == 0) {
            builder.errorHorizon = max(builder.sampleSize, 2 * builder.forecastHorizon);
        }
        builder.validate();
        return new LaggedEnergyCast(builder, rule, lag);
    }

    public int getLag() {
        return lag;
    }

    /**
     * The shingle the next readings start from, oldest block first, of the forest's
     * dimensions; null to read the forest's own newest shingle.
     */
    public void setQuery(float[] shingle) {
        checkArgument(shingle == null || shingle.length == getForest().getDimensions(),
                "the shingle must have the forest's dimensions");
        if (Arrays.equals(given, shingle)) {
            return;
        }
        given = (shingle == null) ? null : Arrays.copyOf(shingle, shingle.length);
        invalidatePointNeighborhoods();
    }

    @Override
    protected float[] query(Context context) {
        return (given == null) ? super.query(context) : Arrays.copyOf(given, given.length);
    }
}
