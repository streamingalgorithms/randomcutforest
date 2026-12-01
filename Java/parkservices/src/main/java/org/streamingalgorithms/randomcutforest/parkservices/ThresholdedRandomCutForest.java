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
 *
 * The file is substantially modified from its prior version which had the
 * following notice.
 *
 * Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
import static java.lang.Math.min;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.toFloatArray;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_BOUNDING_BOX_CACHE_FRACTION;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_CENTER_OF_MASS_ENABLED;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_INITIAL_ACCEPT_FRACTION;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_INTERNAL_SHINGLING_ENABLED;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_NUMBER_OF_TREES;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_OUTPUT_AFTER_FRACTION;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_PARALLEL_EXECUTION_ENABLED;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_SAMPLE_SIZE;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_SHINGLE_SIZE;
import static org.streamingalgorithms.randomcutforest.RandomCutForest.DEFAULT_STORE_SEQUENCE_INDEXES_ENABLED;
import static org.streamingalgorithms.randomcutforest.config.ImputationMethod.RCF;
import static org.streamingalgorithms.randomcutforest.parkservices.threshold.BasicThresholder.DEFAULT_ABSOLUTE_THRESHOLD;
import static org.streamingalgorithms.randomcutforest.parkservices.threshold.BasicThresholder.DEFAULT_SCORE_DIFFERENCING;
import static org.streamingalgorithms.randomcutforest.parkservices.threshold.BasicThresholder.DEFAULT_Z_FACTOR;
import static org.streamingalgorithms.randomcutforest.preprocessor.Preprocessor.DEFAULT_START_NORMALIZATION;
import static org.streamingalgorithms.randomcutforest.preprocessor.Preprocessor.DEFAULT_STOP_NORMALIZATION;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.Random;
import java.util.function.Function;
import java.util.function.Supplier;

import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.config.ForestMode;
import org.streamingalgorithms.randomcutforest.config.ImputationMethod;
import org.streamingalgorithms.randomcutforest.config.Precision;
import org.streamingalgorithms.randomcutforest.config.TransformMethod;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.parkservices.config.ScoringStrategy;
import org.streamingalgorithms.randomcutforest.parkservices.returntypes.RCFComputeDescriptor;
import org.streamingalgorithms.randomcutforest.parkservices.threshold.BasicThresholder;
import org.streamingalgorithms.randomcutforest.preprocessor.IPreprocessor;
import org.streamingalgorithms.randomcutforest.preprocessor.Preprocessor;
import org.streamingalgorithms.randomcutforest.returntypes.DiVector;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.returntypes.TimedRangeVector;
import org.streamingalgorithms.randomcutforest.tree.RandomCutTree;

import lombok.Getter;
import lombok.Setter;

/**
 * This class provides a combined RCF and thresholder, both of which operate in
 * a streaming manner and respect the arrow of time.
 */
@Getter
@Setter
public class ThresholdedRandomCutForest {

    // saved description of the last seen anomaly
    RCFComputeDescriptor lastAnomalyDescriptor;

    // forestMode of operation
    protected ForestMode forestMode = ForestMode.STANDARD;

    protected TransformMethod transformMethod = TransformMethod.NONE;

    protected ScoringStrategy scoringStrategy = ScoringStrategy.EXPECTED_INVERSE_DEPTH;

    protected RandomCutForest forest;

    protected PredictorCorrector predictorCorrector;

    protected IPreprocessor preprocessor;

    public ThresholdedRandomCutForest(Builder<?> builder) {

        forestMode = builder.forestMode;
        transformMethod = builder.transformMethod;
        scoringStrategy = builder.scoringStrategy;
        Preprocessor.Builder<?> preprocessorBuilder = Preprocessor.builder().shingleSize(builder.shingleSize)
                .transformMethod(builder.transformMethod).forestMode(builder.forestMode);

        int inputLength;
        if (builder.forestMode == ForestMode.TIME_AUGMENTED) {
            inputLength = builder.dimensions / builder.shingleSize;
            preprocessorBuilder.inputLength(inputLength);
            builder.dimensions += builder.shingleSize;
            preprocessorBuilder.normalizeTime(builder.normalizeTime);
            // force internal shingling for this option
            builder.internalShinglingEnabled = Optional.of(true);
        } else if (builder.forestMode == ForestMode.STREAMING_IMPUTE) {
            // already validated
            inputLength = builder.dimensions / builder.shingleSize;
            preprocessorBuilder.inputLength(inputLength);

            preprocessorBuilder.normalizeTime(true);
            // forcing external for the forest to control admittance
            builder.internalShinglingEnabled = Optional.of(true);
            preprocessorBuilder.useImputedFraction(builder.useImputedFraction.orElse(0.5));
        } else {
            // STANDARD
            boolean smallInput = builder.internalShinglingEnabled.orElse(DEFAULT_INTERNAL_SHINGLING_ENABLED);
            inputLength = (smallInput) ? builder.dimensions / builder.shingleSize : builder.dimensions;
            preprocessorBuilder.inputLength(inputLength);
        }

        if (forestMode == ForestMode.STREAMING_IMPUTE || builder.imputationMethodSpecified) {
            preprocessorBuilder.imputationMethod(builder.imputationMethod);
        }
        if (builder.fillValues != null) {
            preprocessorBuilder.fillValues(builder.fillValues);
        }

        forest = builder.buildForest();
        validateNonNegativeArray(builder.weights);

        preprocessorBuilder.weights(builder.weights);
        preprocessorBuilder.weightTime(builder.weightTime.orElse(1.0));
        preprocessorBuilder.transformDecay(builder.transformDecay.orElse(1.0 / builder.sampleSize));
        // to be used later
        preprocessorBuilder.randomSeed(builder.randomSeed.orElse(0L) + 1);
        preprocessorBuilder.dimensions(builder.dimensions);
        preprocessorBuilder.stopNormalization(builder.stopNormalization.orElse(DEFAULT_STOP_NORMALIZATION));
        preprocessorBuilder.startNormalization(builder.startNormalization.orElse(DEFAULT_START_NORMALIZATION));

        preprocessor = preprocessorBuilder.build();
        predictorCorrector = new PredictorCorrector(forest.getTimeDecay(), builder.anomalyRate, builder.autoAdjust,
                builder.dimensions / builder.shingleSize, builder.randomSeed.orElse(0L));
        lastAnomalyDescriptor = new RCFComputeDescriptor(null, 0, builder.forestMode, builder.transformMethod,
                builder.imputationMethod);

        // when autoAdjust is true, the lowerThreshold is dynamically calculated
        if (!builder.autoAdjust) {
            predictorCorrector.setAbsoluteThreshold(builder.lowerThreshold.orElse(DEFAULT_ABSOLUTE_THRESHOLD));
        }

        predictorCorrector.setZfactor(builder.zFactor);

        predictorCorrector.setScoreDifferencing(builder.scoreDifferencing.orElse(DEFAULT_SCORE_DIFFERENCING));
        builder.ignoreNearExpectedFromAbove.ifPresent(predictorCorrector::setIgnoreNearExpectedFromAbove);
        builder.ignoreNearExpectedFromBelow.ifPresent(predictorCorrector::setIgnoreNearExpectedFromBelow);
        builder.ignoreNearExpectedFromAboveByRatio.ifPresent(predictorCorrector::setIgnoreNearExpectedFromAboveByRatio);
        builder.ignoreNearExpectedFromBelowByRatio.ifPresent(predictorCorrector::setIgnoreNearExpectedFromBelowByRatio);
        predictorCorrector.setLastStrategy(builder.scoringStrategy);
        predictorCorrector.setIgnoreDrift(builder.alertOnceInDrift);
    }

    void validateNonNegativeArray(double[] array) {
        if (array != null) {
            for (double element : array) {
                checkArgument(element >= 0, " has to be non-negative");
            }
        }
    }

    // for mappers
    public ThresholdedRandomCutForest(ForestMode forestMode, TransformMethod transformMethod,
            ScoringStrategy scoringStrategy, RandomCutForest forest, PredictorCorrector predictorCorrector,
            Preprocessor preprocessor, RCFComputeDescriptor descriptor) {
        this.forestMode = forestMode;
        this.transformMethod = transformMethod;
        this.scoringStrategy = scoringStrategy;
        this.forest = forest;
        this.predictorCorrector = predictorCorrector;
        this.preprocessor = preprocessor;
        this.lastAnomalyDescriptor = descriptor;
    }

    // this constructor produces an internally shingled ThresholdedRCF model from an
    // externally shingled RCF model -- possibly as a part of an externally shingled
    // ThresholdedRCF, absent any transformations and augmentations.
    // (these externally shingled models may or may not be in use in current version
    // of OpenSearch)
    // A benefit of this conversion would be that imputations would be accessible
    // to ThresholdedRCF -- that is, even if not every value of the input tuple is
    // known
    // the function process() would be able to provide an anomaly score (which is
    // likely near
    // minimum, since RCF is used to fill in the missing values). As a result, high
    // values of the
    // anomaly score will continue to be likely anomalies.
    // Note that the basic RandomCutForest cannot be changed easily
    // but the process() function would only require a fraction of the input
    // see ThresholdedRandomCutForestMapperTest
    public ThresholdedRandomCutForest(RandomCutForest forest, double futureAnomalyRate, List<Double> values,
            double[] lastShingledInput) {
        this.forest = forest;
        int dimensions = forest.getDimensions();

        int inputLength = dimensions / forest.getShingleSize();
        Preprocessor preprocessor = new Preprocessor.Builder<>().transformMethod(TransformMethod.NONE)
                .dimensions(dimensions).shingleSize(forest.getShingleSize()).inputLength(inputLength)
                .initialShingledInput(lastShingledInput).initialPoint(toFloatArray(lastShingledInput))
                .imputationMethod(RCF).startNormalization(0).build();
        this.predictorCorrector = new PredictorCorrector(new BasicThresholder(values, futureAnomalyRate), inputLength);
        preprocessor.setValuesSeen((int) forest.getTotalUpdates());
        preprocessor.getDataQuality()[0].update(1.0);
        this.preprocessor = preprocessor;
        this.lastAnomalyDescriptor = new RCFComputeDescriptor(null, forest.getTotalUpdates());
    }

    protected <T extends AnomalyDescriptor> boolean saveDescriptor(T lastDescriptor) {
        return (lastDescriptor.getAnomalyGrade() > 0);
    }

    protected <P extends AnomalyDescriptor> void augment(P description) {
        description.setScoringStrategy(scoringStrategy);
        initialSetup(description, lastAnomalyDescriptor, forest);
        predictorCorrector.detect(description, lastAnomalyDescriptor, forest, imputeConfig());
        postProcess(description);
        if (saveDescriptor(description)) {
            lastAnomalyDescriptor = description.copyOf();
        }
    }

    /**
     * a single call that prepreprocesses data, compute score/grade and updates
     * state
     *
     * @param inputPoint current input point
     * @param timestamp  time stamp of input
     * @return anomaly descriptor for the current input point
     */
    public AnomalyDescriptor process(double[] inputPoint, long timestamp) {
        return process(inputPoint, timestamp, null);
    }

    /**
     * a single call that prepreprocesses data, compute score/grade and updates
     * state when the current input has potentially missing values
     *
     * @param inputPoint    current input point
     * @param timestamp     time stamp of input
     * @param missingValues indices of the input which are missing/questionable
     *                      values
     * @return anomaly descriptor for the current input point
     */
    public AnomalyDescriptor process(double[] inputPoint, long timestamp, int[] missingValues) {
        return process(inputPoint, timestamp, missingValues, null);
    }

    /**
     * As {@link #process(double[], long, int[])}, writing the description into a
     * descriptor that is reused. With a buffer, the buffer is reset (see
     * {@link AnomalyDescriptor#reset(double[], long)}) and filled: an array it
     * holds is overwritten in place when its length is right and allocated
     * otherwise, so a field reads as it would on a new descriptor. The model keeps
     * no reference to the buffer: what it keeps of an anomaly is a copy. With null,
     * a new descriptor is returned.
     *
     * @param inputPoint    current input point
     * @param timestamp     time stamp of input
     * @param missingValues indices of the input which are missing/questionable
     *                      values, or null
     * @param buffer        a descriptor to overwrite, or null
     * @return anomaly descriptor for the current input point: buffer, if one was
     *         given
     */
    public AnomalyDescriptor process(double[] inputPoint, long timestamp, int[] missingValues,
            AnomalyDescriptor buffer) {

        missingValues = validateInput(inputPoint, missingValues);
        AnomalyDescriptor description = buffer;
        if (description == null) {
            description = new AnomalyDescriptor(inputPoint, timestamp);
        } else {
            description.reset(inputPoint, timestamp);
        }
        description.setScoringStrategy(scoringStrategy);

        if (missingValues != null) {
            description.setMissingValues(missingValues);
        }
        augment(description); // keeps a copy of an anomaly
        return description;
    }

    /**
     * the following function processes a list of vectors sequentially; the main
     * benefit of this invocation is the caching is persisted from one data point to
     * another and thus the execution is efficient. Moreover in many scenarios where
     * serialization deserialization is expensive then it may be of benefit of
     * invoking sequential process on a contiguous chunk of input (we avoid the use
     * of the word batch -- the entire goal of this procedure is to provide
     * sequential processing and not standard batch processing). The procedure
     * avoids transfer of ephemeral transient objects for non-anomalies and thereby
     * can have additional benefits.
     *
     * @param data   a vectors of vectors (each of which has to have the same
     *               inputLength)
     * @param filter a condition to drop desriptor (recommended filter: anomalyGrade
     *               positive); a descriptor it drops is reused for the next point,
     *               so it should not keep one
     * @return collection of descriptors of the anomalies filtered by the condition
     */
    public List<AnomalyDescriptor> processSequentially(double[][] data, Function<AnomalyDescriptor, Boolean> filter) {
        if (data == null || data.length == 0) {
            return new ArrayList<>();
        }

        long timestamp = preprocessor.getInternalTimeStamp();
        long[] timestamps = new long[data.length];
        for (int i = 0; i < data.length; i++) {
            timestamps[i] = ++timestamp;
        }

        return processSequentially(data, timestamps, filter);
    }

    /**
     * the following function processes a list of vectors sequentially; the main
     * benefit of this invocation is the caching is persisted from one data point to
     * another and thus the execution is efficient. Moreover in many scenarios where
     * serialization deserialization is expensive then it may be of benefit of
     * invoking sequential process on a contiguous chunk of input (we avoid the use
     * of the word batch -- the entire goal of this procedure is to provide
     * sequential processing and not standard batch processing). The procedure
     * avoids transfer of ephemeral transient objects for non-anomalies and thereby
     * can have additional benefits. At the moment the operation does not support
     * external timestamps.
     *
     *
     *
     * @param data       a vectors of vectors (each of which has to have the same
     *                   inputLength). Mising values are represented by Double.NaN
     *                   in a vector.
     * @param timestamps a vector of timestamps (in the same order as the data, has
     *                   to be same length as data, and ascending)
     * @param filter     a condition to drop desriptor (recommended filter:
     *                   anomalyGrade positive); a descriptor it drops is reused for
     *                   the next point, so it should not keep one
     * @return collection of descriptors of the anomalies filtered by the condition
     * @throws IllegalArgumentException if
     *                                  <ul>
     *                                  <li>data is non-null but timestamps is
     *                                  null</li>
     *                                  <li>timestamps.length != data.length</li>
     *                                  <li>timestamps is not strictly
     *                                  ascending</li>
     *                                  <li>any data[i].length !=
     *                                  preprocessor.getInputLength()</li>
     *                                  </ul>
     */
    public List<AnomalyDescriptor> processSequentially(double[][] data, long[] timestamps,
            Function<AnomalyDescriptor, Boolean> filter) {
        // Precondition checks
        checkArgument(filter != null, "filter must not be null");
        if (data != null && data.length > 0) {
            checkArgument(timestamps != null, "timestamps must not be null when data is non-empty");
            checkArgument(timestamps.length == data.length, String.format(Locale.ROOT,
                    "timestamps length (%s) must equal data length (%s)", timestamps.length, data.length));
            for (int i = 1; i < timestamps.length; i++) {
                checkArgument(timestamps[i] > timestamps[i - 1],
                        String.format(Locale.ROOT,
                                "timestamps must be strictly ascending: "
                                        + "timestamps[%s]=%s is not > timestamps[%s]=%s",
                                i, timestamps[i], i - 1, timestamps[i - 1]));
            }
        }

        ArrayList<AnomalyDescriptor> answer = new ArrayList<>();

        if (data != null && data.length > 0) {

            // a descriptor the filter dropped is reused for the next point
            AnomalyDescriptor spare = null;
            for (int i = 0; i < data.length; i++) {
                double[] point = data[i];
                long timestamp = timestamps[i];
                int[] missingValues = validateInput(point, null);
                AnomalyDescriptor description = spare;
                if (description == null) {
                    description = new AnomalyDescriptor(point, timestamp);
                } else {
                    description.reset(point, timestamp);
                }
                if (missingValues != null) {
                    description.setMissingValues(missingValues);
                }
                augment(description); // keeps a copy of an anomaly
                if (filter.apply(description)) {
                    answer.add(description);
                    spare = null;
                } else {
                    spare = description;
                }
            }
        }
        return answer;
    }

    // recommended filter
    public List<AnomalyDescriptor> processSequentially(double[][] data) {
        return processSequentially(data, x -> x.getAnomalyGrade() > 0);
    }

    protected int[] validateInput(double[] point, int[] missing) {
        checkArgument(point != null && point.length == preprocessor.getInputLength(), "incorrect input length");
        boolean[] absent = (missing == null || missing.length == 0) ? null : new boolean[point.length];
        if (absent != null) {
            checkArgument(missing.length <= point.length, "too many missing indices");
            for (int index : missing) {
                checkArgument(index >= 0 && index < point.length, "incorrect missing index");
                absent[index] = true;
            }
        }
        int count = 0;
        for (int i = 0; i < point.length; i++) {
            checkArgument(!Double.isInfinite(point[i]), "infinite input");
            if (Double.isNaN(point[i])) {
                if (absent == null) {
                    absent = new boolean[point.length];
                }
                absent[i] = true;
            }
            if (absent != null && absent[i]) {
                count++;
            }
        }
        if (count == 0) {
            return null;
        }
        int[] indexes = new int[count];
        int next = 0;
        for (int i = 0; i < absent.length; i++) {
            if (absent[i]) {
                indexes[next++] = i;
            }
        }
        return indexes;
    }

    /**
     * a function that extrapolates the data seen by the ThresholdedRCF model, and
     * uses the transformations allowed (as opposed to just using RCFs). The
     * forecasting also allows for predictor-corrector pattern which implies that
     * some noise can be eliminated -- this can be important for various
     * transformations. While the algorithm can function for STREAMING_IMPUTE mode
     * where missing data is imputed on the fly, it may require effort to validate
     * that the internal imputation is reasonably consistent with extrapolation. In
     * general, since the STREAMING_IMPUTE can use non-RCF options to fill in
     * missing data, the internal imputation and extrapolation need not be
     * consistent.
     *
     * @param horizon    the length of time in the future which is being forecast
     * @param correct    a boolean indicating if predictor-corrector subroutine
     *                   should be turned on; this is specially helpful if there has
     *                   been an anomaly in the recent past
     * @param centrality in general RCF predicts the p50 value of conditional
     *                   samples (centrality = 1). This parameter relaxes the
     *                   conditional sampling. Using assumptions about input data
     *                   (hence external to this code) it may be possible to use
     *                   this parameter and the range information for confidence
     *                   bounds.
     * @return a timed range vector where the values[i] correspond to the forecast
     *         for horizon (i+1). The upper and lower arrays indicate the
     *         corresponding bounds based on the conditional sampling (and
     *         transformation). Note that TRCF manages time in process() and thus
     *         the forecasts always have timestamps associated which makes it easier
     *         to execute the same code for various forest modes such as
     *         STREAMING_IMPUTE, STANDARD and TIME_AUGMENTED. For STREAMING_IMPUTE
     *         the time components of the prediction will be 0 because the time
     *         information is already being used to fill in missing entries. For
     *         STANDARD mode the time components would correspond to average arrival
     *         difference. For TIME_AUGMENTED mode the time componentes would be the
     *         result of the joint prediction. Finally note that setting weight of
     *         time or any of the input columns will also 0 out the corresponding
     *         forecast.
     */

    public TimedRangeVector extrapolate(int horizon, boolean correct, double centrality) {

        int shingleSize = preprocessor.getShingleSize();
        checkArgument(shingleSize > 1, "extrapolation is not meaningful for shingle size = 1");
        // note the forest may have external shingling ...
        int dimensions = forest.getDimensions();
        int blockSize = dimensions / shingleSize;
        float[] lastPoint = preprocessor.getLastShingledPoint();
        if (forest.isOutputReady()) {
            int gap = (int) (preprocessor.getInternalTimeStamp() - lastAnomalyDescriptor.getInternalTimeStamp());

            float[] newPoint = lastPoint;

            // gap will be at least 1
            if (gap <= shingleSize && correct && lastAnomalyDescriptor.isExpectedRCFPointPresent()) {
                if (gap == 1) {
                    newPoint = lastAnomalyDescriptor.getExpectedRCFPoint();
                } else {
                    newPoint = predictorCorrector.applyPastCorrector(newPoint, gap, shingleSize, blockSize,
                            preprocessor.getScale(), transformMethod, lastAnomalyDescriptor);
                }
            }
            // the default through the call without one, as callers have always made it
            ImputeConfig config = imputeConfig();
            RangeVector answer = config.isMedian()
                    ? forest.extrapolateWithRanges(newPoint, horizon, blockSize, false, 0, centrality)
                    : forest.extrapolateWithRanges(newPoint, horizon, blockSize, false, 0, centrality, config);
            return preprocessor.invertForecastRange(answer, lastAnomalyDescriptor.getInputTimestamp(),
                    lastAnomalyDescriptor.getDeltaShift(), lastAnomalyDescriptor.isExpectedRCFPointPresent(),
                    lastAnomalyDescriptor.getExpectedTimeStamp());
        } else {
            return new TimedRangeVector(new TimedRangeVector(horizon * blockSize, horizon));
        }
    }

    public TimedRangeVector extrapolate(int horizon) {
        return extrapolate(horizon, true, 1.0);
    }

    /**
     * How this model's forest fills a missing block, in its forecasts and in the
     * expected points of its corrections: DEFAULT (the median) here; a subclass
     * that keeps another returns it.
     */
    protected ImputeConfig imputeConfig() {
        return ImputeConfig.DEFAULT;
    }

    public RandomCutForest getForest() {
        return forest;
    }

    public void setZfactor(double factor) {
        predictorCorrector.setZfactor(factor);
    }

    public void setLowerThreshold(double lower) {
        predictorCorrector.setAbsoluteThreshold(lower);
    }

    @Deprecated
    public void setHorizon(double horizon) {
        predictorCorrector.setScoreDifferencing(1 - horizon);
    }

    public void setScoreDifferencing(double scoreDifferencing) {
        predictorCorrector.setScoreDifferencing(scoreDifferencing);
    }

    public void setIgnoreNearExpectedFromAbove(double[] ignoreSimilarFromAbove) {
        predictorCorrector.setIgnoreNearExpectedFromAbove(ignoreSimilarFromAbove);
    }

    public void setIgnoreNearExpectedFromAboveByRatio(double[] ignoreSimilarFromAbove) {
        predictorCorrector.setIgnoreNearExpectedFromAboveByRatio(ignoreSimilarFromAbove);
    }

    public void setIgnoreNearExpectedFromBelow(double[] ignoreSimilarFromBelow) {
        predictorCorrector.setIgnoreNearExpectedFromBelow(ignoreSimilarFromBelow);
    }

    public void setIgnoreNearExpectedFromBelowByRatio(double[] ignoreSimilarFromBelow) {
        predictorCorrector.setIgnoreNearExpectedFromBelowByRatio(ignoreSimilarFromBelow);
    }

    public void setScoringStrategy(ScoringStrategy strategy) {
        this.scoringStrategy = strategy;
    }

    @Deprecated
    public void setInitialThreshold(double initial) {
        predictorCorrector.setInitialThreshold(initial);
    }

    /**
     * sets up the AnomalyDescriptor object
     *
     * @param description           description of the input point
     * @param lastAnomalyDescriptor the descriptor of the last anomaly
     * @param forest                the RCF
     * @return the descriptor to be used for anomaly scoring
     */
    <P extends AnomalyDescriptor> P initialSetup(P description, RCFComputeDescriptor lastAnomalyDescriptor,
            RandomCutForest forest) {
        description.setForestMode(forestMode);
        description.setTransformMethod(transformMethod);
        description.setImputationMethod(preprocessor.getImputationMethod());
        description.setNumberOfTrees(forest.getNumberOfTrees());
        description.setTotalUpdates(forest.getTotalUpdates());
        description.setLastAnomalyInternalTimestamp(lastAnomalyDescriptor.getInternalTimeStamp());
        description.setLastExpectedRCFPoint(lastAnomalyDescriptor.getExpectedRCFPoint());
        description.setDataConfidence(forest.getTimeDecay(), preprocessor.getValuesSeen(), forest.getOutputAfter(),
                preprocessor.dataQuality());
        description.setShingleSize(preprocessor.getShingleSize());
        description.setInputLength(preprocessor.getInputLength());
        description.setDimension(forest.getDimensions());
        description.setReasonableForecast(forest.isOutputReady() && forest.getDimensions() >= 4);
        description.readTransform(preprocessor); // scale, shift and deviations
        description.setNumberOfNewImputes(preprocessor.numberOfImputes(description.getInputTimestamp()));
        description.setInternalTimeStamp(preprocessor.getInternalTimeStamp() + description.getNumberOfNewImputes());
        description.readRCFPoint(preprocessor, forest);
        return description;
    }

    <P extends AnomalyDescriptor> void postProcess(P result) {

        float[] point = result.getRCFPoint();

        if (point != null) {

            // first populate the description with current knowledge
            // then update the preprocessor
            // then update the RCF
            if (result.getAnomalyGrade() > 0) {
                /**
                 * adds information of expected point to the result descriptor (provided it is
                 * marked anomalous) Note that is uses relativeIndex; that is, it can determine
                 * that the anomaly occurred in the past (but within the shingle) and not at the
                 * current point -- even though the detection has triggered now While this may
                 * appear to be improper, information theoretically we may have a situation
                 * where an anomaly is only discoverable after the "horse has bolted" -- suppose
                 * that we see a random mixture of the triples { 1, 2, 3} and {2, 4, 5}
                 * corresponding to "slow weeks" and "busy weeks". For example 1, 2, 3, 1, 2, 3,
                 * 2, 4, 5, 1, 2, 3, 2, 4, 5, ... etc. If we see { 2, 2, X } (at positions 0 and
                 * 1 (mod 3)) and are yet to see X, then we can infer that the pattern is
                 * anomalous -- but we cannot determine which of the 2's are to blame. If it
                 * were the first 2, then the detection is late. If X = 3 then we know it is the
                 * first 2 in that unfinished triple; and if X = 5 then it is the second 2. In a
                 * sense we are only truly wiser once the bolted horse has returned! But if we
                 * were to say that the anomaly was always at the second 2 then that appears to
                 * be suboptimal -- one natural path can be based on the ratio of the triples {
                 * 1, 2, 3} and {2, 4, 5} seen before. Even better, we can attempt to estimate a
                 * dynamic time dependent ratio -- and that is what RCF would do.
                 *
                 * @param result the description of the current point
                 */
                int shingleSize = result.getShingleSize();
                int dimension = result.getDimension();
                int base = dimension / shingleSize;
                double[] reference = result.getCurrentInput();
                float[] newPoint = result.getExpectedRCFPoint();

                int index = result.getRelativeIndex();
                if (index < 0) {
                    reference = preprocessor.getShingledInput(shingleSize + index);
                    result.setPastTimeStamp(preprocessor.getTimeStamp(shingleSize + index));
                }

                // relative index is the source of truth. Past values always have value:
                // either current input or previous input.
                result.setPastValues(reference);

                if (newPoint != null) {
                    double[] values = preprocessor.getExpectedValue(index, reference, point, newPoint);
                    if (forestMode == ForestMode.TIME_AUGMENTED) {
                        int endPosition = (shingleSize + index) * base;
                        double timeGap = (newPoint[endPosition - 1] - point[endPosition - 1]);
                        long expectedTimestamp = (timeGap == 0) ? result.getInputTimestamp() : (long) values[base - 1];
                        if (index < 0) {
                            expectedTimestamp = (timeGap == 0) ? preprocessor.getTimeStamp(shingleSize - 1 + index)
                                    : (long) values[base - 1];
                        }
                        result.setExpectedTimeStamp(expectedTimestamp);
                        double[] plausibleValues = Arrays.copyOf(values, base - 1);
                        result.setExpectedValues(0, plausibleValues, 1.0);
                    } else {
                        result.setExpectedValues(0, values, 1.0);
                    }
                }

                int startPosition = (shingleSize - 1 + result.getRelativeIndex()) * base;
                DiVector attribution = result.getAttribution();

                if (forestMode == ForestMode.TIME_AUGMENTED) {
                    --base;
                }
                double[] flattenedAttribution = new double[base];

                for (int i = 0; i < base; i++) {
                    flattenedAttribution[i] = attribution.getHighLowSum(startPosition + i);
                }
                result.setRelevantAttribution(flattenedAttribution);
                if (forestMode == ForestMode.TIME_AUGMENTED) {
                    result.setTimeAttribution(attribution.getHighLowSum(startPosition + base));
                }
            }
        }
        // will update the forest
        preprocessor.update(result.getCurrentInput(), point, result.getInputTimestamp(), result.getMissingValues(),
                forest);
        if (point != null) {
            if (result.getAnomalyGrade() > 0) {
                double[] postShift = preprocessor.getShift(); // may have changed
                result.setPostShift(postShift);
                result.setTransformDecay(preprocessor.getTransformDecay());
            }
        }
        // set on every point (null before output), so that a reused descriptor
        // reads as a new one
        result.readPostDeviations(preprocessor);
    }

    /**
     * @return a new builder.
     */
    public static Builder<?> builder() {
        return new Builder<>();
    }

    public static class Builder<T extends Builder<T>> {

        // We use Optional types for optional primitive fields when it doesn't make
        // sense to use a constant default.

        protected int dimensions;
        protected int sampleSize = DEFAULT_SAMPLE_SIZE;
        protected Optional<Integer> outputAfter = Optional.empty();
        protected Optional<Integer> startNormalization = Optional.empty();
        protected Optional<Integer> stopNormalization = Optional.empty();
        protected int numberOfTrees = DEFAULT_NUMBER_OF_TREES;
        protected Optional<Double> timeDecay = Optional.empty();
        protected Optional<Double> scoreDifferencing = Optional.empty();
        protected Optional<Double> lowerThreshold = Optional.empty();
        protected Optional<Double> weightTime = Optional.empty();
        protected Optional<Long> randomSeed = Optional.empty();
        protected boolean storeSequenceIndexesEnabled = DEFAULT_STORE_SEQUENCE_INDEXES_ENABLED;
        protected boolean centerOfMassEnabled = DEFAULT_CENTER_OF_MASS_ENABLED;
        protected boolean parallelExecutionEnabled = DEFAULT_PARALLEL_EXECUTION_ENABLED;
        protected Optional<Integer> threadPoolSize = Optional.empty();
        // the builder of the forest's trees; empty for RandomCutTree
        protected Optional<Supplier<? extends RandomCutTree.Builder<?>>> treeBuilder = Optional.empty();
        protected double boundingBoxCacheFraction = DEFAULT_BOUNDING_BOX_CACHE_FRACTION;
        protected int shingleSize = DEFAULT_SHINGLE_SIZE;
        protected Optional<Boolean> internalShinglingEnabled = Optional.empty();
        protected double initialAcceptFraction = DEFAULT_INITIAL_ACCEPT_FRACTION;
        protected double anomalyRate = 0.01;
        protected TransformMethod transformMethod = TransformMethod.NONE;
        protected ImputationMethod imputationMethod = RCF;
        protected boolean imputationMethodSpecified;
        protected ForestMode forestMode = ForestMode.STANDARD;
        protected ScoringStrategy scoringStrategy = ScoringStrategy.EXPECTED_INVERSE_DEPTH;
        protected boolean normalizeTime = false;
        protected double[] fillValues = null;
        protected double[] weights = null;
        protected Optional<Double> useImputedFraction = Optional.empty();
        protected boolean autoAdjust = false;
        protected double zFactor = DEFAULT_Z_FACTOR;
        protected boolean alertOnceInDrift = false;
        protected Optional<Double> transformDecay = Optional.empty();
        protected Optional<double[]> ignoreNearExpectedFromAbove = Optional.empty();
        protected Optional<double[]> ignoreNearExpectedFromBelow = Optional.empty();
        protected Optional<double[]> ignoreNearExpectedFromAboveByRatio = Optional.empty();
        protected Optional<double[]> ignoreNearExpectedFromBelowByRatio = Optional.empty();

        void validate() {
            if (forestMode == ForestMode.TIME_AUGMENTED) {
                if (internalShinglingEnabled.isPresent()) {
                    checkArgument(shingleSize == 1 || internalShinglingEnabled.get(),
                            " shingle size has to be 1 or " + "internal shingling must turned on");
                    checkArgument(transformMethod == TransformMethod.NONE || internalShinglingEnabled.get(),
                            " internal shingling must turned on for transforms");
                } else {
                    internalShinglingEnabled = Optional.of(true);
                }
                if (useImputedFraction.isPresent()) {
                    throw new IllegalArgumentException(" imputation infeasible");
                }
            } else if (forestMode == ForestMode.STREAMING_IMPUTE) {
                checkArgument(shingleSize > 1, "imputation with shingle size 1 is not meaningful");
                internalShinglingEnabled.ifPresent(x -> checkArgument(x,
                        " input cannot be shingled (even if internal representation is different) "));
            } else {
                if (!internalShinglingEnabled.isPresent()) {
                    internalShinglingEnabled = Optional.of(true);
                }
                if (useImputedFraction.isPresent()) {
                    throw new IllegalArgumentException(" imputation infeasible");
                }
            }
            if (startNormalization.isPresent()) {
                // we should not be setting normalizations unless we are careful
                if (outputAfter.isPresent()) {
                    // can be overspecified
                    checkArgument(outputAfter.get() + shingleSize - 1 > startNormalization.get(),
                            "output after has to wait till normalization, reduce normalization");
                } else {
                    int n = startNormalization.get();
                    checkArgument(n > 0, " startNormalization has to be positive");
                    // if start normalization is low then first few output can be 0
                    outputAfter = Optional
                            .of(max(max(1, (int) (sampleSize * DEFAULT_OUTPUT_AFTER_FRACTION)), n - shingleSize + 1));
                }
            } else {
                if (outputAfter.isPresent()) {
                    startNormalization = Optional.of(min(DEFAULT_START_NORMALIZATION, outputAfter.get()));
                }
            }
        }

        public ThresholdedRandomCutForest build() {
            validate();
            return new ThresholdedRandomCutForest(this);
        }

        protected RandomCutForest buildForest() {
            RandomCutForest.Builder builder = new RandomCutForest.Builder().dimensions(dimensions)
                    .sampleSize(sampleSize).numberOfTrees(numberOfTrees)
                    .storeSequenceIndexesEnabled(storeSequenceIndexesEnabled).centerOfMassEnabled(centerOfMassEnabled)
                    .parallelExecutionEnabled(parallelExecutionEnabled)
                    .boundingBoxCacheFraction(boundingBoxCacheFraction).shingleSize(shingleSize)
                    .internalShinglingEnabled(internalShinglingEnabled.get())
                    .initialAcceptFraction(initialAcceptFraction);
            if (forestMode != ForestMode.STREAMING_IMPUTE) {
                outputAfter.ifPresent(builder::outputAfter);
            } else {
                // forcing the change between internal and external shingling
                outputAfter.ifPresent(n -> {
                    int num = max(startNormalization.orElse(DEFAULT_START_NORMALIZATION), n) - shingleSize + 1;
                    checkArgument(num > 0, " max(start normalization, output after) should be at least " + shingleSize);
                    builder.outputAfter(num);
                });
            }
            timeDecay.ifPresent(builder::timeDecay);
            randomSeed.ifPresent(builder::randomSeed);
            threadPoolSize.ifPresent(builder::threadPoolSize);
            treeBuilder.ifPresent(builder::treeBuilder);
            return builder.build();
        }

        public T dimensions(int dimensions) {
            this.dimensions = dimensions;
            return (T) this;
        }

        public T sampleSize(int sampleSize) {
            this.sampleSize = sampleSize;
            return (T) this;
        }

        public T startNormalization(int startNormalization) {
            this.startNormalization = Optional.of(startNormalization);
            return (T) this;
        }

        public T stopNormalization(int stopNormalization) {
            this.stopNormalization = Optional.of(stopNormalization);
            return (T) this;
        }

        public T outputAfter(int outputAfter) {
            this.outputAfter = Optional.of(outputAfter);
            return (T) this;
        }

        public T numberOfTrees(int numberOfTrees) {
            this.numberOfTrees = numberOfTrees;
            return (T) this;
        }

        public T shingleSize(int shingleSize) {
            this.shingleSize = shingleSize;
            return (T) this;
        }

        public T timeDecay(double timeDecay) {
            this.timeDecay = Optional.of(timeDecay);
            return (T) this;
        }

        public T transformDecay(double transformDecay) {
            this.transformDecay = Optional.of(transformDecay);
            return (T) this;
        }

        public T zFactor(double zFactor) {
            this.zFactor = zFactor;
            return (T) this;
        }

        public T useImputedFraction(double fraction) {
            this.useImputedFraction = Optional.of(fraction);
            return (T) this;
        }

        public T randomSeed(long randomSeed) {
            this.randomSeed = Optional.of(randomSeed);
            return (T) this;
        }

        public T centerOfMassEnabled(boolean centerOfMassEnabled) {
            this.centerOfMassEnabled = centerOfMassEnabled;
            return (T) this;
        }

        public T parallelExecutionEnabled(boolean parallelExecutionEnabled) {
            this.parallelExecutionEnabled = parallelExecutionEnabled;
            return (T) this;
        }

        public T threadPoolSize(int threadPoolSize) {
            this.threadPoolSize = Optional.of(threadPoolSize);
            return (T) this;
        }

        /**
         * The builder of the forest's trees; see RandomCutForest.Builder#treeBuilder.
         */
        public T treeBuilder(Supplier<? extends RandomCutTree.Builder<?>> treeBuilder) {
            this.treeBuilder = Optional.of(treeBuilder);
            return (T) this;
        }

        public T storeSequenceIndexesEnabled(boolean storeSequenceIndexesEnabled) {
            this.storeSequenceIndexesEnabled = storeSequenceIndexesEnabled;
            return (T) this;
        }

        @Deprecated
        public T compact(boolean compact) {
            return (T) this;
        }

        public T internalShinglingEnabled(boolean internalShinglingEnabled) {
            this.internalShinglingEnabled = Optional.of(internalShinglingEnabled);
            return (T) this;
        }

        @Deprecated
        public T precision(Precision precision) {
            return (T) this;
        }

        public T boundingBoxCacheFraction(double boundingBoxCacheFraction) {
            this.boundingBoxCacheFraction = boundingBoxCacheFraction;
            return (T) this;
        }

        public T initialAcceptFraction(double initialAcceptFraction) {
            this.initialAcceptFraction = initialAcceptFraction;
            return (T) this;
        }

        public Random getRandom() {
            // If a random seed was given, use it to create a new Random. Otherwise, call
            // the 0-argument constructor
            return randomSeed.map(Random::new).orElseGet(Random::new);
        }

        public T anomalyRate(double anomalyRate) {
            this.anomalyRate = anomalyRate;
            return (T) this;
        }

        public T imputationMethod(ImputationMethod imputationMethod) {
            this.imputationMethod = imputationMethod;
            this.imputationMethodSpecified = true;
            return (T) this;
        }

        public T fillValues(double[] values) {
            // values cannot be a null
            this.fillValues = Arrays.copyOf(values, values.length);
            return (T) this;
        }

        public T weights(double[] values) {
            // values cannot be a null
            this.weights = Arrays.copyOf(values, values.length);
            return (T) this;
        }

        public T normalizeTime(boolean normalizeTime) {
            this.normalizeTime = normalizeTime;
            return (T) this;
        }

        public T transformMethod(TransformMethod method) {
            this.transformMethod = method;
            return (T) this;
        }

        public T forestMode(ForestMode forestMode) {
            this.forestMode = forestMode;
            return (T) this;
        }

        public T scoreDifferencing(double persistence) {
            this.scoreDifferencing = Optional.of(persistence);
            return (T) this;
        }

        public T autoAdjust(boolean autoAdjust) {
            this.autoAdjust = autoAdjust;
            return (T) this;
        }

        public T weightTime(double value) {
            this.weightTime = Optional.of(value);
            return (T) this;
        }

        public T ignoreNearExpectedFromAbove(double[] ignoreSimilarFromAbove) {
            this.ignoreNearExpectedFromAbove = Optional.ofNullable(ignoreSimilarFromAbove);
            return (T) this;
        }

        public T ignoreNearExpectedFromBelow(double[] ignoreSimilarFromBelow) {
            this.ignoreNearExpectedFromBelow = Optional.ofNullable(ignoreSimilarFromBelow);
            return (T) this;
        }

        public T ignoreNearExpectedFromAboveByRatio(double[] ignoreSimilarFromAboveByRatio) {
            this.ignoreNearExpectedFromAboveByRatio = Optional.ofNullable(ignoreSimilarFromAboveByRatio);
            return (T) this;
        }

        public T ignoreNearExpectedFromBelowByRatio(double[] ignoreSimilarFromBelowByRatio) {
            this.ignoreNearExpectedFromBelowByRatio = Optional.ofNullable(ignoreSimilarFromBelowByRatio);
            return (T) this;
        }

        public T scoringStrategy(ScoringStrategy scoringStrategy) {
            this.scoringStrategy = scoringStrategy;
            return (T) this;
        }

        public T alertOnce(boolean alertOnceInDrift) {
            this.alertOnceInDrift = alertOnceInDrift;
            return (T) this;
        }
    }
}
