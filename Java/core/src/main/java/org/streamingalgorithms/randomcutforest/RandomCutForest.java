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

package org.streamingalgorithms.randomcutforest;

import static java.lang.Math.max;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;
import static org.streamingalgorithms.randomcutforest.CommonUtils.toDoubleArray;
import static org.streamingalgorithms.randomcutforest.CommonUtils.toFloatArray;
import static org.streamingalgorithms.randomcutforest.DefaultScoreFunctions.*;
import static org.streamingalgorithms.randomcutforest.anomalydetection.AttributionVisitor.DEFAULT_ATTRIBUTION_FACTORY;
import static org.streamingalgorithms.randomcutforest.anomalydetection.ScoreVisitor.DEFAULT_SCORE_FACTORY;
import static org.streamingalgorithms.randomcutforest.returntypes.ConvergingAccumulator.CriticalDirection.HIGH;
import static org.streamingalgorithms.randomcutforest.summarization.Summarizer.DEFAULT_SEPARATION_RATIO_FOR_MERGE;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.Random;
import java.util.function.BiFunction;
import java.util.function.BinaryOperator;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.function.ToDoubleBiFunction;
import java.util.stream.Collector;

import org.streamingalgorithms.randomcutforest.anomalydetection.*;
import org.streamingalgorithms.randomcutforest.config.Config;
import org.streamingalgorithms.randomcutforest.config.Precision;
import org.streamingalgorithms.randomcutforest.cut.NormalizedCut;
import org.streamingalgorithms.randomcutforest.cut.Partition;
import org.streamingalgorithms.randomcutforest.executor.AbstractForestTraversalExecutor;
import org.streamingalgorithms.randomcutforest.executor.AbstractForestUpdateExecutor;
import org.streamingalgorithms.randomcutforest.executor.IStateCoordinator;
import org.streamingalgorithms.randomcutforest.executor.ITraversable;
import org.streamingalgorithms.randomcutforest.executor.ParallelForestTraversalExecutor;
import org.streamingalgorithms.randomcutforest.executor.ParallelForestUpdateExecutor;
import org.streamingalgorithms.randomcutforest.executor.PointStoreCoordinator;
import org.streamingalgorithms.randomcutforest.executor.SamplerPlusTree;
import org.streamingalgorithms.randomcutforest.executor.SequentialForestTraversalExecutor;
import org.streamingalgorithms.randomcutforest.executor.SequentialForestUpdateExecutor;
import org.streamingalgorithms.randomcutforest.imputation.ConditionalSampleSummarizer;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig.Combination;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig.Completion;
import org.streamingalgorithms.randomcutforest.imputation.ImputeVisitor;
import org.streamingalgorithms.randomcutforest.inspect.NearNeighborVisitor;
import org.streamingalgorithms.randomcutforest.interpolation.AnisotropicLocalVisitor;
import org.streamingalgorithms.randomcutforest.interpolation.EscapeVisitor;
import org.streamingalgorithms.randomcutforest.interpolation.InterpolationVisitor;
import org.streamingalgorithms.randomcutforest.interpolation.ReferenceSums;
import org.streamingalgorithms.randomcutforest.projection.TreeProjection;
import org.streamingalgorithms.randomcutforest.projection.TreeProjector;
import org.streamingalgorithms.randomcutforest.returntypes.*;
import org.streamingalgorithms.randomcutforest.sampler.CompactSampler;
import org.streamingalgorithms.randomcutforest.sampler.IStreamSampler;
import org.streamingalgorithms.randomcutforest.store.IPointStore;
import org.streamingalgorithms.randomcutforest.store.PointStore;
import org.streamingalgorithms.randomcutforest.summarization.ICluster;
import org.streamingalgorithms.randomcutforest.summarization.Summarizer;
import org.streamingalgorithms.randomcutforest.tree.IBoundingBoxView;
import org.streamingalgorithms.randomcutforest.tree.ITree;
import org.streamingalgorithms.randomcutforest.tree.NodeView;
import org.streamingalgorithms.randomcutforest.tree.RandomCutTree;
import org.streamingalgorithms.randomcutforest.util.ShingleBuilder;

/**
 * The RandomCutForest class is the interface to the algorithms in this package,
 * and includes methods for anomaly detection, anomaly detection with
 * attribution, density estimation, imputation, and forecasting. A Random Cut
 * Forest is a collection of Random Cut Trees and stream samplers. When an
 * update call is made to a Random Cut Forest, each sampler is independently
 * updated with the submitted (and if the point is accepted by the sampler, then
 * the corresponding Random Cut Tree is also updated. Similarly, when an
 * algorithm method is called, the Random Cut Forest proxies to the trees which
 * implement the actual scoring logic. The Random Cut Forest then combines
 * partial results into a final results.
 */
public class RandomCutForest {

    /**
     * Default sample size. This is the number of points retained by the stream
     * sampler.
     */
    public static final int DEFAULT_SAMPLE_SIZE = 256;

    /**
     * Default fraction used to compute the amount of points required by stream
     * samplers before results are returned.
     */
    public static final double DEFAULT_OUTPUT_AFTER_FRACTION = 0.25;

    /**
     * If the user doesn't specify an explicit time decay value, then we set it to
     * the inverse of this coefficient times sample size.
     */
    public static final double DEFAULT_SAMPLE_SIZE_COEFFICIENT_IN_TIME_DECAY = 10.0;

    /**
     * Default number of trees to use in the forest.
     */
    public static final int DEFAULT_NUMBER_OF_TREES = 50;

    /**
     * By default, trees will not store sequence indexes.
     */
    public static final boolean DEFAULT_STORE_SEQUENCE_INDEXES_ENABLED = false;

    /**
     * By default, trees will accept every point until full.
     */
    public static final double DEFAULT_INITIAL_ACCEPT_FRACTION = 1.0;

    /**
     * By default, the collection of points stored in the forest will increase from
     * a small size, as needed to maximum capacity
     */
    public static final boolean DEFAULT_DYNAMIC_RESIZING_ENABLED = true;

    /**
     * By default, shingling will be external
     */
    public static final boolean DEFAULT_INTERNAL_SHINGLING_ENABLED = false;

    /**
     * By default, shingles will be a sliding window and not a cyclic buffer
     */
    public static final boolean DEFAULT_INTERNAL_ROTATION_ENABLED = false;

    /**
     * By default, point stores will favor speed of size for larger shingle sizes
     */
    public static final boolean DEFAULT_DIRECT_LOCATION_MAP = false;

    /**
     * Default floating-point precision for internal data structures.
     */
    public static final Precision DEFAULT_PRECISION = Precision.FLOAT_32;

    /**
     * fraction of bounding boxes maintained by each tree
     */
    public static final double DEFAULT_BOUNDING_BOX_CACHE_FRACTION = 1.0;

    /**
     * By default, nodes will not store center of mass.
     */
    public static final boolean DEFAULT_CENTER_OF_MASS_ENABLED = false;

    /**
     * By default RCF is unaware of shingle size
     */
    public static final int DEFAULT_SHINGLE_SIZE = 1;

    /**
     * Parallel execution is enabled by default.
     */
    public static final boolean DEFAULT_PARALLEL_EXECUTION_ENABLED = false;

    public static final boolean DEFAULT_APPROXIMATE_ANOMALY_SCORE_HIGH_IS_CRITICAL = true;

    public static final double DEFAULT_APPROXIMATE_DYNAMIC_SCORE_PRECISION = 0.1;

    public static final int DEFAULT_APPROXIMATE_DYNAMIC_SCORE_MIN_VALUES_ACCEPTED = 5;

    /**
     * Random number generator used by the forest.
     */
    protected Random random;
    /**
     * The number of dimensions in the input data.
     */
    protected final int dimensions;
    /**
     * The sample size used by stream samplers in this forest.
     */
    protected final int sampleSize;
    /**
     * The shingle size (if known)
     */
    protected final int shingleSize;
    /**
     * The input dimensions for known shingle size and internal shingling
     */
    protected final int inputDimensions;
    /**
     * The number of points required by stream samplers before results are returned.
     */
    protected final int outputAfter;
    /**
     * The number of trees in this forest.
     */
    protected final int numberOfTrees;
    /**
     * The decay factor used by stream samplers in this forest.
     */
    protected double timeDecay;
    /**
     * Store the time information
     */
    protected final boolean storeSequenceIndexesEnabled;

    /**
     * enables internal shingling
     */
    protected final boolean internalShinglingEnabled;

    /**
     * The following can be set between 0 and 1 (inclusive) to achieve tradeoff
     * between smaller space, lower throughput and larger space, larger throughput
     */
    protected final double boundingBoxCacheFraction;
    /**
     * Enable center of mass at internal nodes
     */
    protected final boolean centerOfMassEnabled;
    /**
     * Enable parallel execution.
     */
    protected final boolean parallelExecutionEnabled;
    /**
     * Number of threads to use in the thread pool if parallel execution is enabled.
     */
    protected final int threadPoolSize;

    protected IStateCoordinator<?, float[]> stateCoordinator;
    protected ComponentList<?, float[]> components;

    /**
     * This flag is initialized to false. It is set to true when all component
     * models are ready.
     */
    private boolean outputReady;

    /**
     * used for initializing the compact forests
     */
    private final int initialPointStoreSize;
    private final int pointStoreCapacity;

    /**
     * An implementation of forest traversal algorithms.
     */
    protected AbstractForestTraversalExecutor traversalExecutor;

    /**
     * An implementation of forest update algorithms.
     */
    protected AbstractForestUpdateExecutor<?, float[]> updateExecutor;
    private IVisitorFactory<InterpolationMeasure> densityFactory;
    protected IVisitorFactory<AnisotropicLocalGeometry> anisotropicFactory;

    /**
     * Set by {@link #setMultiRead}: other threads may read at the same time, so no
     * call keeps state for the next.
     */
    private boolean multiRead;

    /**
     * Imputation's working state, kept across calls on the sequential path (see
     * {@link #reusesImputation}): one root walk re-armed per query, one view, per
     * tree the leaf its walk settles on, and the query an extrapolation step walks
     * with. Not part of the forest's state.
     */
    private ImputeVisitor imputeRoot;
    private NodeView imputeView;
    private int[] imputeLeaves;
    private float[] imputeValues;
    private long[] imputeKeys;
    private float[] imputeQuery;
    private final float[] imputeQuantiles = new float[3];

    /**
     * The projector of {@link #projectOnTree}, kept across calls like imputation's
     * state.
     */
    private TreeProjector projector;

    public <P> RandomCutForest(Builder<?> builder, IStateCoordinator<P, float[]> stateCoordinator,
            ComponentList<P, float[]> components, Random random) {
        this(builder, false);

        checkNotNull(stateCoordinator, "updateCoordinator must not be null");
        checkNotNull(components, "componentModels must not be null");
        checkNotNull(random, "random must not be null");

        this.stateCoordinator = stateCoordinator;
        this.components = components;
        this.random = random;
        initExecutors(stateCoordinator, components);
    }

    public RandomCutForest(Builder<?> builder) {
        this(builder, false);
        random = builder.getRandom();

        PointStore tempStore = PointStore.builder().internalRotationEnabled(builder.internalRotationEnabled)
                .capacity(pointStoreCapacity).initialSize(initialPointStoreSize)
                .internalShinglingEnabled(internalShinglingEnabled).shingleSize(shingleSize).dimensions(dimensions)
                .build();

        IStateCoordinator<Integer, float[]> stateCoordinator = new PointStoreCoordinator<>(tempStore);
        ComponentList<Integer, float[]> components = new ComponentList<>(numberOfTrees);
        for (int i = 0; i < numberOfTrees; i++) {
            ITree<Integer, float[]> tree = checkNotNull(builder.treeBuilder.get(), "treeBuilder must supply a builder")
                    .capacity(sampleSize).randomSeed(random.nextLong()).pointStoreView(tempStore)
                    .boundingBoxCacheFraction(boundingBoxCacheFraction).centerOfMassEnabled(centerOfMassEnabled)
                    .storeSequenceIndexesEnabled(storeSequenceIndexesEnabled).outputAfter(1).build();

            IStreamSampler<Integer> sampler = CompactSampler.builder().capacity(sampleSize).timeDecay(timeDecay)
                    .randomSeed(random.nextLong()).storeSequenceIndexesEnabled(storeSequenceIndexesEnabled)
                    .initialAcceptFraction(builder.initialAcceptFraction).build();

            components.add(new SamplerPlusTree<>(sampler, tree));
        }
        this.stateCoordinator = stateCoordinator;
        this.components = components;

        initExecutors(stateCoordinator, components);
    }

    protected <PointReference> void initExecutors(IStateCoordinator<PointReference, float[]> updateCoordinator,
            ComponentList<PointReference, float[]> components) {
        if (parallelExecutionEnabled) {
            traversalExecutor = new ParallelForestTraversalExecutor(components, threadPoolSize);
            updateExecutor = new ParallelForestUpdateExecutor<>(updateCoordinator, components, threadPoolSize);
        } else {
            traversalExecutor = new SequentialForestTraversalExecutor(components, dimensions, sampleSize);
            updateExecutor = new SequentialForestUpdateExecutor<>(updateCoordinator, components);
        }
    }

    /**
     * This constructor is responsible for initializing a forest's configuration
     * variables from a builder. The method signature contains a boolean argument
     * that isn't used. This argument exists only to create a distinct method
     * signature so that we can expose {@link #RandomCutForest(Builder)} as a
     * protected constructor.
     *
     * @param builder A Builder instance giving the desired random cut forest
     *                configuration.
     * @param notUsed This parameter is not used.
     */
    protected RandomCutForest(Builder<?> builder, boolean notUsed) {
        checkArgument(builder.numberOfTrees > 0, "numberOfTrees must be greater than 0");
        checkArgument(builder.sampleSize > 0, "sampleSize must be greater than 0");
        builder.outputAfter.ifPresent(n -> checkArgument(n > 0, "outputAfter must be greater than 0"));
        checkArgument(builder.dimensions > 0, "dimensions must be greater than 0");
        builder.timeDecay
                .ifPresent(timeDecay -> checkArgument(timeDecay >= 0, "timeDecay must be greater than or equal to 0"));
        builder.threadPoolSize.ifPresent(n -> {
            checkArgument(n >= 0, "cannot be negative");
            checkArgument((n > 0) || (!builder.parallelExecutionEnabled),
                    "threadPoolSize must be greater/equal than 0. To disable thread pool, set parallel execution to 'false'.");
        });
        checkArgument(builder.shingleSize == 1 || builder.dimensions % builder.shingleSize == 0, "wrong shingle size");
        if (builder.internalRotationEnabled) {
            checkArgument(builder.internalShinglingEnabled, " enable internal shingling");
        }
        builder.initialPointStoreSize
                .ifPresent(n -> checkArgument(n > 0, "initial point store must be greater than 0"));
        checkArgument(builder.boundingBoxCacheFraction >= 0, "cache cannot be negative");
        checkArgument(builder.boundingBoxCacheFraction <= 1, "incorrect cache fraction range");
        numberOfTrees = builder.numberOfTrees;
        sampleSize = builder.sampleSize;
        outputAfter = builder.outputAfter.orElse(max(1, (int) (sampleSize * DEFAULT_OUTPUT_AFTER_FRACTION)));
        internalShinglingEnabled = builder.internalShinglingEnabled;
        shingleSize = builder.shingleSize;
        dimensions = builder.dimensions;
        timeDecay = builder.timeDecay.orElse(1.0 / (DEFAULT_SAMPLE_SIZE_COEFFICIENT_IN_TIME_DECAY * sampleSize));
        storeSequenceIndexesEnabled = builder.storeSequenceIndexesEnabled;
        centerOfMassEnabled = builder.centerOfMassEnabled;
        parallelExecutionEnabled = builder.parallelExecutionEnabled;
        boundingBoxCacheFraction = builder.boundingBoxCacheFraction;
        inputDimensions = (internalShinglingEnabled) ? dimensions / shingleSize : dimensions;
        pointStoreCapacity = max(sampleSize * numberOfTrees + 1, 2 * sampleSize);
        initialPointStoreSize = builder.initialPointStoreSize.orElse(2 * sampleSize);

        if (parallelExecutionEnabled) {
            threadPoolSize = builder.threadPoolSize.orElse(Runtime.getRuntime().availableProcessors() - 1);
        } else {
            threadPoolSize = 0;
        }
        this.densityFactory = InterpolationVisitor.reusableFactory(1.0, centerOfMassEnabled);
        this.anisotropicFactory = AnisotropicLocalVisitor.factory(LocalGeometryConfig.DEFAULT);
    }

    /**
     * @return a new RandomCutForest builder.
     */
    public static Builder<?> builder() {
        return new Builder<>();
    }

    /**
     * Create a new RandomCutForest with optional arguments set to default values.
     *
     * @param dimensions The number of dimension in the input data.
     * @param randomSeed The random seed to use to create the forest random number
     *                   generator
     * @return a new RandomCutForest with optional arguments set to default values.
     */
    public static RandomCutForest defaultForest(int dimensions, long randomSeed) {
        return builder().dimensions(dimensions).randomSeed(randomSeed).build();
    }

    /**
     * Create a new RandomCutForest with optional arguments set to default values.
     *
     * @param dimensions The number of dimension in the input data.
     * @return a new RandomCutForest with optional arguments set to default values.
     */
    public static RandomCutForest defaultForest(int dimensions) {
        return builder().dimensions(dimensions).build();
    }

    /**
     * @return the number of trees in the forest.
     */
    public int getNumberOfTrees() {
        return numberOfTrees;
    }

    /**
     * @return the sample size used by stream samplers in this forest.
     */
    public int getSampleSize() {
        return sampleSize;
    }

    /**
     * @return the shingle size used by the point store.
     */
    public int getShingleSize() {
        return shingleSize;
    }

    /**
     * @return the number of points required by stream samplers before results are
     *         returned.
     */
    public int getOutputAfter() {
        return outputAfter;
    }

    /**
     * @return the number of dimensions in the data points accepted by this forest.
     */
    public int getDimensions() {
        return dimensions;
    }

    /**
     * @return return the decay factor used by stream samplers in this forest.
     */
    public double getTimeDecay() {
        return timeDecay;
    }

    /**
     * @return true if points are saved with sequence indexes, false otherwise.
     */
    public boolean isStoreSequenceIndexesEnabled() {
        return storeSequenceIndexesEnabled;
    }

    /**
     * For compact forests, users can choose to specify the desired floating-point
     * precision to use internally to store points. Choosing single-precision will
     * reduce the memory size of the model at the cost of requiring double/float
     * conversions.
     *
     * @return the desired precision to use internally to store points.
     */
    public Precision getPrecision() {
        return Precision.FLOAT_32;
    }

    @Deprecated
    public boolean isCompact() {
        return true;
    }

    /**
     * @return true if internal shingling is performed, false otherwise.
     */
    public boolean isInternalShinglingEnabled() {
        return internalShinglingEnabled;
    }

    /**
     * @return true if tree nodes retain the center of mass, false otherwise.
     */
    public boolean isCenterOfMassEnabled() {
        return centerOfMassEnabled;
    }

    /**
     * @return true if parallel execution is enabled, false otherwise.
     */
    public boolean isParallelExecutionEnabled() {
        return parallelExecutionEnabled;
    }

    public double getBoundingBoxCacheFraction() {
        return boundingBoxCacheFraction;
    }

    /**
     * @return the number of threads in the thread pool if parallel execution is
     *         enabled, 0 otherwise.
     */
    public int getThreadPoolSize() {
        return threadPoolSize;
    }

    public IStateCoordinator<?, ?> getUpdateCoordinator() {
        return stateCoordinator;
    }

    public ComponentList<?, ?> getComponents() {
        return components;
    }

    /**
     * used for scoring and other function, expands to a shingled point in either
     * case performs a clean copy
     *
     * @param point input point
     * @return a shingled copy or a clean copy
     */

    public float[] transformToShingledPoint(float[] point) {
        return stateCoordinator.getStore().transformToShingledPoint(point);
    }

    /**
     * does the pointstore use rotated shingles
     *
     * @return true/false based on pointstore
     */
    public boolean isRotationEnabled() {
        return stateCoordinator.getStore().isInternalRotationEnabled();
    }

    /**
     * transforms the missing indices on the input point to the corresponding
     * indices of a shingled point
     *
     * @param indexList input array of missing values
     * @param length    length of the input array
     * @return output array of missing values corresponding to shingle
     */
    protected int[] transformIndices(int[] indexList, int length) {
        return (internalShinglingEnabled && length == inputDimensions)
                ? stateCoordinator.getStore().transformIndices(indexList)
                : indexList;
    }

    /**
     *
     * @return the last known shingled point seen
     */
    public float[] lastShingledPoint() {
        checkArgument(internalShinglingEnabled, "incorrect use");
        return stateCoordinator.getStore().getInternalShingle();
    }

    /**
     *
     * @return the sequence index of the last known shingled point. If internal
     *         shingling is not enabled, then this would correspond to the number of
     *         updates
     */
    public long nextSequenceIndex() {
        return stateCoordinator.getStore().getNextSequenceIndex();
    }

    /**
     * Update the forest with the given point. The point is submitted to each
     * sampler in the forest. If the sampler accepts the point, the point is
     * submitted to the update method in the corresponding Random Cut Tree.
     *
     * @param point             The point used to update the forest.
     * @param updateShingleOnly only update the shingle (true for internal
     *                          shingling)
     */
    public void update(float[] point, boolean updateShingleOnly) {
        checkNotNull(point, "point must not be null");
        if (!internalShinglingEnabled && point.length != dimensions)
            throw new IllegalArgumentException("point.length must equal " + dimensions);
        if (internalShinglingEnabled && point.length != inputDimensions)
            throw new IllegalArgumentException(
                    "point.length must equal " + inputDimensions + " for internal shingling");
        checkArgument(!updateShingleOnly || internalShinglingEnabled,
                "update shingle setting is only valid for internal shingling");

        updateExecutor.update(point, updateShingleOnly);
    }

    @Deprecated
    public void update(double[] point) {
        update(toFloatArray(point), false);
    }

    public void update(float[] point) {
        update(point, false);
    }

    /**
     * Update the forest with the given point and a timestamp. The point is
     * submitted to each sampler in the forest as if that timestamp was the correct
     * stamp. storeSequenceIndexes must be false since the algorithm will not verify
     * the correctness of the timestamp.
     *
     * @param point       The point used to update the forest.
     * @param sequenceNum The timestamp of the corresponding point
     * @deprecated the forest reads float[]; use {@link #update(float[], long)}.
     */
    @Deprecated
    public void update(double[] point, long sequenceNum) {
        checkNotNull(point, "point must not be null");
        update(toFloatArray(point), sequenceNum);
    }

    public void update(float[] point, long sequenceNum) {
        checkNotNull(point, "point must not be null");
        checkArgument(!internalShinglingEnabled, "cannot be applied with internal shingling");
        checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        updateExecutor.update(point, sequenceNum);
    }

    /**
     * Update the forest such that each tree caches a fraction of the bounding
     * boxes. This allows for a tradeoff between speed and storage.
     *
     * @param cacheFraction The (approximate) fraction of bounding boxes used in
     *                      caching.
     */
    public void setBoundingBoxCacheFraction(double cacheFraction) {
        checkArgument(0 <= cacheFraction, "cache cannot be negative");
        checkArgument(cacheFraction <= 1, "cacheFraction must be between 0 and 1 (inclusive)");
        updateExecutor.getComponents().forEach(c -> c.setConfig(Config.BOUNDING_BOX_CACHE_FRACTION, cacheFraction));
    }

    /**
     * changes the setting of time dependent sampling on the fly
     *
     * @param timeDecay new value of sampling rate
     */
    public void setTimeDecay(double timeDecay) {
        checkArgument(0 <= timeDecay, "timeDecay must be greater than or equal to 0");
        this.timeDecay = timeDecay;
        updateExecutor.getComponents().forEach(c -> c.setConfig(Config.TIME_DECAY, timeDecay));
    }

    /**
     * The completion of the point's missing coordinates under the combination: the
     * conditional summary over the last of shingleSize blocks (all coordinates for
     * one), and the values the combination reads from it; one traversal of the
     * forest. MEDIAN and TYPICAL read getConditionalFieldSummary, NET and
     * ENERGY_NET the conditional field before it is summarized. Before the forest
     * is ready, an empty summary and its median.
     */
    private Completion imputeBlock(float[] point, int[] missingIndexes, double centrality, int shingleSize,
            Combination combination) {
        if ((combination == Combination.NET || combination == Combination.ENERGY_NET) && isOutputReady()) {
            checkArgument(centrality >= 0, " cannot be negative");
            checkArgument(centrality <= 1, "centrality needs to be in range [0,1]");
            checkArgument(point != null, " cannot be null");
            ConditionalSampleSummarizer summarizer = new ConditionalSampleSummarizer(
                    transformIndices(missingIndexes, point.length), transformToShingledPoint(point), centrality, false,
                    1, 0, shingleSize, stateCoordinator.getStore());
            return ImputeConfig.complete(combination, summarizer,
                    getConditionalField(point, missingIndexes, centrality));
        }
        boolean typical = (combination == Combination.TYPICAL);
        SampleSummary summary = getConditionalFieldSummary(point, missingIndexes, 1, 0, typical, false, centrality,
                shingleSize);
        return ImputeConfig.read(typical ? Combination.TYPICAL : Combination.MEDIAN, summary);
    }

    public void setMultiRead(boolean multiRead) {
        this.multiRead = multiRead;
        traversalExecutor.setMultiRead(multiRead);
        updateExecutor.setMultiRead(multiRead);
    }

    /**
     * Visit each of the trees in the forest and combine the individual results into
     * an aggregate result. A visitor is constructed for each tree using the visitor
     * factory, and then submitted to
     * {@link RandomCutTree#traverse(float[], IVisitorFactory)}. The results from
     * all the trees are combined using the accumulator and then transformed using
     * the finisher before being returned. Trees are visited in parallel using
     * {@link java.util.Collection#parallelStream()}.
     *
     * @param point          The point that defines the traversal path.
     * @param visitorFactory A factory method which is invoked for each tree to
     *                       construct a visitor.
     * @param accumulator    A function that combines the results from individual
     *                       trees into an aggregate result.
     * @param finisher       A function called on the aggregate result in order to
     *                       produce the final result.
     * @param <R>            The visitor result type. This is the type that will be
     *                       returned after traversing each individual tree.
     * @param <S>            The final type, after any final normalization at the
     *                       forest level.
     * @return The aggregated and finalized result after sending a visitor through
     *         each tree in the forest.
     */
    /**
     * The same visitor for a batch of points; result i is that of the single-point
     * method for points[i]. Each tree is walked for all the points before the next,
     * which keeps a tree's work together: with parallel execution each thread takes
     * a share of the trees for the whole batch. The forest must not be updated
     * during the call. The points are as the trees read them (already shingled, if
     * the forest shingles).
     *
     * @param points         the points, each of the forest's dimensions
     * @param visitorFactory creates the visitor; reusable factories get the batch
     *                       order, others are served point by point
     * @param accumulator    combines the trees' results of one point; not null
     * @param finisher       applied to each point's combined result
     * @return one result per point, in the order of the points
     */
    public <R, S> List<S> traverseForest(float[][] points, IVisitorFactory<R> visitorFactory,
            BinaryOperator<R> accumulator, Function<R, S> finisher) {
        checkNotNull(points, "points must not be null");
        for (float[] point : points) {
            checkNotNull(point, "point must not be null");
            checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        }
        checkNotNull(visitorFactory, "visitorFactory must not be null");
        checkNotNull(accumulator, "accumulator must not be null");
        checkNotNull(finisher, "finisher must not be null");
        return traversalExecutor.traverseForest(points, visitorFactory, accumulator, finisher);
    }

    /**
     * The anomaly scores of a batch of points, each as {@link #getAnomalyScore},
     * read tree by tree
     * ({@link #traverseForest(float[][], IVisitorFactory, BinaryOperator, Function)}).
     */
    public double[] getAnomalyScore(float[][] points) {
        double[] out = new double[points.length];
        if (!isOutputReady()) {
            return out;
        }
        float[][] shingled = new float[points.length][];
        for (int i = 0; i < points.length; i++) {
            shingled[i] = transformToShingledPoint(points[i]);
        }
        List<Double> sums = traverseForest(shingled, DEFAULT_SCORE_FACTORY, Double::sum, x -> x / numberOfTrees);
        for (int i = 0; i < out.length; i++) {
            out[i] = sums.get(i);
        }
        return out;
    }

    public <R, S> S traverseForest(float[] point, IVisitorFactory<R> visitorFactory, BinaryOperator<R> accumulator,
            Function<R, S> finisher) {

        checkNotNull(point, "point must not be null");
        checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        checkNotNull(visitorFactory, "visitorFactory must not be null");
        checkArgument(visitorFactory.isFoldable() || accumulator != null,
                "accumulator must not be null unless the visitor factory is foldable");
        checkNotNull(finisher, "finisher must not be null");

        return traversalExecutor.traverseForest(point, visitorFactory, accumulator, finisher);
    }

    /**
     * Visit each of the trees in the forest and combine the individual results into
     * an aggregate result. A visitor is constructed for each tree using the visitor
     * factory, and then submitted to
     * {@link RandomCutTree#traverse(float[], IVisitorFactory)}. The results from
     * individual trees are collected using the {@link java.util.stream.Collector}
     * and returned. Trees are visited in parallel using
     * {@link java.util.Collection#parallelStream()}.
     *
     * @param point          The point that defines the traversal path.
     * @param visitorFactory A factory method which is invoked for each tree to
     *                       construct a visitor.
     * @param collector      A collector used to aggregate individual tree results
     *                       into a final result.
     * @param <R>            The visitor result type. This is the type that will be
     *                       returned after traversing each individual tree.
     * @param <S>            The final type, after any final normalization at the
     *                       forest level.
     * @return The aggregated and finalized result after sending a visitor through
     *         each tree in the forest.
     */
    public <R, S> S traverseForest(float[] point, IVisitorFactory<R> visitorFactory, Collector<R, ?, S> collector) {

        checkNotNull(point, "point must not be null");
        checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        checkNotNull(visitorFactory, "visitorFactory must not be null");
        checkNotNull(collector, "collector must not be null");

        return traversalExecutor.traverseForest(point, visitorFactory, collector);
    }

    /**
     * Visit each of the trees in the forest sequentially and combine the individual
     * results into an aggregate result. A visitor is constructed for each tree
     * using the visitor factory, and then submitted to
     * {@link RandomCutTree#traverse(float[], IVisitorFactory)}. The results from
     * all the trees are combined using the {@link ConvergingAccumulator}, and the
     * method stops visiting trees after convergence is reached. The result is
     * transformed using the finisher before being returned.
     *
     * @param point          The point that defines the traversal path.
     * @param visitorFactory A factory method which is invoked for each tree to
     *                       construct a visitor.
     * @param accumulator    An accumulator that combines the results from
     *                       individual trees into an aggregate result and checks to
     *                       see if the result can be returned without further
     *                       processing.
     * @param finisher       A function called on the aggregate result in order to
     *                       produce the final result.
     * @param <R>            The visitor result type. This is the type that will be
     *                       returned after traversing each individual tree.
     * @param <S>            The final type, after any final normalization at the
     *                       forest level.
     * @return The aggregated and finalized result after sending a visitor through
     *         each tree in the forest.
     */
    public <R, S> S traverseForest(float[] point, IVisitorFactory<R> visitorFactory,
            ConvergingAccumulator<R> accumulator, Function<R, S> finisher) {

        checkNotNull(point, "point must not be null");
        checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        checkNotNull(visitorFactory, "visitorFactory must not be null");
        checkNotNull(accumulator, "accumulator must not be null");
        checkNotNull(finisher, "finisher must not be null");

        return traversalExecutor.traverseForest(point, visitorFactory, accumulator, finisher);
    }

    /**
     * Visit each of the trees in the forest and combine the individual results into
     * an aggregate result. A multi-visitor is constructed for each tree using the
     * visitor factory, and then submitted to
     * {@link RandomCutTree#traverseMulti(float[], IMultiVisitorFactory)}. The
     * results from all the trees are combined using the accumulator and then
     * transformed using the finisher before being returned.
     *
     * @param point          The point that defines the traversal path.
     * @param visitorFactory A factory method which is invoked for each tree to
     *                       construct a multi-visitor.
     * @param accumulator    A function that combines the results from individual
     *                       trees into an aggregate result.
     * @param finisher       A function called on the aggregate result in order to
     *                       produce the final result.
     * @param <R>            The visitor result type. This is the type that will be
     *                       returned after traversing each individual tree.
     * @param <S>            The final type, after any final normalization at the
     *                       forest level.
     * @return The aggregated and finalized result after sending a visitor through
     *         each tree in the forest.
     */
    public <R, S> S traverseForestMulti(float[] point, IMultiVisitorFactory<R> visitorFactory,
            BinaryOperator<R> accumulator, Function<R, S> finisher) {

        checkNotNull(point, "point must not be null");
        checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        checkNotNull(visitorFactory, "visitorFactory must not be null");
        checkNotNull(accumulator, "accumulator must not be null");
        checkNotNull(finisher, "finisher must not be null");

        return traversalExecutor.traverseForestMulti(point, visitorFactory, accumulator, finisher);
    }

    /**
     * Visit each of the trees in the forest and combine the individual results into
     * an aggregate result. A multi-visitor is constructed for each tree using the
     * visitor factory, and then submitted to
     * {@link RandomCutTree#traverseMulti(float[], IMultiVisitorFactory)}. The
     * results from individual trees are collected using the
     * {@link java.util.stream.Collector} and returned. Trees are visited in
     * parallel using {@link java.util.Collection#parallelStream()}.
     *
     * @param point          The point that defines the traversal path.
     * @param visitorFactory A factory method which is invoked for each tree to
     *                       construct a visitor.
     * @param collector      A collector used to aggregate individual tree results
     *                       into a final result.
     * @param <R>            The visitor result type. This is the type that will be
     *                       returned after traversing each individual tree.
     * @param <S>            The final type, after any final normalization at the
     *                       forest level.
     * @return The aggregated and finalized result after sending a visitor through
     *         each tree in the forest.
     */
    public <R, S> S traverseForestMulti(float[] point, IMultiVisitorFactory<R> visitorFactory,
            Collector<R, ?, S> collector) {

        checkNotNull(point, "point must not be null");
        checkArgument(point.length == dimensions, () -> "point.length must equal to " + dimensions);
        checkNotNull(visitorFactory, "visitorFactory must not be null");
        checkNotNull(collector, "collector must not be null");

        return traversalExecutor.traverseForestMulti(point, visitorFactory, collector);
    }

    // the following functions are provided to enable double[] compatibility
    // the RCF internally is single precision, because we cannot convincingly
    // separate
    // probability outcomes in single vs double precision in reasonable settings
    private <R> R asFloat(double[] p, Function<float[], R> fn) {
        return fn.apply(toFloatArray(p));
    }

    /**
     * @deprecated the forest reads float[]; convert once at the caller, as the
     *             float[] method of the same name expects.
     */
    @Deprecated
    public double getAnomalyScore(double[] p) {
        return asFloat(p, this::getAnomalyScore);
    }

    /**
     * @deprecated the forest reads float[]; convert once at the caller, as the
     *             float[] method of the same name expects.
     */
    @Deprecated
    public DiVector getAnomalyAttribution(double[] p) {
        return asFloat(p, this::getAnomalyAttribution);
    }

    /**
     * @deprecated the forest reads float[]; convert once at the caller, as the
     *             float[] method of the same name expects.
     */
    @Deprecated
    public double getApproximateAnomalyScore(double[] p) {
        return asFloat(p, this::getApproximateAnomalyScore);
    }

    /**
     * @deprecated the forest reads float[]; convert once at the caller, as the
     *             float[] method of the same name expects.
     */
    @Deprecated
    public DensityOutput getSimpleDensity(double[] p) {
        return asFloat(p, this::getSimpleDensity);
    }

    /**
     * Compute an anomaly score for the given point. The point being scored is
     * compared with the points in the sample to compute a measure of how anomalous
     * it is. Scores are greater than 0, with higher scores corresponding to bing
     * more anomalous. A threshold of 1.0 is commonly used to distinguish anomalous
     * points from non-anomalous ones.
     * <p>
     * See {@link ScoreVisitor} for more details about the anomaly score algorithm.
     *
     * @param point The point being scored.
     * @return an anomaly score for the given point.
     */
    public double getAnomalyScore(float[] point) {
        return scoreWith(point, DEFAULT_SCORE_FACTORY);
    }

    private Double scoreWith(float[] point, IVisitorFactory<Double> vf) {
        if (!isOutputReady())
            return 0.0;
        final Function<Double, Double> finisher = x -> x / numberOfTrees;

        return traverseForest(transformToShingledPoint(point), vf, Double::sum, finisher);
    }

    /**
     * Anomaly score under a gauge. weights is float[2 * dimensions], indexed like
     * the gap array: i is the high direction of coordinate i, i + dimensions the
     * low. Null is accepted and is exactly {@link #getAnomalyScore}. Passing all
     * ones must also reproduce it, which is the acceptance test.
     */
    public double getAnomalyScoreWeighted(float[] point, float[] weights) {
        return scoreWith(point, ScoreVisitor.scoreFactory(weights));
    }

    /**
     * Anomaly score evaluated sequentially with option of early stopping the early
     * stopping parameter precision gives an approximate solution in the range
     * (1-precision)*score(q)- precision, (1+precision)*score(q) + precision for the
     * score of a point q. In this function z is hardcoded to 0.1. If this function
     * is used, then not all the trees will be used in evaluation (but they have to
     * be updated anyways, because they may be used for the next q). The advantage
     * is that "almost certainly" anomalies/non-anomalies can be detected easily
     * with few trees.
     *
     * @param point input point q
     * @return anomaly score with early stopping with z=0.1
     */
    public double getApproximateAnomalyScore(float[] point) {
        if (parallelExecutionEnabled) {
            return getAnomalyScore(point); // parallel: exact fold path, no convergence
        }
        return approximateScore(point, DEFAULT_APPROXIMATE_DYNAMIC_SCORE_PRECISION,
                DEFAULT_APPROXIMATE_ANOMALY_SCORE_HIGH_IS_CRITICAL, DEFAULT_IGNORE_LEAF_MASS_THRESHOLD,
                DEFAULT_SCORE_SEEN, DEFAULT_SCORE_UNSEEN, DEFAULT_DAMP, DEFAULT_NORMALIZER);
    }

    /**
     * Compute an anomaly score attribution DiVector for the given point. The point
     * being scored is compared with the points in the sample to compute a measure
     * of how anomalous it is. The result DiVector will contain an anomaly score in
     * both the positive and negative directions for each dimension of the data.
     * <p>
     * See {@link AttributionVisitor} for more details about the anomaly score
     * algorithm.
     *
     * @param point The point being scored.
     * @return an anomaly score for the given point.
     */
    public DiVector getAnomalyAttribution(float[] point) {
        return attributionWith(point, AttributionVisitor.DEFAULT_ATTRIBUTION_FACTORY);
    }

    /**
     * The anomaly attribution of {@link #getAnomalyAttribution(float[])} as an
     * array of 2 * dimensions: the high directions of the coordinates, then the
     * low. With a buffer, the attribution is written into it and it is returned,
     * and nothing is allocated; with null, a new array is returned. An attribution
     * is a sum over trees and is kept in double, as the forest computes it; a
     * {@link DiVector} of it is {@code new DiVector(array)}.
     *
     * @param point  the point being scored
     * @param buffer an array of 2 * dimensions to write into, or null
     * @return the attribution: buffer, if one was given
     */
    public double[] getAnomalyAttribution(float[] point, double[] buffer) {
        checkArgument(buffer == null || buffer.length == 2 * dimensions,
                () -> "buffer must have length " + 2 * dimensions);
        double[] out = (buffer != null) ? buffer : new double[2 * dimensions];
        if (!isOutputReady()) {
            Arrays.fill(out, 0.0);
            return out;
        }
        checkNotNull(point, "point must not be null");
        float[] shingled = transformToShingledPoint(point);
        if (traversalExecutor.foldInto(shingled, AttributionVisitor.DEFAULT_ATTRIBUTION_FACTORY, out)) {
            for (int i = 0; i < out.length; i++) {
                out[i] /= numberOfTrees;
            }
            return out;
        }
        DiVector vector = attributionWith(point, AttributionVisitor.DEFAULT_ATTRIBUTION_FACTORY);
        System.arraycopy(vector.high, 0, out, 0, dimensions);
        System.arraycopy(vector.low, 0, out, dimensions, dimensions);
        return out;
    }

    /**
     * Gauged attribution. {@code weights} is float[2 * dimensions] in [high, low]
     * layout; null falls through to the unweighted singleton.
     *
     * <p>
     * attributionFactory builds a new factory per call and slotFor pools by factory
     * identity over four slots, so a caller scoring in a loop should hold the
     * factory and call attributionWith directly rather than going through here.
     * Same caveat as the score path.
     */
    public DiVector getAnomalyAttributionWeighted(float[] point, float[] weights) {
        return attributionWith(point, AttributionVisitor.attributionFactory(weights));
    }

    private DiVector attributionWith(float[] point, IVisitorFactory<DiVector> vf) {
        if (!isOutputReady())
            return new DiVector(dimensions);
        final Function<DiVector, DiVector> attributionFinisher = x -> x.scaleInPlace(1.0 / numberOfTrees);
        return traverseForest(transformToShingledPoint(point), vf, DiVector::addToLeft, attributionFinisher);
    }

    /**
     * Sequential version of attribution corresponding to getAnomalyScoreSequential;
     * The high-low sum in the result should be the same as the scalar score
     * computed by {@link #getAnomalyScore(double[])}.
     *
     * @param point The point being scored.
     * @return anomaly attribution for the given point.
     * @deprecated the forest reads float[]; use
     *             {@link #getApproximateAnomalyAttribution(float[])}.
     */
    @Deprecated
    public DiVector getApproximateAnomalyAttribution(double[] point) {
        return getApproximateAnomalyAttribution(toFloatArray(point));
    }

    public DiVector getApproximateAnomalyAttribution(float[] point) {
        if (parallelExecutionEnabled) {
            return getAnomalyAttribution(point);
        }
        return approximateAttribution(point, DEFAULT_APPROXIMATE_DYNAMIC_SCORE_PRECISION,
                DEFAULT_APPROXIMATE_ANOMALY_SCORE_HIGH_IS_CRITICAL, DEFAULT_ATTRIBUTION_FACTORY);
    }

    /**
     * Compute a density estimate at the given point.
     * <p>
     * See {@link InterpolationVisitor} and {@link DensityOutput} for more details
     * about the density computation.
     *
     * @param point The point where the density estimate is made.
     * @return A density estimate.
     */
    public DensityOutput getSimpleDensity(float[] point) {
        if (!isOutputReady()) {
            return new DensityOutput(dimensions, sampleSize);
        }

        Function<InterpolationMeasure, InterpolationMeasure> finisher = x -> x.scaleInPlace(1.0 / numberOfTrees);

        return new DensityOutput(traverseForest(transformToShingledPoint(point), densityFactory,
                InterpolationMeasure::addToLeft, finisher));
    }

    /**
     * The local geometry of the query under the default configuration: the cut,
     * passage and reading boxes of every tree, averaged over the trees.
     *
     * @param point query point
     * @return the geometry; empty (no trees) until the forest is ready to output
     */
    public AnisotropicLocalGeometry getAnisotropicGeometry(float[] point) {
        return getAnisotropicGeometry(point, LocalGeometryConfig.DEFAULT);
    }

    /**
     * The local geometry of the query, with the boxes read where the configuration
     * says. The default configuration uses the forest's cached visitor factory; any
     * other builds one for the call.
     *
     * @param point  query point
     * @param config where each tree reads its boxes
     * @return the geometry; empty (no trees) until the forest is ready to output
     */
    public AnisotropicLocalGeometry getAnisotropicGeometry(float[] point, LocalGeometryConfig config) {
        checkNotNull(config, "config must not be null");
        if (!isOutputReady()) {
            return AnisotropicLocalGeometry.empty(dimensions, config);
        }
        IVisitorFactory<AnisotropicLocalGeometry> factory = LocalGeometryConfig.DEFAULT.equals(config)
                ? anisotropicFactory
                : AnisotropicLocalVisitor.factory(config);
        return traverseForest(transformToShingledPoint(point), factory, AnisotropicLocalGeometry::merge, x -> x);
    }

    /**
     * How a random-cut insertion of the point would separate it: codisplacement,
     * range escape, the exits by face and the passage mass, averaged over the
     * trees.
     *
     * @param point query point
     * @return the reading; of no trees until the forest is ready to output
     */
    public Escape getEscape(float[] point) {
        if (!isOutputReady()) {
            return new Escape(dimensions);
        }
        return traverseForest(transformToShingledPoint(point), escapeFactory(), Escape::merge, x -> x);
    }

    /**
     * The escape of each point of a batch, read tree by tree; with sums, each
     * reading also carries the point's row against a reference set that was routed
     * through the trees beforehand ({@link ReferenceSums}). The forest must not be
     * updated between that routing and this call.
     *
     * @param points query points
     * @param sums   the reference set's sums, or null
     * @return one reading per point; empty lists until the forest is ready
     */
    public List<Escape> getEscape(float[][] points, ReferenceSums sums) {
        checkNotNull(points, "points must not be null");
        if (!isOutputReady()) {
            List<Escape> none = new ArrayList<>(points.length);
            for (int i = 0; i < points.length; i++) {
                none.add(new Escape(dimensions));
            }
            return none;
        }
        float[][] shingled = new float[points.length][];
        for (int i = 0; i < points.length; i++) {
            shingled[i] = transformToShingledPoint(points[i]);
        }
        IVisitorFactory<Escape> factory = (sums == null) ? escapeFactory()
                : EscapeVisitor.factory(LocalGeometryConfig.DEFAULT, sums);
        return traverseForest(shingled, factory, Escape::merge, x -> x);
    }

    private IVisitorFactory<Escape> escapeFactory;

    private IVisitorFactory<Escape> escapeFactory() {
        if (escapeFactory == null) {
            escapeFactory = EscapeVisitor.factory(LocalGeometryConfig.DEFAULT);
        }
        return escapeFactory;
    }

    /**
     * Given a point with missing values, return a collection of treesamples. These
     * tree samples can be postprocessed in a variety of ways -- primarily to
     * produce summaries and imputation. The treesamples correspond to pointstore
     * index, distances to tree points (excluding the missing values) the actual
     * point at the leaf and the tree sample is 1 for each tree.
     *
     *
     * @param point          A point with missing values.
     * @param missingIndexes An array containing the indexes of the missing values
     *                       in the point. The length of the array should be greater
     *                       than or equal to the number of missing values.
     * @param centrality     a parameter that provides a central estimation versus a
     *                       more random estimation
     * @return A collection of tree samples
     */
    protected List<ConditionalTreeSample> getConditionalField(float[] point, int[] missingIndexes, double centrality) {
        checkArgument(centrality >= 0, " cannot be negative");
        checkArgument(centrality <= 1, "centrality needs to be in range [0,1]");
        checkArgument(point != null, " cannot be null");
        if (!isOutputReady()) {
            return new ArrayList<>();
        }

        int[] liftedIndices = transformIndices(missingIndexes, point.length);
        IMultiVisitorFactory<ConditionalTreeSample> visitorFactory = ImputeVisitor.factory(liftedIndices, centrality);
        return traverseForestMulti(transformToShingledPoint(point), visitorFactory, ConditionalTreeSample.collector);
    }

    /**
     * Read-only: for each tree, the L1 distance, over the coordinates that are not
     * missing, between the point and the leaf the tree's imputation walk settles
     * on; the distances of {@link #getConditionalField}, without the points. Empty
     * before the forest is ready.
     *
     * @param point          A point with missing values.
     * @param missingIndexes The indexes of the missing values in the point.
     * @param centrality     as for {@link #getConditionalField}
     * @return one distance per tree
     */
    public double[] getConditionalFieldDistances(float[] point, int[] missingIndexes, double centrality) {
        List<ConditionalTreeSample> field = getConditionalField(point, missingIndexes, centrality);
        double[] distances = new double[field.size()];
        for (int i = 0; i < distances.length; i++) {
            distances[i] = field.get(i).distance;
        }
        return distances;
    }

    /**
     * Read-only: for each tree, the partition energy of the leaf the tree's
     * imputation walk settles on ({@link ConditionalTreeSample#energy}): the range
     * of the smallest box on the walk that holds both the completed query and the
     * leaf, the completed query being the query with the leaf's missing values; if
     * no box on the walk holds it, the range of the root box after it is enlarged
     * to hold it. It is neither the anomaly rank nor an evaluation of the forest's
     * combined completion. Empty before the forest is ready.
     *
     * @param point          A point with missing values.
     * @param missingIndexes The indexes of the missing values in the point.
     * @param centrality     as for {@link #getConditionalField}
     * @return one energy per tree
     */
    public double[] getConditionalFieldEnergies(float[] point, int[] missingIndexes, double centrality) {
        List<ConditionalTreeSample> field = getConditionalField(point, missingIndexes, centrality);
        double[] energies = new double[field.size()];
        for (int i = 0; i < energies.length; i++) {
            energies[i] = field.get(i).energy;
        }
        return energies;
    }

    /**
     * The function returns summary statistics of points close to a query point
     * (with possible missing values). The statics can perform an optional
     * multicentroid clustering
     *
     * @param point                   the query point
     * @param missingIndexes          the list of positions which are missing
     * @param numberOfRepresentatives number of representatives in a cluster
     * @param shrinkage               controls the shape of clusters (=0 corresponds
     *                                to spanning trees, and =1 corresponds to
     *                                centroidal clustering)
     * @param addtypical              an option to perform the clustering/not
     * @param project                 should the clustring/statistics be computed
     *                                only on the data projected to the entries in
     *                                missingIndexes
     * @param centrality              how closely should each tree try to predict
     *                                the missing values =0 implies loosely, =1
     *                                implies closely
     * @param shingleSize             the effective shingleSize -- the
     *                                clustering/statistics would be projected to
     *                                the last dimension/shinglesize values
     * @return a summary of the predictions returned by each tree
     */
    public SampleSummary getConditionalFieldSummary(float[] point, int[] missingIndexes, int numberOfRepresentatives,
            double shrinkage, boolean addtypical, boolean project, double centrality, int shingleSize) {
        // missing indexes can be null -- but then getNearNeighborsInSample may be more
        // efficient
        checkArgument(centrality >= 0, " cannot be negative");
        checkArgument(centrality <= 1, "centrality needs to be in range [0,1]");
        checkArgument(point != null, " cannot be null");
        if (!isOutputReady()) {
            return new SampleSummary(dimensions);
        }

        int[] liftedIndices = transformIndices(missingIndexes, point.length);
        ConditionalSampleSummarizer summarizer = new ConditionalSampleSummarizer(liftedIndices,
                transformToShingledPoint(point), centrality, project, numberOfRepresentatives, shrinkage, shingleSize,
                stateCoordinator.getStore());
        return summarizer.summarize(getConditionalField(point, missingIndexes, centrality), addtypical);
    }

    /**
     * Given a point with missing values, return a new point with the missing values
     * imputed. Each tree in the forest individual produces an imputed value. The
     * median imputed value is returned. This can be improved using
     * getConditionalSummary or getConditionalField
     *
     * @param point          A point with missing values.
     * @param missingIndexes An array containing the indexes of the missing values
     *                       in the point. The length of the array should be greater
     *                       than or equal to the number of missing values.
     * @return A point with the missing values imputed.
     */

    public float[] imputeMissingValues(float[] point, int[] missingIndexes) {
        return imputeMissingValues(point, missingIndexes, null, ImputeConfig.DEFAULT);
    }

    /**
     * As {@link #imputeMissingValues(float[], int[])}. With a buffer of the
     * forest's dimensions, the point as the trees see it, its missing coordinates
     * filled, is written into the buffer and the buffer is returned; with null, a
     * new array is returned. The buffer must not be the point.
     *
     * @param point          the point, with arbitrary values at the missing indexes
     * @param missingIndexes the indexes to impute
     * @param buffer         an array of {@link #getDimensions()} to write into, or
     *                       null
     * @return the imputed point: buffer, if one was given
     */
    public float[] imputeMissingValues(float[] point, int[] missingIndexes, float[] buffer) {
        return imputeMissingValues(point, missingIndexes, buffer, ImputeConfig.DEFAULT);
    }

    /**
     * As {@link #imputeMissingValues(float[], int[], float[])}, the missing
     * coordinates filled as the configuration combines the trees' completions.
     *
     * @param point          the point, with arbitrary values at the missing indexes
     * @param missingIndexes the indexes to impute
     * @param buffer         an array of {@link #getDimensions()} to write into, or
     *                       null
     * @param config         how the completions are combined; DEFAULT is the median
     * @return the imputed point: buffer, if one was given
     */
    public float[] imputeMissingValues(float[] point, int[] missingIndexes, float[] buffer, ImputeConfig config) {
        checkArgument(buffer == null || buffer.length == dimensions, () -> "buffer must have length " + dimensions);
        checkArgument(buffer == null || buffer != point, "the buffer must not be the point");
        checkNotNull(config, "config must not be null");
        if (!config.isMedian() && isOutputReady()) {
            float[] imputed = imputeBlock(point, missingIndexes, 1.0, 1, config.getCombination()).values;
            if (buffer == null) {
                return Arrays.copyOf(imputed, dimensions);
            }
            System.arraycopy(imputed, 0, buffer, 0, dimensions);
            return buffer;
        }
        if (!reusesImputation() || !isOutputReady()) {
            float[] median = getConditionalFieldSummary(point, missingIndexes, 1, 0, false, false, 1.0, 1).median;
            if (buffer == null) {
                return median;
            }
            System.arraycopy(median, 0, buffer, 0, dimensions);
            return buffer;
        }
        checkArgument(point != null, " cannot be null");
        // the query as the trees see it; returned with its missing coordinates filled
        float[] shingled;
        IPointStore<?, ?> store = stateCoordinator.getStore();
        if (buffer != null && store instanceof PointStore) {
            ((PointStore) store).transformToShingledPoint(point, buffer);
            shingled = buffer;
        } else {
            shingled = transformToShingledPoint(point);
        }
        int[] lifted = transformIndices(missingIndexes, point.length);
        int trees = conditionalLeaves(shingled, lifted, 1.0);
        checkKnownFinite(shingled);
        for (int i : lifted) {
            shingled[i] = imputedQuantiles(i, trees)[1];
        }
        if (buffer != null && shingled != buffer) {
            System.arraycopy(shingled, 0, buffer, 0, dimensions);
            return buffer;
        }
        return shingled;
    }

    /**
     * The summary reads the known coordinates of its output from the query and
     * refuses a value that is not finite; the same check, on every coordinate the
     * last conditional walk did not mark missing.
     */
    private void checkKnownFinite(float[] shingled) {
        for (int i = 0; i < shingled.length; i++) {
            float v = shingled[i];
            if (!imputeRoot.isMissing(i) && (Float.isNaN(v) || !Float.isFinite(v))) {
                throw new IllegalArgumentException(" improper input, must be finite, non-NaN values");
            }
        }
    }

    /**
     * Tree number {@code tree} restricted to points[0], ..., points[n - 1]: the
     * vertices at which their paths part and the leaves they reach, written into
     * out, which is cleared first (see {@link TreeProjection}). One walk over the
     * union of the points' paths, each vertex of it visited once; the points are
     * routed by the tree's own cuts, as a traversal routes one point. The points
     * are in the trees' space, of {@link #getDimensions()} coordinates (for a
     * shingled input, {@link #transformToShingledPoint} first); they are read, not
     * retained. Nothing is allocated once the projector is warm, except with
     * multiRead or a parallel executor, where each call takes its own. Before the
     * forest's output is ready, out holds no node.
     *
     * @param tree   the index of the tree, from 0 to {@link #getNumberOfTrees()} -
     *               1
     * @param points the points, at least n of them
     * @param n      how many to project, at most out's capacity
     * @param out    the projection to fill, of this forest's dimensions
     * @return out
     */
    public TreeProjection projectOnTree(int tree, float[][] points, int n, TreeProjection out) {
        checkArgument(0 <= tree && tree < components.size(), "no such tree");
        checkNotNull(points, "points must not be null");
        checkNotNull(out, "projection must not be null");
        checkArgument(out.dimensions == dimensions, "the projection must have the forest's dimensions");
        TreeProjector p = reusesImputation() ? projector : null;
        if (p == null) {
            p = new TreeProjector(dimensions);
            if (reusesImputation()) {
                projector = p;
            }
        }
        return p.project(components.get(tree), points, isOutputReady() ? n : 0, out);
    }

    /**
     * Every tree restricted to the points, tree t into out[t], as
     * {@link #projectOnTree} does for one.
     */
    public void projectOnTrees(float[][] points, int n, TreeProjection[] out) {
        checkNotNull(out, "projections must not be null");
        checkArgument(out.length == components.size(), "one projection per tree");
        for (int t = 0; t < out.length; t++) {
            projectOnTree(t, points, n, out[t]);
        }
    }

    /**
     * True when imputation may keep its working state across calls: the sequential
     * executor, and no concurrent readers. Otherwise every call builds its own,
     * through getConditionalFieldSummary, as it always has.
     */
    private boolean reusesImputation() {
        return !parallelExecutionEnabled && !multiRead;
    }

    /**
     * Walks every tree conditionally for the shingled query with the given
     * coordinates missing, as getConditionalField does, and records per tree the
     * point-store index of the leaf its walk settles on, in tree order. Returns the
     * number of trees. Nothing is allocated once the state exists.
     */
    private int conditionalLeaves(float[] shingled, int[] lifted, double centrality) {
        int trees = components.size();
        if (imputeRoot == null || imputeLeaves.length < trees) {
            imputeRoot = new ImputeVisitor(shingled, shingled, lifted, lifted, centrality, 0L);
            imputeView = new NodeView(dimensions, sampleSize);
            imputeLeaves = new int[trees];
            imputeValues = new float[trees];
            imputeKeys = new long[trees];
        }
        imputeRoot.rearm(shingled, lifted, centrality);
        imputeView.set(shingled);
        int n = 0;
        for (ITraversable c : components) {
            imputeView = c.reusableTraverseMulti(shingled, imputeRoot, imputeView);
            imputeLeaves[n++] = imputeRoot.getLeafPointIndex();
        }
        return n;
    }

    /**
     * Lower, median and upper over the trees of coordinate i of the leaves
     * {@link #conditionalLeaves} recorded, each tree of weight one: the values the
     * conditional summary gives for a missing coordinate, which it reads from the
     * store. Returned in a buffer the next call overwrites.
     */
    private float[] imputedQuantiles(int i, int trees) {
        IPointStore<?, float[]> store = stateCoordinator.getStore();
        for (int t = 0; t < trees; t++) {
            imputeValues[t] = store.valueAt(imputeLeaves[t], i);
        }
        ImputeConfig.quantiles(imputeValues, trees, SampleSummary.DEFAULT_PERCENTILE, imputeKeys, imputeQuantiles);
        return imputeQuantiles;
    }

    /**
     * The query an extrapolation step walks the trees with: the point, of the
     * forest's dimensions, as the trees see it, in a buffer the next step
     * overwrites (a new array for a store that writes no buffer).
     */
    private float[] walkQuery(float[] point) {
        IPointStore<?, float[]> store = stateCoordinator.getStore();
        if (!(store instanceof PointStore)) {
            return transformToShingledPoint(point);
        }
        if (imputeQuery == null) {
            imputeQuery = new float[dimensions];
        }
        ((PointStore) store).transformToShingledPoint(point, imputeQuery);
        return imputeQuery;
    }

    // number of missing values is redundant
    @Deprecated
    public float[] imputeMissingValues(float[] point, int numberOfMissingValues, int[] missingIndexes) {
        return imputeMissingValues(point, missingIndexes);
    }

    @Deprecated
    public double[] imputeMissingValues(double[] point, int numberOfMissingValues, int[] missingIndexes) {
        return toDoubleArray(imputeMissingValues(toFloatArray(point), numberOfMissingValues, missingIndexes));
    }

    /**
     * Given an initial shingled point, extrapolate the stream into the future to
     * produce a forecast. This method is intended to be called when the input data
     * is being shingled, and it works by imputing forward one shingle block at a
     * time.
     *
     * @param point        The starting point for extrapolation.
     * @param horizon      The number of blocks to forecast.
     * @param blockSize    The number of entries in a block. This should be the same
     *                     as the size of a single input to the shingle.
     * @param cyclic       If true then the shingling is cyclic, otherwise it's a
     *                     sliding shingle.
     * @param shingleIndex If cyclic is true, then this should be the current index
     *                     in the shingle. That is, the index where the next point
     *                     added to the shingle would be written. If cyclic is false
     *                     then this value is not used.
     * @return a forecasted time series.
     */
    @Deprecated
    double[] extrapolateBasic(double[] point, int horizon, int blockSize, boolean cyclic, int shingleIndex) {
        return toDoubleArray(extrapolateBasic(toFloatArray(point), horizon, blockSize, cyclic, shingleIndex));
    }

    @Deprecated
    float[] extrapolateBasic(float[] point, int horizon, int blockSize, boolean cyclic, int shingleIndex) {
        return extrapolateWithRanges(point, horizon, blockSize, cyclic, shingleIndex, 1.0).values;
    }

    // the following is provided for maximum flexibilty from the calling entity;
    // but likely use is extrapolateFromShingle(), which abstracts away rotation
    // etc.
    public RangeVector extrapolateWithRanges(float[] point, int horizon, int blockSize, boolean cyclic,
            int shingleIndex, double centrality) {
        return extrapolateWithRanges(point, horizon, blockSize, cyclic, shingleIndex, centrality, ImputeConfig.DEFAULT);
    }

    /**
     * As {@link #extrapolateWithRanges(float[], int, int, boolean, int, double)},
     * each block filled as the configuration combines the trees' completions.
     */
    public RangeVector extrapolateWithRanges(float[] point, int horizon, int blockSize, boolean cyclic,
            int shingleIndex, double centrality, ImputeConfig config) {
        checkNotNull(config, "config must not be null");
        checkArgument(0 < blockSize && blockSize < dimensions,
                "blockSize must be between 0 and dimensions (exclusive)");
        checkArgument(dimensions % blockSize == 0, "dimensions must be evenly divisible by blockSize");
        checkArgument(0 <= shingleIndex && shingleIndex < dimensions / blockSize,
                "shingleIndex must be between 0 (inclusive) and dimensions / blockSize");

        RangeVector result = new RangeVector(blockSize * horizon);
        int[] missingIndexes = new int[blockSize];
        float[] queryPoint = Arrays.copyOf(point, dimensions);

        if (cyclic) {
            extrapolateBasicCyclic(result, horizon, blockSize, shingleIndex, queryPoint, missingIndexes, centrality,
                    config.getCombination());
        } else {
            extrapolateBasicSliding(result, horizon, blockSize, queryPoint, missingIndexes, centrality,
                    config.getCombination());
        }

        return result;
    }

    // external management of shingle; can function for both internal and external
    // shingling
    // however blocksize has to be externally managed

    @Deprecated
    RangeVector extrapolateFromShingle(float[] shingle, int horizon, int blockSize, double centrality) {
        return extrapolateWithRanges(shingle, horizon, blockSize, isRotationEnabled(),
                ((int) nextSequenceIndex()) % shingleSize, centrality);
    }

    /**
     * Given an initial shingled point, extrapolate the stream into the future to
     * produce a forecast. This method is intended to be called when the input data
     * is being shingled, and it works by imputing forward one shingle block at a
     * time. If the shingle is cyclic, then this method uses 0 as the shingle index.
     *
     * @param point     The starting point for extrapolation.
     * @param horizon   The number of blocks to forecast.
     * @param blockSize The number of entries in a block. This should be the same as
     *                  the size of a single input to the shingle.
     * @param cyclic    If true then the shingling is cyclic, otherwise it's a
     *                  sliding shingle.
     * @return a forecasted time series.
     */
    @Deprecated
    double[] extrapolateBasic(double[] point, int horizon, int blockSize, boolean cyclic) {
        return toDoubleArray(extrapolateBasic(toFloatArray(point), horizon, blockSize, cyclic, 0));
    }

    protected float[] extrapolateBasic(float[] point, int horizon, int blockSize, boolean cyclic) {
        return extrapolateBasic(point, horizon, blockSize, cyclic, 0);
    }

    /**
     * Given a shingle builder, extrapolate the stream into the future to produce a
     * forecast. This method assumes you are passing in the shingle builder used to
     * preprocess points before adding them to this forest.
     *
     * @param builder The shingle builder used to process points before adding them
     *                to the forest.
     * @param horizon The number of blocks to forecast.
     * @return a forecasted time series.
     */
    @Deprecated
    public double[] extrapolateBasic(ShingleBuilder builder, int horizon) {
        return toDoubleArray(extrapolateBasic(toFloatArray(builder.getShingle()), horizon, builder.getInputPointSize(),
                builder.isCyclic(), builder.getShingleIndex()));
    }

    void extrapolateBasicSliding(RangeVector result, int horizon, int blockSize, float[] queryPoint,
            int[] missingIndexes, double centrality) {
        extrapolateBasicSliding(result, horizon, blockSize, queryPoint, missingIndexes, centrality, Combination.MEDIAN);
    }

    void extrapolateBasicSliding(RangeVector result, int horizon, int blockSize, float[] queryPoint,
            int[] missingIndexes, double centrality, Combination combination) {
        int resultIndex = 0;
        int tail = dimensions - blockSize;
        for (int y = 0; y < blockSize; y++) {
            missingIndexes[y] = tail + y;
        }
        // the missing block is the last at every step
        int[] lifted = transformIndices(missingIndexes, queryPoint.length);
        boolean median = (combination == Combination.MEDIAN) && reusesImputation();

        for (int k = 0; k < horizon; k++) {
            // shift all entries in the query point left by 1 block
            System.arraycopy(queryPoint, blockSize, queryPoint, 0, tail);

            if (median && isOutputReady()) {
                // the summary's output is the last block, the missing coordinates
                int trees = conditionalLeaves(walkQuery(queryPoint), lifted, centrality);
                for (int y = 0; y < blockSize; y++) {
                    float[] q = imputedQuantiles(tail + y, trees);
                    result.values[resultIndex] = queryPoint[tail + y] = q[1];
                    result.lower[resultIndex] = q[0];
                    result.upper[resultIndex] = q[2];
                    resultIndex++;
                }
                continue;
            }
            Completion completion = imputeBlock(queryPoint, missingIndexes, centrality, dimensions / blockSize,
                    combination);
            ImputeConfig.copyBlock(completion.values, completion.summary.lower, completion.summary.upper, 0, blockSize,
                    queryPoint, tail, result, resultIndex);
            resultIndex += blockSize;
        }
    }

    void extrapolateBasicCyclic(RangeVector result, int horizon, int blockSize, int shingleIndex, float[] queryPoint,
            int[] missingIndexes, double centrality) {
        extrapolateBasicCyclic(result, horizon, blockSize, shingleIndex, queryPoint, missingIndexes, centrality,
                Combination.MEDIAN);
    }

    void extrapolateBasicCyclic(RangeVector result, int horizon, int blockSize, int shingleIndex, float[] queryPoint,
            int[] missingIndexes, double centrality, Combination combination) {

        int resultIndex = 0;
        int currentPosition = shingleIndex;
        boolean median = (combination == Combination.MEDIAN) && reusesImputation();

        for (int k = 0; k < horizon; k++) {
            for (int y = 0; y < blockSize; y++) {
                missingIndexes[y] = (currentPosition + y) % dimensions;
            }

            if (median && isOutputReady()) {
                // the summary's output is every coordinate; the known ones are the query's
                float[] shingled = walkQuery(queryPoint);
                int trees = conditionalLeaves(shingled, transformIndices(missingIndexes, queryPoint.length),
                        centrality);
                checkKnownFinite(shingled);
                for (int y = 0; y < blockSize; y++) {
                    int i = (currentPosition + y) % dimensions;
                    float[] q = imputeRoot.isMissing(i) ? imputedQuantiles(i, trees) : null;
                    float value = (q == null) ? shingled[i] : q[1];
                    result.values[resultIndex] = queryPoint[i] = value;
                    result.lower[resultIndex] = (q == null) ? value : q[0];
                    result.upper[resultIndex] = (q == null) ? value : q[2];
                    resultIndex++;
                }
                currentPosition = (currentPosition + blockSize) % dimensions;
                continue;
            }
            Completion completion = imputeBlock(queryPoint, missingIndexes, centrality, 1, combination);
            // the block wraps at the end of the shingle: at most two runs
            int first = Math.min(blockSize, dimensions - currentPosition);
            ImputeConfig.copyBlock(completion.values, completion.summary.lower, completion.summary.upper,
                    currentPosition, first, queryPoint, currentPosition, result, resultIndex);
            if (first < blockSize) {
                ImputeConfig.copyBlock(completion.values, completion.summary.lower, completion.summary.upper, 0,
                        blockSize - first, queryPoint, 0, result, resultIndex + first);
            }
            resultIndex += blockSize;
            currentPosition = (currentPosition + blockSize) % dimensions;
        }
    }

    /**
     * Extrapolate the stream into the future to produce a forecast. This method is
     * intended to be called when the input data is being shingled internally, and
     * it works by imputing forward one shingle block at a time.
     *
     * @param horizon The number of blocks to forecast.
     * @return a forecasted time series.
     * @deprecated points are float[]; use {@link #extrapolateFromCurrentTime}.
     */
    @Deprecated
    public double[] extrapolate(int horizon) {
        return toDoubleArray(extrapolateFromCurrentTime(horizon));
    }

    public float[] extrapolateFromCurrentTime(int horizon) {
        checkArgument(internalShinglingEnabled, "incorrect use");
        IPointStore<?, ?> store = stateCoordinator.getStore();
        return extrapolateBasic(lastShingledPoint(), horizon, inputDimensions, store.isInternalRotationEnabled(),
                ((int) nextSequenceIndex()) % shingleSize);
    }

    /**
     * For each tree in the forest, follow the tree traversal path and return the
     * leaf node if the standard Euclidean distance between the query point and the
     * leaf point is smaller than the given threshold. Note that this will not
     * necessarily be the nearest point in the tree, because the traversal path is
     * determined by the random cuts in the tree. If the same leaf point is found in
     * multiple trees, those results will be combined into a single Neighbor in the
     * result.
     *
     * If sequence indexes are disabled for this forest, then the list of sequence
     * indexes will be empty in returned Neighbors.
     *
     * @param point             A point whose neighbors we want to find.
     * @param distanceThreshold The maximum Euclidean distance for a point to be
     *                          considered a neighbor.
     * @return a list of Neighbors, ordered from closest to furthest.
     */
    @Deprecated
    public List<Neighbor> getNearNeighborsInSample(double[] point, double distanceThreshold) {
        return getNearNeighborsInSample(toFloatArray(point), distanceThreshold);
    }

    public List<Neighbor> getNearNeighborsInSample(float[] point, double distanceThreshold) {
        checkNotNull(point, "point must not be null");
        checkArgument(distanceThreshold > 0, "distanceThreshold must be greater than 0");

        if (!isOutputReady()) {
            return Collections.emptyList();
        }

        IVisitorFactory<Optional<Neighbor>> visitorFactory = (tree, x) -> new NearNeighborVisitor(x, distanceThreshold);

        return traverseForest(transformToShingledPoint(point), visitorFactory, Neighbor.collector());
    }

    /**
     * For each tree in the forest, follow the tree traversal path and return the
     * leaf node. Note that this will not necessarily be the nearest point in the
     * tree, because the traversal path is determined by the random cuts in the
     * tree. If the same leaf point is found in multiple trees, those results will
     * be combined into a single Neighbor in the result.
     *
     * If sequence indexes are disabled for this forest, then sequenceIndexes will
     * be empty in the returned Neighbors.
     *
     * @param point A point whose neighbors we want to find.
     * @return a list of Neighbors, ordered from closest to furthest.
     */
    @Deprecated
    public List<Neighbor> getNearNeighborsInSample(double[] point) {
        return getNearNeighborsInSample(toFloatArray(point));
    }

    public List<Neighbor> getNearNeighborsInSample(float[] point) {
        return getNearNeighborsInSample(point, Double.POSITIVE_INFINITY);
    }

    /**
     * @return true if all samplers are ready to output results.
     */
    public boolean isOutputReady() {
        return outputReady || (outputReady = stateCoordinator.getTotalUpdates() >= outputAfter
                && components.stream().allMatch(IComponentModel::isOutputReady));
    }

    /**
     * @return true if all samplers in the forest are full.
     */
    public boolean samplersFull() {
        return stateCoordinator.getTotalUpdates() >= sampleSize;
    }

    /**
     * Returns the total number updates to the forest.
     *
     * The count of updates is represented with long type and may overflow.
     *
     * @return the total number of updates to the forest.
     */
    public long getTotalUpdates() {
        return stateCoordinator.getTotalUpdates();
    }

    public void pauseSampling() {
        updateExecutor.setCurrentlySampling(false);
    }

    public void resumeSampling() {
        updateExecutor.setCurrentlySampling(true);
    }

    public boolean isCurrentlySampling() {
        return updateExecutor.isCurrentlySampling();
    }

    /**
     * an L1 clustering primitive that shows the aggregation of the points stored in
     * RCF the clustering uses multi-centroid clustering introduced in CURE
     * https://en.wikipedia.org/wiki/CURE_algorithm However CURE also shrunk the
     * well scattered points by a fraction alpha (there by creating new points);
     * while that concept is used herein, the (multi) summarization algorithm
     * changes the distance metric as opposed to creating new points since
     * continuity of values is not an useful assumption in context of RCFs. The
     * usage of distance metric is similar to the discussion in
     * https://en.wikipedia.org/wiki/Data_stream_clustering See the examples package
     * for an example of dynamic summarization. /
     *
     * @param maxAllowed              maximum number of clusters one is willing to
     *                                see
     * @param shrinkage               a parameter that controls between spherical
     *                                nature (=1) and MST (=0), this corresponds to
     *                                the parameter alpha in the description above
     * @param numberOfRepresentatives number of centroids used to represent a
     *                                cluster, this is the parameter c in the
     *                                description of CURE
     * @param separationRatio         a parameter in [0,1] that controls how
     *                                zealously should the algorithm reduce the
     *                                number of clusters a default value of 0.8 is a
     *                                reasonable value for many settings. A value
     *                                close to 0 would tend to merge eveything into
     *                                a single cluster. The option is provided since
     *                                it can be of use in the future to produce
     *                                dendograms and similar information.
     * @param distance                a distance function for points
     * @param previous                a (possibly null) list of previous clustering
     *                                obtained. If the list is non-null then the
     *                                representatives of the previous cluster would
     *                                be added as zero weight points, ensuring that
     *                                the summarization is more smooth (in contrast
     *                                to two independent summarizations). The zero
     *                                weight points of the past can serve as
     *                                representatives of the current clustering.
     * @return a list of clusters
     */
    public List<ICluster<float[]>> summarize(int maxAllowed, double shrinkage, int numberOfRepresentatives,
            double separationRatio, ToDoubleBiFunction<float[], float[]> distance, List<ICluster<float[]>> previous) {
        return stateCoordinator.getStore().summarize(maxAllowed, shrinkage, numberOfRepresentatives, separationRatio,
                distance, previous);
    }

    // same as above with default filled in
    public List<ICluster<float[]>> summarize(int maxAllowed, double shrinkage, int numberOfRepresentatives,
            List<ICluster<float[]>> previous) {
        return summarize(maxAllowed, shrinkage, numberOfRepresentatives, DEFAULT_SEPARATION_RATIO_FOR_MERGE,
                Summarizer::L1distance, previous);
    }

    public static class Builder<T extends Builder<T>> {

        // We use Optional types for optional primitive fields when it doesn't make
        // sense to use a constant default.

        private int dimensions;
        private int sampleSize = DEFAULT_SAMPLE_SIZE;
        private Optional<Integer> outputAfter = Optional.empty();
        private int numberOfTrees = DEFAULT_NUMBER_OF_TREES;
        private Optional<Double> timeDecay = Optional.empty();
        private Optional<Long> randomSeed = Optional.empty();
        private boolean storeSequenceIndexesEnabled = DEFAULT_STORE_SEQUENCE_INDEXES_ENABLED;
        private boolean centerOfMassEnabled = DEFAULT_CENTER_OF_MASS_ENABLED;
        private boolean parallelExecutionEnabled = DEFAULT_PARALLEL_EXECUTION_ENABLED;
        private Optional<Integer> threadPoolSize = Optional.empty();
        private boolean directLocationMapEnabled = DEFAULT_DIRECT_LOCATION_MAP;
        private double boundingBoxCacheFraction = DEFAULT_BOUNDING_BOX_CACHE_FRACTION;
        private int shingleSize = DEFAULT_SHINGLE_SIZE;
        private Supplier<? extends RandomCutTree.Builder<?>> treeBuilder = RandomCutTree.Builder::new;

        private boolean internalShinglingEnabled = DEFAULT_INTERNAL_SHINGLING_ENABLED;
        protected boolean internalRotationEnabled = DEFAULT_INTERNAL_ROTATION_ENABLED;
        protected Optional<Integer> initialPointStoreSize = Optional.empty();
        protected double initialAcceptFraction = DEFAULT_INITIAL_ACCEPT_FRACTION;

        public T dimensions(int dimensions) {
            this.dimensions = dimensions;
            return (T) this;
        }

        public T sampleSize(int sampleSize) {
            this.sampleSize = sampleSize;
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

        public T initialPointStoreSize(int initialPointStoreSize) {
            this.initialPointStoreSize = Optional.of(initialPointStoreSize);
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
            this.internalShinglingEnabled = internalShinglingEnabled;
            return (T) this;
        }

        public T internalRotationEnabled(boolean internalRotationEnabled) {
            this.internalRotationEnabled = internalRotationEnabled;
            return (T) this;
        }

        @Deprecated
        public T dynamicResizingEnabled(boolean dynamicResizingEnabled) {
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

        /**
         * Use a supplied builder for each tree in the forest. The forest configures the
         * builder with its point store, sample size, per-tree seed, cache fraction,
         * center of mass and sequence index settings, and sets the tree's output
         * threshold to one.
         *
         * @param treeBuilder supplies a fresh tree builder for each tree
         * @return this forest builder
         */
        public T treeBuilder(Supplier<? extends RandomCutTree.Builder<?>> treeBuilder) {
            this.treeBuilder = checkNotNull(treeBuilder, "treeBuilder must not be null");
            return (T) this;
        }

        public RandomCutForest build() {
            return new RandomCutForest(this);
        }

        public Random getRandom() {
            // If a random seed was given, use it to create a new Random. Otherwise, call
            // the 0-argument constructor
            return randomSeed.map(Random::new).orElseGet(Random::new);
        }
    }

    /**
     * Score a point using the given scoring functions.
     *
     * @param point                   input point being scored
     * @param ignoreLeafMassThreshold said threshold
     * @param seen                    the function that applies if input is equal to
     *                                a previously seen sample in a leaf
     * @param unseen                  if the input does not have a match in the
     *                                leaves
     * @param damp                    damping function based on the duplicity of the
     *                                previously seen samples
     * @return anomaly score
     */
    public double getDynamicScore(float[] point, int ignoreLeafMassThreshold, BiFunction<Double, Double, Double> seen,
            BiFunction<Double, Double, Double> unseen, BiFunction<Double, Double, Double> damp) {
        checkArgument(ignoreLeafMassThreshold >= 0, "...");
        return scoreWith(point,
                ScoreVisitor.reusableFactory(false, ignoreLeafMassThreshold, DefaultScoreFunctions.score(seen),
                        DefaultScoreFunctions.score(unseen), DefaultScoreFunctions.damp(damp), NO_NORMALIZER, null));
    }

    /**
     * Similar to above but now the scoring takes in a function of Bounding Box to
     * probabilities (vector over the dimensions); and produces a score af-if the
     * tree were built using that function (when in reality the tree is an RCF).
     * Changing the defaultRCFgVec function to some other function f() will provide
     * a mechanism of dynamic scoring for trees that are built using f() which is
     * the purpose of TransductiveScalarScore visitor. Note that the answer is an
     * MCMC simulation and is not normalized (because the scoring functions are
     * flexible and unknown) and over a small number of trees the errors can be
     * large specially if vecSep is very far from defaultRCFgVec
     *
     * Given the large number of possible sources of distortion, ignoreLeafThreshold
     * is not supported.
     *
     * @param point  point to be scored
     * @param seen   the score function for seen point
     * @param unseen score function for unseen points
     * @param damp   dampening the score for duplicates
     * @param vecSep the function of (BoundingBox) -&gt; array of probabilities
     * @return the simuated score
     */

    public double getDynamicSimulatedScore(float[] point, BiFunction<Double, Double, Double> seen,
            BiFunction<Double, Double, Double> unseen, BiFunction<Double, Double, Double> damp,
            Function<IBoundingBoxView, double[]> vecSep) {

        if (!isOutputReady()) {
            return 0.0;
        }

        VisitorFactory<Double> visitorFactory = new VisitorFactory<>(
                (tree, y) -> new SimulatedTransductiveScalarScoreVisitor(tree.projectToTree(y), tree.getMass(), seen,
                        unseen, damp, CommonUtils::defaultRCFgVecFunction, vecSep));
        BinaryOperator<Double> accumulator = Double::sum;

        Function<Double, Double> finisher = sum -> sum / numberOfTrees;

        return traverseForest(transformToShingledPoint(point), visitorFactory, accumulator, finisher);
    }

    /**
     * Score a point using the given scoring functions. This method will
     * short-circuit before visiting all trees if the scores that are returned from
     * a subset of trees appears to be converging to a given value. See
     * {@link OneSidedConvergingDoubleAccumulator} for more about convergence.
     *
     * @param point                   input point
     * @param precision               controls early convergence
     * @param highIsCritical          this is true for the default scoring function.
     *                                If the user wishes to use a different scoring
     *                                function where anomaly scores are low values
     *                                (for example, height in tree) then this should
     *                                be set to false.
     * @param ignoreLeafMassThreshold said threshold
     * @param seen                    scoring function when the input matches some
     *                                tuple in the leaves
     * @param unseen                  scoring function when the input is not found
     * @param damp                    dampening function for duplicates which are
     *                                same as input (applies with seen)
     * @return the dynamic score under sequential early stopping
     */
    public double getApproximateDynamicScore(float[] point, double precision, boolean highIsCritical,
            int ignoreLeafMassThreshold, BiFunction<Double, Double, Double> seen,
            BiFunction<Double, Double, Double> unseen, BiFunction<Double, Double, Double> damp) {
        checkArgument(ignoreLeafMassThreshold >= 0, "incorrect threshold");

        if (parallelExecutionEnabled) {
            return getDynamicScore(point, ignoreLeafMassThreshold, seen, unseen, damp);
        }
        return approximateScore(point, precision, highIsCritical, ignoreLeafMassThreshold,
                DefaultScoreFunctions.score(seen), DefaultScoreFunctions.score(unseen),
                DefaultScoreFunctions.damp(damp), Normalizer.IDENTITY);
    }

    /**
     * Same as above, but for dynamic scoring. See the params of
     * getDynamicScoreParallel
     *
     * @param point                   point to be scored
     * @param ignoreLeafMassThreshold said threshold
     * @param seen                    score function for seen points
     * @param unseen                  score function for unseen points
     * @param newDamp                 dampening function for duplicates in the seen
     *                                function
     * @return dynamic scoring attribution DiVector
     */
    public DiVector getDynamicAttribution(float[] point, int ignoreLeafMassThreshold,
            BiFunction<Double, Double, Double> seen, BiFunction<Double, Double, Double> unseen,
            BiFunction<Double, Double, Double> newDamp) {
        checkArgument(ignoreLeafMassThreshold >= 0, "incorrect threshold");
        return attributionWith(point,
                AttributionVisitor.reusableFactory(false, ignoreLeafMassThreshold, DefaultScoreFunctions.score(seen),
                        DefaultScoreFunctions.score(unseen), DefaultScoreFunctions.damp(newDamp), NO_NORMALIZER, null));
    }

    /**
     * Attribution for dynamic sequential scoring; getL1Norm() should agree with
     * getDynamicScoringSequential
     *
     * @param point                   input
     * @param precision               parameter to stop early stopping
     * @param highIsCritical          are high values anomalous (otherwise low
     *                                values are anomalous)
     * @param ignoreLeafMassThreshold we ignore leaves with mass equal/below *
     *                                threshold
     * @param seen                    function for scoring points that have been
     *                                seen before
     * @param unseen                  function for scoring points not seen in tree
     * @param newDamp                 dampening function based on duplicates
     * @return attribution DiVector of the score
     */
    public DiVector getApproximateDynamicAttribution(float[] point, double precision, boolean highIsCritical,
            int ignoreLeafMassThreshold, BiFunction<Double, Double, Double> seen,
            BiFunction<Double, Double, Double> unseen, BiFunction<Double, Double, Double> newDamp) {
        checkArgument(ignoreLeafMassThreshold >= 0, "incorrect threshold");
        if (parallelExecutionEnabled) {
            return getDynamicAttribution(point, ignoreLeafMassThreshold, seen, unseen, newDamp);
        }
        return approximateAttribution(point, precision, highIsCritical,
                AttributionVisitor.reusableFactory(false, ignoreLeafMassThreshold, DefaultScoreFunctions.score(seen),
                        DefaultScoreFunctions.score(unseen), DefaultScoreFunctions.damp(newDamp), Normalizer.IDENTITY,
                        null));
    }

    private double approximateScore(float[] point, double precision, boolean highIsCritical,
            int ignoreLeafMassThreshold, ScoreFn seen, ScoreFn unseen, DampFn damp, Normalizer normalizer) {

        if (!isOutputReady()) {
            return 0.0;
        }

        IVisitorFactory<Double> visitorFactory = ScoreVisitor.reusableFactory(false, ignoreLeafMassThreshold, seen,
                unseen, damp, normalizer, null);

        ConvergingAccumulator<Double> accumulator = new OneSidedConvergingDoubleAccumulator(HIGH, precision,
                DEFAULT_APPROXIMATE_DYNAMIC_SCORE_MIN_VALUES_ACCEPTED, numberOfTrees);

        Function<Double, Double> finisher = sum -> sum / accumulator.getValuesAccepted();

        return traverseForest(transformToShingledPoint(point), visitorFactory, accumulator, finisher);
    }

    private DiVector approximateAttribution(float[] point, double precision, boolean highIsCritical,
            IVisitorFactory<DiVector> vf) {

        if (!isOutputReady()) {
            return new DiVector(dimensions);
        }

        ConvergingAccumulator<DiVector> accumulator = new PrimitiveConvergingAccumulator<>(HIGH, precision,
                DEFAULT_APPROXIMATE_DYNAMIC_SCORE_MIN_VALUES_ACCEPTED, numberOfTrees);
        Function<DiVector, DiVector> finisher = vector -> vector.scaleInPlace(1.0 / accumulator.getValuesAccepted());

        return traverseForest(transformToShingledPoint(point), vf, accumulator, finisher);
    }

    public Partition normalizedCut() {
        return NormalizedCut.of(this);
    }
}