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
import static java.lang.Math.min;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkState;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.LongToDoubleFunction;

import org.streamingalgorithms.randomcutforest.ComponentList;
import org.streamingalgorithms.randomcutforest.IRFVisitor;
import org.streamingalgorithms.randomcutforest.IVisitorFactory;
import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.config.ForestMode;
import org.streamingalgorithms.randomcutforest.executor.PointStoreCoordinator;
import org.streamingalgorithms.randomcutforest.executor.SamplerPlusTree;
import org.streamingalgorithms.randomcutforest.imputation.ImputeConfig;
import org.streamingalgorithms.randomcutforest.interpolation.EscapeVisitor;
import org.streamingalgorithms.randomcutforest.interpolation.ReferenceSums;
import org.streamingalgorithms.randomcutforest.parkservices.config.Calibration;
import org.streamingalgorithms.randomcutforest.returntypes.Escape;
import org.streamingalgorithms.randomcutforest.returntypes.LocalGeometryConfig;
import org.streamingalgorithms.randomcutforest.returntypes.RangeVector;
import org.streamingalgorithms.randomcutforest.returntypes.SampleSummary;
import org.streamingalgorithms.randomcutforest.returntypes.TimedRangeVector;
import org.streamingalgorithms.randomcutforest.sampler.CompactSampler;
import org.streamingalgorithms.randomcutforest.store.ContextStore;
import org.streamingalgorithms.randomcutforest.tree.ContextTree;
import org.streamingalgorithms.randomcutforest.tree.NodeStore;
import org.streamingalgorithms.randomcutforest.tree.NodeView;
import org.streamingalgorithms.randomcutforest.tree.RandomCutTree;
import org.streamingalgorithms.randomcutforest.tree.TreeReferenceSums;

/**
 * A forecaster on the forest of RCFCaster that completes the shingle by one of
 * several rules, so that the rules can be compared on one forest. The error
 * handling, calibration and preprocessing are those of RCFCaster.
 *
 * <p>
 * IMPUTE is RCFCaster's completion, an apparent insertion held one out: the
 * newest block of the shifted shingle is masked; in each tree the walk forks at
 * cuts on it and keeps the completion that leaves the full shingle least
 * anomalous (at centrality one, among the leaves the walk visits); the trees'
 * completions are combined as this model's {@link ImputeConfig} says
 * ({@link Builder#imputeConfig}): by default each coordinate is the median over
 * the trees on its own; TYPICAL reads a cluster representative, NET and
 * ENERGY_NET a weighted mean within a cell. The same configuration fills the
 * forecasts of the other contexts and the expected points of the corrections.
 * The block so assembled need not be one any tree proposed, and nothing checks
 * that it is reachable from the query. It is written into the temporary shingle
 * for the next step.
 *
 * <p>
 * PROBE is the passive probe. Every stored shingle is a context and carries, as
 * marks, the forecastHorizon blocks that followed it. The current shingle is
 * placed in each tree as an insertion would place it, without being inserted,
 * and every stored context counts with the affinity exp(-R/h) of the box at
 * which the two part, averaged over the level at which the insertion separates
 * the query; below that level R is the range of the attachment, held to that of
 * its parent, and above it the range of the stored box. One walk per tree
 * gives, for every step, the affinity-weighted mean of the marks (the
 * forecast), their weighted spread (the range), and their total affinity (the
 * support). A context counts once all its marks have arrived, so every step
 * reads the same contexts. This is the minimizer of the quadratic agreement
 * energy of the query with the stored contexts, each clamped at its observed
 * continuation. The scale h is a fraction of the median root range of the
 * trees.
 *
 * <p>
 * PROBE is GML2, the Gibbs mean: the weights exp(-R/h) are Boltzmann factors at
 * temperature h over the stored contexts, their total is the partition
 * function, and the forecast is the mean of the marks under that Gibbs measure.
 * Each tree's reading b / a is its Gibbs mean, the next H values in one shot,
 * with its partition function a; GML2 is their mean weighted by a, which is the
 * sum of the b over the sum of the a. The rule named GML1 here is the Hellinger
 * reading: the trees' means weighted by the square roots of their partition
 * functions, sum sqrt(a) (b / a) / sum sqrt(a). It is a mean, not the weighted
 * median of the marks that the paper calls GML1 (no rule here computes that);
 * the name is kept for compatibility. Both come from the same walks. Its range
 * is the probe's spread about it. GMD1 is a different reading again: a
 * coordinatewise weighted median on the star of the local Laplace reading, with
 * that reading's own affinities.
 *
 * <p>
 * Every stored context also carries the energy of its marks: the sum, over the
 * marks whose scores are known when it joins (all but the last, whose score
 * arrives with the next input), of the excess over 1 of the RCF score the
 * forest gave each mark's shingle when it arrived (0 when the score is at most
 * 1). The context enters the sums with the factor exp(-energy), in the count
 * and in the marks alike, so every reading of the sums (GML2, GML1, the
 * Corrector's probe) weighs it by its affinity times that factor, and a context
 * whose continuation the forest found strange counts less at every step. The
 * sums then keep both columns, without the factor and with it, so the readings
 * can be had either way (setReadScoreEnergy, true by default).
 *
 * <p>
 * The temperature is a fraction of the median root range by default. With
 * setLocalTemperature it is read from the query's own neighborhood instead: per
 * tree, the range with the query of the passage box, moved toward the stop box
 * (where the query is absorbed into the rest of the data) by the extent dial,
 * and the median of these over the trees, held at most at the default. The
 * local temperature applies to GML1 and to PROBE, and needs a forest of
 * ContextTrees; the CORRECTED rule keeps the default temperature.
 *
 * <p>
 * PROBE_ITERATED reads only the next block and is iterated as IMPUTE is.
 * CORRECTED is IMPUTE corrected by PROBE: per step and input coordinate, the
 * combination of the two with the least squared error over their past errors,
 * from the discounted second moments of those errors about zero, so that a bias
 * counts as error; until a step has enough errors, it is IMPUTE. The errors are
 * those of the two raw forecasts against the actuals, before any calibration.
 *
 * <p>
 * The probe also reports what the forest says about its own error. Each tree
 * has its own sample and its own cuts, so the trees' neighborhoods of the query
 * overlap only in part, and the probe is read in each tree. The weighted spread
 * of the continuations splits exactly in two: the spread of the continuations
 * within each tree's neighborhood, and the spread of the trees' own forecasts
 * around the pooled one (within squared plus between squared is the spread
 * squared, each tree weighted by its total affinity). The first is the
 * variation of the values on one geometry; the second is the movement of the
 * forecast from one geometry to another. Neither is the error against the
 * actual future; how well each predicts it is measured against the actuals.
 *
 * <p>
 * The point readings weigh every copy the context trees store, as ANALOG reads
 * them (a leaf of mass m counts m times, in every tree that holds it), by a
 * distance from the query to the copy's own point rather than by the range of a
 * box: LAPLACE by exp(-|q - x|_1 / h) and GAUSS by exp(-|q - x|_2^2 / h^2). The
 * smallest box that holds the query and one point has the L1 distance as its
 * range, so LAPLACE is GM with each box replaced by the tightest one. Their
 * temperature h is GM's own, global and the same for every query: the bandwidth
 * fraction of the median root range. LAPLACE_LOCAL and GAUSS_LOCAL take a local
 * one instead, h = sqrt(tau), with tau the temperature of the NEIGHBOR reading
 * at the same input and query (the analog fraction of the median squared
 * distance to the copies the trees reach). Each reading is one pass over the
 * stored copies, into scratch allocated once.
 *
 * <p>
 * GMD1 is the finite-budget absolute agreement of the query star of
 * LAPLACE_LOCAL (the same copies, conductances and score energies): from the
 * IMPUTE forecast, K implicit steps of size dtau of the energy sum_i c_i |z -
 * y_i|, at every step and input coordinate, with dtau = kappa / Z and Z the
 * total conductance, so that one step moves the forecast by at most kappa in
 * the forest's space; with no budget (the default) it is the limit, the
 * weighted median of the marks. GMD2 is the quadratic agreement of the same
 * star and budget: r^K times the anchor plus 1 - r^K times the weighted mean,
 * with r = 1 / (1 + kappa); with no budget it is LAPLACE_LOCAL itself. See
 * {@link #setGmdBudget(int, double)}.
 *
 * <p>
 * The forest is built here, from the builder's settings, on a
 * {@link ContextStore} and {@link ContextTree}s, without sequence indexes: each
 * stored shingle keeps its continuation of forecastHorizon blocks and the score
 * energies in the store, the trees keep the probe's sums at their nodes as they
 * are updated (an insertion or a deletion recomputes its path, and a context
 * that matures is announced to the trees once), and nothing is rebuilt. A
 * context carries its continuation for as long as it is stored; there is no
 * window. Build it with {@link #builder()} and
 * {@link #build(RCFCaster.Builder, Rule)}.
 *
 * <p>
 * There is no state mapper yet.
 */
public class EnergyCast extends RCFCaster {

    public enum Rule {
        IMPUTE, PROBE, PROBE_ITERATED, CORRECTED, GML1, ANALOG, NEIGHBOR, LAPLACE, GAUSS, LAPLACE_LOCAL, GAUSS_LOCAL,
        GMD1, GMD2,
        /** Local Laplace over the available prefix, followed by masked completion. */
        LAPLACE_PREFIX,
        /** Prefix reading restricted to contexts with the entire stored horizon. */
        LAPLACE_MATURE
    }

    /** Errors a step needs before CORRECTED moves away from IMPUTE. */
    public static int MIN_ERRORS_TO_CORRECT = 20;

    protected Rule rule;
    // how the forest fills a missing block, in every forecast and correction
    private final ImputeConfig imputeConfig;
    // the query of a corrected forecast, as process() publishes it
    protected Context correction = Context.LEGACY;
    protected double bandwidthFraction = 0.05;
    protected boolean insertion = true;
    protected boolean localTemperature = false;
    protected double extentDial = 0.1;

    // the store of the contexts, their continuations and score energies, and the
    // coordinator that records which index each stored shingle took
    private final int blockSize;
    private final ContextStore store;
    private final ContextCoordinator coordinator;
    // the newest block whose maturing context the trees have heard of, and the
    // newest block whose score is stored
    private long announcedThrough = -1;
    private long scoredThrough = -1;
    // the marks of one context, read from the store
    private final float[] markScratch;
    // added to every mark the readings read, by the time it arrived; null for none
    private LongToDoubleFunction markPerturbation = null;
    // whether the contexts carry the score energy as a factor
    private boolean scoreEnergy = true;
    private boolean readScoreEnergy = true;
    // the first column of the block the current row reads
    private int rowOffset;
    private long settledTimestamp = Long.MIN_VALUE;
    // whether the last forecast fell back to IMPUTE; whether the Corrector's
    // last combination, and the one it recorded at this input, had the probe
    private boolean lastFallback;
    private int lastContinuationPrefixLength;
    private double minimumContinuationSupport = 2;
    private boolean combinedProbe;
    private boolean recordedProbe;

    // the sums of the current snapshot, and the visitors that read them, one
    // detached reading per tree
    private ReferenceSums sums;
    private long sumsUpdates = -1;
    // the trees that keep the sums; empty when they are rebuilt
    private final List<ContextTree> energyTrees = new ArrayList<>();
    private double[] rootRanges;
    private double bandwidth;
    private IVisitorFactory<Escape> rowFactory;
    // the view the probe walks the trees with, kept from one walk to the next
    private NodeView rowView;
    // the local temperature: the visitor that reads the query's boxes and the
    // scales of the trees; the temperature of the last reading
    private EscapeVisitor boxVisitor;
    private NodeView boxView;
    private double[] scales;
    private double lastTemperature;
    // the analog baselines: the fraction of the median squared distance that is
    // their temperature
    private double analogFraction = 0.25;
    // the copies the point readings and GMD weigh: every stored point some tree
    // holds, or only the leaves the trees reach along the query's path
    private PointList pointList = PointList.ALL;
    // GMD1 and GMD2: the budget (steps, -1 for the limit, and the most one step
    // moves), and the scratch of the star's points
    private int gmdSteps = -1;
    private double gmdKappa = 1.0;
    private final ContinuationDiffusion diffusion = new ContinuationDiffusion();
    // every stored point with its continuation that some tree holds, at one input
    // and query, once, with its mass summed over the trees
    private final Copies all = new Copies();
    // the leaves the trees reach along the query's path, at one input and query,
    // the same way, and the median of their squared Euclidean distances, each
    // counted by its mass
    private final Copies path = new Copies();
    private double pathD2Median;
    // per store index, the gather that last saw it and its slot there (-1 without
    // its continuation)
    private int[] seenStamp;
    private int[] seenSlot;
    private int stamp;
    private final ContextTree.LeafIndexSink allSink = this::takeLeaf;
    // the list the last star was weighed on, the weights, the sums of a reading
    // and the scratch of the medians
    private Copies star;
    private double[] pointWeight;
    private double[] pointFirst;
    private double[] pointSecond;
    private double[] medianValue;
    private double[] medianMass;
    private final double[] medianBlock = new double[4];
    // GML1: the sums over the trees of the square root of a and of b over it
    private double rowRoot;
    private double[] rowHellinger;

    // the last reading of the probe, in the forest's space: the squares of the
    // spreads within and between the trees, per step and input coordinate, and
    // the mean over the trees of the total affinity
    private double[] rowWithin;
    private double[] rowBetween;
    private double rowSupport;
    private double[] rowSum;
    private int rowTrees;
    // the last direct probe's spreads, in the input's space; null without support
    private float[] lastWithin;
    private float[] lastBetween;
    private double lastSupport;

    // CORRECTED: the forecasts of IMPUTE and PROBE issued at the last
    // forecastHorizon steps, and the discounted moments of their errors
    private final float[][] pastImpute;
    private final float[][] pastProbe;
    // the input time each slot's forecasts were issued at; a slot settles only
    // against the actuals of its own issue
    private final long[] pastAt;
    private long issued;
    private final double[] sumII;
    private final double[] sumPP;
    private final double[] sumIP;
    private final int[] errors;
    private TimedRangeVector lastImpute;
    private TimedRangeVector lastProbe;
    private TimedRangeVector lastCorrected;
    private long correctedTimestamp = Long.MIN_VALUE;
    private Context correctedContext;
    // the input, context and centrality lastImpute was computed at: IMPUTE asked
    // again at them is that forecast
    private long imputedAt = Long.MIN_VALUE;
    private Context imputedContext;
    private double imputedCentrality = Double.NaN;
    // the trees' rows of the last walk, in the order the walk handed them over,
    // and the sums, input, point and temperature it was taken at: a row read again
    // at the same ones (the other block, GML1 after PROBE, an unrepaired query
    // equal to the repaired one) adds these rows in that order instead of walking
    private double[] walkRows = new double[0];
    private int walkCount;
    private ReferenceSums walkSums;
    private long walkUpdates = -1;
    private float[] walkPoint;
    private double walkTemperature = Double.NaN;

    /**
     * The builder of an EnergyCast: an RCFCaster builder whose forest is built
     * here.
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * An EnergyCast from its builder, {@link #builder()}, set as an RCFCaster's
     * would be; the forest is built on a ContextStore and ContextTrees.
     */
    public static EnergyCast build(RCFCaster.Builder builder, Rule rule) {
        checkArgument(builder instanceof Builder, "build from EnergyCast.builder()");
        checkArgument(rule != null, "a rule is needed");
        checkArgument(builder.forecastHorizon > 0, "need non-negative horizon");
        // a shingle of one block is read through its stored continuations; masked
        // completion needs a block of the shingle to condition on
        checkArgument(builder.dimensions > 1, "need more than one dimension");
        checkArgument(builder.shingleSize > 1 || !masks(rule),
                "a shingle of one block leaves masked completion nothing to condition on;"
                        + " build with a rule that reads the stored continuations");
        checkArgument(
                builder.forestMode != ForestMode.STREAMING_IMPUTE && builder.forestMode != ForestMode.TIME_AUGMENTED,
                "standard forest mode only");
        checkArgument(!builder.internalShinglingEnabled.isPresent() || builder.internalShinglingEnabled.get(),
                "internal shingling only");
        if (builder.errorHorizon == 0) {
            builder.errorHorizon = max(builder.sampleSize, 2 * builder.forecastHorizon);
        }
        builder.validate();
        return new EnergyCast(builder, rule);
    }

    protected EnergyCast(RCFCaster.Builder builder, Rule rule) {
        super(builder);
        this.rule = rule;
        Builder built = (Builder) builder;
        checkArgument(built.store != null, "the forest was not built by EnergyCast.Builder");
        store = built.store;
        coordinator = built.coordinator;
        built.store = null; // a builder builds one forest
        built.coordinator = null;
        imputeConfig = built.imputeConfig;
        blockSize = builder.dimensions / builder.shingleSize;
        int length = forecastHorizon * blockSize;
        markScratch = new float[length];
        pastImpute = new float[forecastHorizon][length];
        pastProbe = new float[forecastHorizon][length];
        pastAt = new long[forecastHorizon];
        Arrays.fill(pastAt, Long.MIN_VALUE);
        sumII = new double[length];
        sumPP = new double[length];
        sumIP = new double[length];
        errors = new int[forecastHorizon];
        rowWithin = new double[length];
        rowBetween = new double[length];
        rowHellinger = new double[length];
        for (RandomCutTree tree : TreeReferenceSums.trees(forest)) {
            checkArgument(tree instanceof ContextTree, "the forest is made of context trees");
            energyTrees.add((ContextTree) tree);
        }
        for (ContextTree tree : energyTrees) {
            tree.setColumns(columns(), this::columnsOf);
        }
        rootRanges = new double[energyTrees.size()];
    }

    /**
     * How this model's forest fills a missing block, set by
     * {@link Builder#imputeConfig}.
     */
    @Override
    public ImputeConfig imputeConfig() {
        return imputeConfig;
    }

    /**
     * The builder of an EnergyCast: the settings of an RCFCaster, and a forest
     * built on a {@link ContextStore} that keeps forecastHorizon blocks of
     * continuation, with {@link ContextTree}s and samplers that keep no sequence
     * indexes.
     */
    public static class Builder extends RCFCaster.Builder {
        private ContextStore store;
        private ContextCoordinator coordinator;
        private ImputeConfig imputeConfig = ImputeConfig.DEFAULT;

        /**
         * How the forest fills a missing block, in every forecast and correction of the
         * model; DEFAULT (the median) unless set. Set it first in a chain, as the
         * settings inherited from RCFCaster return its builder's type.
         */
        public Builder imputeConfig(ImputeConfig imputeConfig) {
            checkArgument(imputeConfig != null, "imputeConfig cannot be null");
            this.imputeConfig = imputeConfig;
            return this;
        }

        @Override
        public EnergyCast build() {
            return EnergyCast.build(this, Rule.CORRECTED);
        }

        @Override
        protected RandomCutForest buildForest() {
            checkArgument(forecastHorizon > 0, "need a positive horizon");
            checkArgument(!internalShinglingEnabled.isPresent() || internalShinglingEnabled.get(),
                    "internal shingling only");
            RandomCutForest.Builder<?> forestBuilder = RandomCutForest.builder().dimensions(dimensions)
                    .sampleSize(sampleSize).numberOfTrees(numberOfTrees).storeSequenceIndexesEnabled(false)
                    .centerOfMassEnabled(centerOfMassEnabled).parallelExecutionEnabled(parallelExecutionEnabled)
                    .boundingBoxCacheFraction(boundingBoxCacheFraction).shingleSize(shingleSize)
                    .internalShinglingEnabled(true).initialAcceptFraction(initialAcceptFraction);
            outputAfter.ifPresent(forestBuilder::outputAfter);
            timeDecay.ifPresent(forestBuilder::timeDecay);
            randomSeed.ifPresent(forestBuilder::randomSeed);
            threadPoolSize.ifPresent(forestBuilder::threadPoolSize);
            // as RandomCutForest(Builder) builds its point store, trees and samplers
            Random random = forestBuilder.getRandom();
            double decay = timeDecay
                    .orElse(1.0 / (RandomCutForest.DEFAULT_SAMPLE_SIZE_COEFFICIENT_IN_TIME_DECAY * sampleSize));
            int capacity = max(sampleSize * numberOfTrees + 1, 2 * sampleSize);
            store = ContextStore.builder().dimensions(dimensions).shingleSize(shingleSize).capacity(capacity)
                    .initialSize(2 * sampleSize).horizon(forecastHorizon).build();
            coordinator = new ContextCoordinator(store, 4 * forecastHorizon + 4);
            ComponentList<Integer, float[]> components = new ComponentList<>(numberOfTrees);
            for (int i = 0; i < numberOfTrees; i++) {
                ContextTree tree = ContextTree.builder().capacity(sampleSize).randomSeed(random.nextLong())
                        .pointStoreView(store).boundingBoxCacheFraction(boundingBoxCacheFraction)
                        .centerOfMassEnabled(centerOfMassEnabled).storeSequenceIndexesEnabled(false).outputAfter(1)
                        // the probability of every cut's dimension, kept as the cut is made: it
                        // changes no cut and costs one float per internal node
                        .storeCutDimensionProbability(true).build();
                CompactSampler sampler = CompactSampler.builder().capacity(sampleSize).timeDecay(decay)
                        .randomSeed(random.nextLong()).storeSequenceIndexesEnabled(false)
                        .initialAcceptFraction(initialAcceptFraction).build();
                components.add(new SamplerPlusTree<>(sampler, tree));
            }
            return new RandomCutForest(forestBuilder, coordinator, components, random);
        }
    }

    /**
     * The point store's coordinator, which also records the index each stored
     * shingle took, by the time of its last block, for the last ring times.
     */
    static final class ContextCoordinator extends PointStoreCoordinator<float[]> {
        private final ContextStore store;
        private final long[] at;
        private final int[] index;
        private long lastStored = -1;

        ContextCoordinator(ContextStore store, int ring) {
            super(store);
            this.store = store;
            at = new long[ring];
            Arrays.fill(at, -1);
            index = new int[ring];
        }

        @Override
        public Integer initUpdate(float[] point, long sequenceNumber, boolean updateShingleOnly) {
            Integer stored = super.initUpdate(point, sequenceNumber, updateShingleOnly);
            if (stored != null) {
                long time = store.getNextSequenceIndex() - 1;
                int slot = (int) (time % at.length);
                at[slot] = time;
                index[slot] = stored;
                lastStored = time;
            }
            return stored;
        }

        // the index the shingle whose last block arrived at time took; -1 if unknown
        int indexAt(long time) {
            if (time < 0) {
                return -1;
            }
            int slot = (int) (time % at.length);
            return (at[slot] == time) ? index[slot] : -1;
        }

        int ring() {
            return at.length;
        }

        long lastStored() {
            return lastStored;
        }
    }

    /** The store of the contexts. */
    public ContextStore getContextStore() {
        return store;
    }

    /**
     * Adds f(t) to every mark the readings read, t being the time the mark arrived
     * (the input count, from 0), in the forest's space: an experiment that
     * contaminates the marks alone, leaving the contexts, the queries and IMPUTE as
     * they are. Null for none. Set before the first input.
     */
    public void setMarkPerturbation(LongToDoubleFunction perturbation) {
        checkArgument(forest.getTotalUpdates() == 0, "set the perturbation before the first input");
        markPerturbation = perturbation;
    }

    /**
     * Sets the number of implicit steps, with -1 for the limit (the default). Each
     * GMD1 step moves each forecast coordinate by at most {@code kappa} in the
     * forest's space. Each GMD2 step closes the fraction
     * {@code kappa / (1 + kappa)} of the gap to the weighted mean.
     */
    public void setGmdBudget(int steps, double kappa) {
        checkArgument(steps >= -1, "steps must be -1 (the limit) or at least 0");
        checkArgument(kappa > 0 && Double.isFinite(kappa), "kappa must be positive");
        gmdSteps = steps;
        gmdKappa = kappa;
    }

    public int getGmdSteps() {
        return gmdSteps;
    }

    public double getGmdKappa() {
        return gmdKappa;
    }

    // one, the marks and their squares
    // one block (the count, the marks, their squares), or two with the score
    // energy: without the factor and with it
    private int columns() {
        int block = 1 + 2 * forecastHorizon * blockSize;
        return scoreEnergy ? 2 * block : block;
    }

    // the first column of the block the readings use
    private int readOffset() {
        return (scoreEnergy && readScoreEnergy) ? 1 + 2 * forecastHorizon * blockSize : 0;
    }

    public Rule getRule() {
        return rule;
    }

    public void setRule(Rule rule) {
        checkArgument(rule != null, "a rule is needed");
        this.rule = rule;
    }

    /** The query a corrected forecast starts from; LEGACY by default. */
    public Context getCorrection() {
        return correction;
    }

    /**
     * The query the Corrector's forecasts start from. The Corrector learns its
     * blend from the forecasts it issues itself, once per input, on this query;
     * OBSERVED is not supported, so read CORRECTED on the context set here, or the
     * blend applied was learned on another query.
     */
    public void setCorrection(Context correction) {
        checkArgument(correction != null && correction != Context.OBSERVED, "LEGACY or ALIGNED");
        this.correction = correction;
    }

    /** The scale of the affinity, as a fraction of the median root range. */
    public void setBandwidthFraction(double fraction) {
        checkArgument(fraction > 0, "must be positive");
        bandwidthFraction = fraction;
        sumsUpdates = -1;
    }

    /**
     * True to read the temperature of GML1 and PROBE from the query's own
     * neighborhood, false (the default) for a fraction of the median root range.
     */
    public void setLocalTemperature(boolean local) {
        localTemperature = local;
    }

    public boolean isLocalTemperature() {
        return localTemperature;
    }

    /**
     * The extent dial of the local temperature, in [0, 1]: 0 for the passage box, 1
     * for the stop box; 0.1 by default.
     */
    public void setExtentDial(double dial) {
        checkArgument(dial >= 0 && dial <= 1, "the dial is in [0, 1]");
        extentDial = dial;
    }

    /**
     * True to weigh every stored context by exp(-energy), the energy being the sum
     * over its marks but the last of max(0, score - 1) with the RCF score of each
     * mark's shingle on arrival (the default); false for no such weight. Set before
     * the first input.
     */
    public void setScoreEnergy(boolean on) {
        checkArgument(forest.getTotalUpdates() == 0, "set the score energy before the first input");
        scoreEnergy = on;
        if (rootRanges != null) {
            for (ContextTree tree : energyTrees) {
                tree.setColumns(columns(), this::columnsOf);
            }
        }
        sumsUpdates = -1;
    }

    /**
     * With the score energy on: true (the default) for readings weighed by it,
     * false for the readings without it, from the same sums.
     */
    public void setReadScoreEnergy(boolean on) {
        readScoreEnergy = on;
    }

    public boolean isReadScoreEnergy() {
        return readScoreEnergy;
    }

    public boolean isScoreEnergy() {
        return scoreEnergy;
    }

    /** The temperature of the last GML1 or PROBE reading. */
    public double getLastTemperature() {
        return lastTemperature;
    }

    /** True to place the probe as an insertion would, false to route it. */
    public void setInsertion(boolean insertion) {
        this.insertion = insertion;
        sumsUpdates = -1;
    }

    /** The IMPUTE forecast CORRECTED read at the last step, uncalibrated. */
    public TimedRangeVector getLastImpute() {
        return lastImpute;
    }

    /**
     * The PROBE forecast CORRECTED read at the last step, uncalibrated; null
     * without support.
     */
    public TimedRangeVector getLastProbe() {
        return lastProbe;
    }

    /**
     * Of the last direct probe, per step and input coordinate, in the input's
     * space: one standard deviation of the continuations within the trees'
     * neighborhoods. Null without support.
     */
    public float[] getLastWithinSpread() {
        return (lastWithin == null) ? null : Arrays.copyOf(lastWithin, lastWithin.length);
    }

    /**
     * Of the last direct probe, per step and input coordinate, in the input's
     * space: one standard deviation of the trees' own forecasts around the pooled
     * forecast. Null without support.
     */
    public float[] getLastBetweenSpread() {
        return (lastBetween == null) ? null : Arrays.copyOf(lastBetween, lastBetween.length);
    }

    /**
     * Of the last direct probe: the mean over the trees of the query's total
     * affinity to the contexts with marks (the support); 0 without support.
     */
    public double getLastSupport() {
        return lastSupport;
    }

    @Override
    public TimedRangeVector extrapolate(Calibration calibration, int horizon, boolean correct, double centrality) {
        TimedRangeVector answer = forecast(rule, horizon, correct, centrality);
        double[] last = getPreprocessor().getShingledInput(getPreprocessor().getShingleSize() - 1);
        calibrate(last, calibration, answer.rangeVector);
        return answer;
    }

    /**
     * How the query is formed while a flagged value is in the shingle.
     * <p>
     * OBSERVED uses the shingle as observed. LEGACY is the correction of
     * ThresholdedRandomCutForest.extrapolate: at the flagged step it uses the
     * expected point, but at later steps it hands the past corrector a gap one
     * larger than the scoring path does, so the flagged value stays in the query,
     * its expected value overwrites the value before it, and the older values move
     * one step. ALIGNED uses the scoring path's gap. The past corrector can replace
     * an overlapping part of the shingle and apply transform-specific adjustments.
     */
    public enum Context {
        OBSERVED, LEGACY, ALIGNED
    }

    /**
     * The forecast of a rule, in the input's space and uncalibrated. PROBE falls
     * back to IMPUTE when the query has no support. With correct, the query is
     * corrected as set by setCorrection.
     */
    public TimedRangeVector forecast(Rule which, int horizon, boolean correct, double centrality) {
        return forecast(which, horizon, correct ? correction : Context.OBSERVED, centrality);
    }

    /**
     * Whether the last forecast(rule, horizon, context, centrality) returned IMPUTE
     * in place of the rule asked for. A reading without support or a forest that is
     * still warming up can fall back to masked completion. For the continuation
     * prefix readings, this flag also covers a suffix filled by IMPUTE.
     */
    public boolean lastForecastFellBack() {
        return lastFallback;
    }

    /**
     * The number of leading blocks read from stored continuations on the most
     * recent continuation prefix forecast.
     */
    public int getLastContinuationPrefixLength() {
        return lastContinuationPrefixLength;
    }

    /**
     * The minimum effective number of stored histories per lead for
     * {@link Rule#LAPLACE_PREFIX}. The default is two. Tree copies of a stored
     * history share one weight when computing the effective count.
     */
    public void setMinimumContinuationSupport(double minimum) {
        checkArgument(Double.isFinite(minimum) && minimum >= 1, "support must be finite and at least one");
        minimumContinuationSupport = minimum;
    }

    /**
     * The weight of IMPUTE in the Corrector's combination at step `step` of the
     * horizon (0 for the first) and coordinate `coordinate` of the block: 1 until
     * the step has MIN_ERRORS_TO_CORRECT settled errors, and wherever the two
     * readings have agreed throughout. With lastForecastFellBack() false, a weight
     * of 1 is the Corrector's choice to keep the anchor, not a missing probe.
     */
    public double getCorrectionImputeWeight(int step, int coordinate) {
        checkArgument(step >= 0 && step < forecastHorizon && coordinate >= 0 && coordinate < blockSize,
                "incorrect step or coordinate");
        return imputeWeight(step * blockSize + coordinate);
    }

    /**
     * How many actuals the Corrector has settled at the given step of the horizon
     * (0 for the first). It settles each issued forecast once per step, when the
     * input at that step arrives.
     */
    public int getCorrectionErrorCount(int step) {
        checkArgument(step >= 0 && step < forecastHorizon, "incorrect step");
        return errors[step];
    }

    /** The uncalibrated forecast in the input's space, using the given context. */
    public TimedRangeVector forecast(Rule which, int horizon, Context context, double centrality) {
        checkArgument(which != null, "a rule is needed");
        checkArgument(context != null, "a context is needed");
        lastContinuationPrefixLength = 0;
        if (readsContinuationPrefix(which)) {
            checkArgument(horizon > 0 && horizon <= forecastHorizon, "lead exceeds the stored continuation horizon");
            checkArgument(preprocessor.getShingleSize() > 1, "masked completion needs at least two shingle blocks");
        }
        if (!forest.isOutputReady()) {
            lastFallback = true;
            return super.extrapolate(Calibration.NONE, horizon, context != Context.OBSERVED, centrality);
        }
        sync();
        switch (which) {
        case LAPLACE_PREFIX:
        case LAPLACE_MATURE:
            return forecastWithContinuationPrefix(horizon, context, centrality,
                    (which == Rule.LAPLACE_MATURE) ? forecastHorizon : 1);
        case PROBE: {
            checkArgument(horizon == forecastHorizon, "the probe reads the marks of the forecast horizon");
            TimedRangeVector direct = probe(context, localTemperature);
            lastFallback = (direct == null);
            return lastFallback ? impute(horizon, context, centrality) : direct;
        }
        case GML1: {
            checkArgument(horizon == forecastHorizon, "GML1 reads the marks of the forecast horizon");
            TimedRangeVector hellinger = hellinger(context);
            lastFallback = (hellinger == null);
            return lastFallback ? impute(horizon, context, centrality) : hellinger;
        }
        case ANALOG: {
            checkArgument(horizon == forecastHorizon, "the analog reads the marks of the forecast horizon");
            checkArgument(!energyTrees.isEmpty(), "the analog reads the copies of energy trees");
            TimedRangeVector analog = analog(context);
            lastFallback = (analog == null);
            return lastFallback ? impute(horizon, context, centrality) : analog;
        }
        case NEIGHBOR: {
            checkArgument(horizon == forecastHorizon, "the neighbors read the marks of the forecast horizon");
            TimedRangeVector neighbors = neighbors(context);
            lastFallback = (neighbors == null);
            return lastFallback ? impute(horizon, context, centrality) : neighbors;
        }
        case LAPLACE:
        case GAUSS:
        case LAPLACE_LOCAL:
        case GAUSS_LOCAL: {
            checkArgument(horizon == forecastHorizon, "the point readings read the marks of the forecast horizon");
            checkArgument(!energyTrees.isEmpty(), "the point readings read the copies of energy trees");
            boolean laplace = which == Rule.LAPLACE || which == Rule.LAPLACE_LOCAL;
            boolean local = which == Rule.LAPLACE_LOCAL || which == Rule.GAUSS_LOCAL;
            TimedRangeVector point = pointReading(context, laplace, local);
            lastFallback = (point == null);
            return lastFallback ? impute(horizon, context, centrality) : point;
        }
        case GMD1:
        case GMD2: {
            checkArgument(horizon == forecastHorizon, "GMD reads the marks of the forecast horizon");
            TimedRangeVector gmd = gmd(context, which == Rule.GMD1, centrality);
            lastFallback = (gmd == null);
            return lastFallback ? impute(horizon, context, centrality) : gmd;
        }
        case PROBE_ITERATED: {
            RangeVector iterated = probeIterated(query(context), horizon);
            lastFallback = (iterated == null);
            return lastFallback ? impute(horizon, context, centrality) : invert(iterated);
        }
        case CORRECTED: {
            checkArgument(horizon == forecastHorizon, "the correction is per step of the forecast horizon");
            TimedRangeVector answer = corrected(context, centrality);
            // without the probe the Corrector publishes IMPUTE unchanged
            lastFallback = !combinedProbe;
            return answer;
        }
        default:
            lastFallback = false;
            return impute(horizon, context, centrality);
        }
    }

    /**
     * Whether a rule completes a masked block of the query, which a shingle of one
     * block cannot. IMPUTE and CORRECTED start with masked completion.
     * {@link Rule#LAPLACE_PREFIX} uses it for the unsupported suffix.
     */
    public static boolean masks(Rule rule) {
        return rule == Rule.IMPUTE || rule == Rule.CORRECTED || readsContinuationPrefix(rule);
    }

    /** Whether this rule records the length of its analog prefix before IMC. */
    public static boolean readsContinuationPrefix(Rule rule) {
        return rule == Rule.LAPLACE_PREFIX || rule == Rule.LAPLACE_MATURE;
    }

    private TimedRangeVector forecastWithContinuationPrefix(int horizon, Context context, double centrality,
            int minimumSteps) {
        Copies local = gatherPath(context, true);
        Copies candidates = gatherAll(context, true);
        RangeVector answer = new RangeVector(horizon * blockSize);
        int prefix = ContinuationPrefix.read(store, local, candidates, answer, blockSize, minimumSteps, analogFraction,
                minimumContinuationSupport, readOffset() > 0, markPerturbation, spreadMultiplier());
        lastContinuationPrefixLength = prefix;
        lastFallback = prefix < horizon;
        if (prefix == 0) {
            return impute(horizon, context, centrality);
        }
        if (lastFallback) {
            float[] point = query(context);
            int size = prefix * blockSize;
            int used = Math.min(size, point.length);
            int retained = point.length - used;
            System.arraycopy(point, used, point, 0, retained);
            System.arraycopy(answer.values, size - used, point, retained, used);
            RangeVector tail = forest.extrapolateWithRanges(point, horizon - prefix, blockSize, false, 0, centrality,
                    imputeConfig);
            System.arraycopy(tail.values, 0, answer.values, size, tail.values.length);
            System.arraycopy(tail.lower, 0, answer.lower, size, tail.lower.length);
            System.arraycopy(tail.upper, 0, answer.upper, size, tail.upper.length);
        }
        return invert(answer);
    }

    // masked completion from the query of the context; OBSERVED and LEGACY are
    // ThresholdedRandomCutForest.extrapolate itself
    private TimedRangeVector impute(int horizon, Context context, double centrality) {
        checkState(preprocessor.getShingleSize() > 1,
                "a shingle of one block has no masked completion: IMPUTE and CORRECTED are not read,"
                        + " and the reading asked for had no support");
        if (context != Context.ALIGNED) {
            return super.extrapolate(Calibration.NONE, horizon, context == Context.LEGACY, centrality);
        }
        if (lastImpute != null && horizon == forecastHorizon && context == imputedContext
                && centrality == imputedCentrality && preprocessor.getInternalTimeStamp() == imputedAt) {
            return new TimedRangeVector(lastImpute);
        }
        return invert(
                forest.extrapolateWithRanges(query(context), horizon, blockSize, false, 0, centrality, imputeConfig));
    }

    // the shingle the forecast starts from. After an update the preprocessor's
    // time stamp is one past the newest value's, so gap is one more than the
    // number of steps since the flagged value; the scoring path's past corrector
    // takes that number of steps
    protected float[] query(Context context) {
        int shingleSize = preprocessor.getShingleSize();
        float[] point = preprocessor.getLastShingledPoint();
        int gap = (int) (preprocessor.getInternalTimeStamp() - lastAnomalyDescriptor.getInternalTimeStamp());
        if (gap <= shingleSize && context != Context.OBSERVED && lastAnomalyDescriptor.isExpectedRCFPointPresent()) {
            if (gap == 1) {
                point = lastAnomalyDescriptor.getExpectedRCFPoint();
            } else {
                int steps = (context == Context.ALIGNED) ? gap - 1 : gap;
                point = predictorCorrector.applyPastCorrector(point, steps, shingleSize, blockSize,
                        preprocessor.getScale(), transformMethod, lastAnomalyDescriptor);
            }
        }
        return Arrays.copyOf(point, point.length);
    }

    /**
     * Discards the point neighborhoods when a subclass changes the query between
     * updates.
     */
    protected final void invalidatePointNeighborhoods() {
        all.updates = -1;
        path.updates = -1;
    }

    private TimedRangeVector invert(RangeVector ranges) {
        return preprocessor.invertForecastRange(ranges, lastAnomalyDescriptor.getInputTimestamp(),
                lastAnomalyDescriptor.getDeltaShift(), lastAnomalyDescriptor.isExpectedRCFPointPresent(),
                lastAnomalyDescriptor.getExpectedTimeStamp());
    }

    // tells the trees of the contexts that matured since the last call, and
    // settles the forecasts CORRECTED issued against the newest input, once per
    // input
    private void sync() {
        long newest = store.getNextSequenceIndex() - 1; // the time of the newest block
        if (newest > announcedThrough) {
            announce(announcedThrough + 1, newest);
            announcedThrough = newest;
        }
        long timestamp = preprocessor.getInternalTimeStamp();
        if (timestamp != settledTimestamp) {
            settledTimestamp = timestamp;
            settle(getPreprocessor().getShingledInput(getPreprocessor().getShingleSize() - 1));
        }
    }

    // A context matures when the last block of its continuation arrives: the
    // block at time t matures the context whose shingle ended at t -
    // forecastHorizon. Tells the trees of each such context that is still stored;
    // after more blocks than the coordinator remembers, every tree recomputes.
    private void announce(long from, long to) {
        if (to - from + forecastHorizon >= coordinator.ring()) {
            for (ContextTree tree : energyTrees) {
                tree.refreshAll();
            }
            return;
        }
        for (long t = from; t <= to; t++) {
            long time = t - forecastHorizon;
            int index = coordinator.indexAt(time);
            if (index >= 0 && store.isLive(index) && store.getSequence(index) == time && store.isMature(index)) {
                for (ContextTree tree : energyTrees) {
                    tree.refresh(index);
                }
            }
        }
    }

    @Override
    void augment(ForecastDescriptor answer) {
        super.augment(answer);
        if (scoreEnergy) {
            arrive(answer.getRCFScore());
        }
    }

    // the energy of the newest block, once its shingle's score is known: the
    // forest stores the shingle before the score reaches here; a context's energy
    // leaves out its last mark, so the only contexts that read this block's
    // energy have not matured yet
    private void arrive(double score) {
        long newest = coordinator.lastStored();
        if (newest < 0 || newest != store.getNextSequenceIndex() - 1 || newest == scoredThrough) {
            return;
        }
        store.setNewestScore(score);
        scoredThrough = newest;
    }

    // whether a stored context has its columns: whether columnsOf would fill them
    private boolean hasColumns(int pointIndex) {
        return store.isLive(pointIndex) && store.isMature(pointIndex);
    }

    // the columns of a stored context: one, the marks and their squares; with
    // the score energy, the same again, each times exp(-energy)
    private boolean columnsOf(int pointIndex, double[] into) {
        int horizon = forecastHorizon;
        if (!hasColumns(pointIndex)) {
            return false;
        }
        int length = horizon * blockSize;
        store.getContinuationInto(pointIndex, horizon, markScratch, 0);
        long first = store.getSequence(pointIndex) + 1; // the time of the first mark
        for (int idx = 0; idx < length; idx++) {
            double y = markScratch[idx];
            if (markPerturbation != null) {
                y += markPerturbation.applyAsDouble(first + idx / blockSize);
            }
            into[1 + idx] = y;
            into[1 + length + idx] = y * y;
        }
        into[0] = 1;
        if (scoreEnergy) {
            // the last mark's score arrives with the next input
            double energy = store.markEnergySum(pointIndex, horizon - 1);
            double f = Math.exp(-energy);
            int block = 1 + 2 * length;
            for (int c = 0; c < block; c++) {
                into[block + c] = f * into[c];
            }
        }
        return true;
    }

    private boolean ensureSums() {
        long updates = forest.getTotalUpdates();
        if (updates != sumsUpdates) {
            sumsUpdates = updates;
            bandwidth = bandwidthFraction * medianRootRange();
            sums = (bandwidth > 0) ? ReferenceSums.ofTrees(columns(), bandwidth, insertion) : null;
            rowFactory = (sums == null) ? null : EscapeVisitor.factory(LocalGeometryConfig.DEFAULT, sums);
            if (sums != null && boxVisitor == null) {
                boxVisitor = new EscapeVisitor(forest.getDimensions(), LocalGeometryConfig.DEFAULT);
                scales = new double[energyTrees.size()];
            }
        }
        return sums != null;
    }

    // the temperature of a reading at a query in the forest's space
    private double temperature(float[] point) {
        if (!localTemperature || boxVisitor == null) {
            return bandwidth;
        }
        double local = localScale(point);
        return (local > 0) ? min(bandwidth, local) : bandwidth;
    }

    // the median over the trees of the range with the query of the passage box,
    // moved toward the stop box by the extent dial; 0 without a tree
    private double localScale(float[] point) {
        int m = 0;
        boxVisitor.resetAcrossQueries(point);
        if (boxView != null) {
            boxView.set(point); // a reused view keeps the last query's expanded point
        }
        for (ContextTree tree : energyTrees) {
            if (tree.rootNode() >= 0 && tree.getMass() > 0 && m < scales.length) {
                boxView = tree.reusableTraverse(point, boxVisitor, boxView);
                boxVisitor.foldOut();
                double passage = boxVisitor.getPassageRange();
                scales[m++] = passage + extentDial * max(0, boxVisitor.getStopRange() - passage);
            }
        }
        if (m == 0) {
            return 0;
        }
        Arrays.sort(scales, 0, m);
        return (m % 2 == 1) ? scales[m / 2] : 0.5 * (scales[m / 2 - 1] + scales[m / 2]);
    }

    /**
     * The temperature of the analog baselines, ANALOG and NEIGHBOR, as a fraction
     * of the median squared Euclidean distance from the query to the copies they
     * read: 0.25 by default.
     */
    /**
     * Which copies LAPLACE, GAUSS, their local forms and GMD weigh: ALL, every
     * stored point some tree holds, or TREES, the leaves the trees reach along the
     * query's path (the copies NEIGHBOR reads).
     */
    public enum PointList {
        ALL, TREES
    }

    public void setPointList(PointList list) {
        checkArgument(list != null, "a list is needed");
        pointList = list;
    }

    public PointList getPointList() {
        return pointList;
    }

    public void setAnalogFraction(double fraction) {
        checkArgument(fraction > 0, "the fraction must be positive");
        analogFraction = fraction;
    }

    public double getAnalogFraction() {
        return analogFraction;
    }

    // ANALOG: every stored point some tree holds, by brute force, weighed by
    // exp(-d * d / tau) times its factor in the sums and its mass summed over the
    // trees, as in the sums, so only the affinity differs from GM
    private TimedRangeVector analog(Context context) {
        return analogReading(gatherAll(context));
    }

    // NEIGHBOR: the leaf each tree reaches along the query's path, weighed as
    // ANALOG weighs its copies, counted by its mass in each tree that reached it
    private TimedRangeVector neighbors(Context context) {
        return analogReading(gatherPath(context));
    }

    // the copies of a list read by ANALOG's rule: tau is the analog fraction of
    // their median squared distance, each counted by its mass; null without copies
    private TimedRangeVector analogReading(Copies c) {
        int n = c.count;
        if (n == 0) {
            return null;
        }
        ensurePoint(n);
        double tau = analogFraction * massMedian(c.d2, c.mass, n);
        if (!(tau > 0)) {
            tau = Double.MIN_NORMAL; // most copies coincide with the query
        }
        boolean factor = readOffset() > 0;
        for (int i = 0; i < n; i++) {
            double k = c.mass[i] * Math.exp(-c.d2[i] / tau);
            pointWeight[i] = factor ? k * c.factor[i] : k;
        }
        return reading(c, n);
    }

    // every stored point with its continuation that some tree holds, at the
    // context's query, once per point: one pass over the leaves reads only their
    // indices and masses, and the store gives the distances and the score energies
    private Copies gatherAll(Context context) {
        return gatherAll(context, false);
    }

    private Copies gatherAll(Context context, boolean partial) {
        long updates = forest.getTotalUpdates();
        if (all.updates == updates && all.context == context && all.partial == partial) {
            return all;
        }
        all.updates = -1;
        all.partial = partial;
        all.ensure(energyTrees.size() * forest.getSampleSize());
        int indices = store.getIndexCapacity();
        if (seenStamp == null || seenStamp.length < indices) {
            seenStamp = new int[indices];
            seenSlot = new int[indices];
            stamp = 0;
        }
        if (++stamp == 0) { // the stamps wrapped: none of them is current
            Arrays.fill(seenStamp, 0);
            stamp = 1;
        }
        all.count = 0;
        for (ContextTree tree : energyTrees) {
            tree.forEachLeafIndex(allSink);
        }
        finish(all, context, forest.transformToShingledPoint(query(context)));
        return all;
    }

    // one leaf of the pass over every leaf: a point seen for the first time
    // joins when it has its continuation, and a point seen again adds its mass
    private void takeLeaf(int pointIndex, int mass) {
        if (seenStamp[pointIndex] != stamp) {
            seenStamp[pointIndex] = stamp;
            int steps = continuationSteps(pointIndex, all.partial);
            if (steps > 0) {
                seenSlot[pointIndex] = all.count;
                all.index[all.count] = pointIndex;
                all.steps[all.count] = steps;
                all.mass[all.count++] = mass;
            } else {
                seenSlot[pointIndex] = -1;
            }
        } else if (seenSlot[pointIndex] >= 0) {
            all.mass[seenSlot[pointIndex]] += mass;
        }
    }

    // the leaves the trees reach along the query's path that have their
    // continuations, once per point with its masses summed, and the median of
    // their squared distances
    private Copies gatherPath(Context context) {
        return gatherPath(context, false);
    }

    private int continuationSteps(int pointIndex, boolean partial) {
        if (!partial) {
            return store.hasContinuation(pointIndex) ? forecastHorizon : 0;
        }
        return store.isLive(pointIndex) ? store.availableSteps(pointIndex) : 0;
    }

    private Copies gatherPath(Context context, boolean partial) {
        long updates = forest.getTotalUpdates();
        if (path.updates == updates && path.context == context && path.partial == partial) {
            return path;
        }
        path.updates = -1;
        path.partial = partial;
        path.ensure(energyTrees.size());
        float[] point = forest.transformToShingledPoint(query(context));
        path.count = 0;
        for (ContextTree tree : energyTrees) {
            int leaf = tree.pathLeaf(point);
            if (leaf == NodeStore.Null) {
                continue;
            }
            int pointIndex = tree.leafPoint(leaf);
            int steps = continuationSteps(pointIndex, partial);
            if (steps == 0) {
                continue;
            }
            int slot = 0;
            while (slot < path.count && path.index[slot] != pointIndex) {
                slot++;
            }
            if (slot == path.count) {
                path.index[slot] = pointIndex;
                path.steps[slot] = steps;
                path.mass[slot] = 0;
                path.count++;
            }
            path.mass[slot] += tree.leafMass(leaf);
        }
        finish(path, context, point);
        if (!partial) {
            pathD2Median = massMedian(path.d2, path.mass, path.count);
        }
        return path;
    }

    // the distances to the point on the shingle and the score factors of a
    // gathered list, read from the store in place
    private void finish(Copies c, Context context, float[] point) {
        store.distancesInto(point, c.index, c.count, c.l1, c.d2);
        if (!c.partial && scoreEnergy) {
            store.markEnergySumsInto(c.index, c.count, forecastHorizon - 1, c.factor);
            for (int k = 0; k < c.count; k++) {
                c.factor[k] = Math.exp(-c.factor[k]);
            }
        } else if (!c.partial) {
            Arrays.fill(c.factor, 0, c.count, 1.0);
        }
        c.updates = forest.getTotalUpdates();
        c.context = context;
    }

    // the median of the first n values, each counted by its mass: the value a
    // sort of the values repeated by their masses has at half their number
    private double massMedian(double[] values, double[] masses, int n) {
        if (n == 0) {
            return 0;
        }
        if (medianValue == null || medianValue.length < n) {
            medianValue = new double[n];
            medianMass = new double[n];
        }
        double m = 0;
        for (int i = 0; i < n; i++) {
            m += masses[i];
        }
        System.arraycopy(values, 0, medianValue, 0, n);
        System.arraycopy(masses, 0, medianMass, 0, n);
        // the (m / 2)-th of the repeated values from 0: the first whose cumulative
        // mass exceeds m / 2
        return ContinuationDiffusion.weightedSplit(medianValue, medianMass, 0, n - 1, Math.floor(m / 2) + 1,
                medianBlock);
    }

    // the local temperature of the Gaussian forms: the analog fraction of the
    // median squared distance of the path leaves; NaN without them
    private double localTau(Context context) {
        Copies p = gatherPath(context);
        if (p.count == 0) {
            return Double.NaN;
        }
        double tau = analogFraction * pathD2Median;
        return (tau > 0) ? tau : Double.MIN_NORMAL;
    }

    // the local scale of the Laplace forms: the square root of the local tau, half
    // the median Euclidean distance of the path leaves at the default fraction,
    // though the weights use the L1 distance; NaN without them
    private double localScale(Context context) {
        return Math.sqrt(localTau(context));
    }

    // LAPLACE, GAUSS and their local forms: every copy of the point list weighed
    // by exp(-L1 / h) or exp(-d2 / h^2); the weights are taken relative to the
    // copy of least energy, which leaves the Gibbs mean as it is and keeps them
    // from underflowing; null without copies or temperature
    private TimedRangeVector pointReading(Context context, boolean laplace, boolean local) {
        int n = starWeights(context, laplace, local);
        return (n == 0) ? null : reading(star, n);
    }

    // the conductances of the query star of a point reading, into pointWeight for
    // the copies of the point list, which star then names; their number, 0
    // without copies or temperature
    private int starWeights(Context context, boolean laplace, boolean local) {
        double scale;
        if (local) {
            if (laplace) {
                scale = localScale(context);
            } else {
                double h = Math.sqrt(localTau(context));
                scale = h * h;
            }
            if (!(scale > 0)) {
                return 0;
            }
        } else {
            if (!ensureSums() || !(bandwidth > 0)) {
                return 0;
            }
            scale = laplace ? bandwidth : bandwidth * bandwidth;
        }
        Copies c = (pointList == PointList.TREES) ? gatherPath(context) : gatherAll(context);
        star = c;
        int n = c.count;
        if (n == 0) {
            return 0;
        }
        ensurePoint(n);
        double least = Double.POSITIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            double e = (laplace ? c.l1[i] : c.d2[i]) / scale;
            pointWeight[i] = e;
            least = min(least, e);
        }
        boolean factor = readOffset() > 0;
        for (int i = 0; i < n; i++) {
            double k = c.mass[i] * Math.exp(least - pointWeight[i]);
            pointWeight[i] = factor ? k * c.factor[i] : k;
        }
        return n;
    }

    // GMD1 (absolute) and GMD2 (quadratic) on the query star of LAPLACE_LOCAL,
    // with the budget of setGmdBudget, from the IMPUTE forecast of the context's
    // query; null without copies
    private TimedRangeVector gmd(Context context, boolean absolute, double centrality) {
        int n = starWeights(context, true, true);
        if (n == 0) {
            return null;
        }
        Copies c = star;
        int length = forecastHorizon * blockSize;
        double total = diffusion.load(store, c.index, pointWeight, n, blockSize, markScratch, markPerturbation);
        if (!(total > 0)) {
            return null;
        }
        float[] anchor = (gmdSteps < 0) ? null
                : forest.extrapolateWithRanges(query(context), forecastHorizon, blockSize, false, 0, centrality,
                        imputeConfig).values;
        return invert(diffusion.solve(n, length, total, absolute, anchor, gmdSteps, gmdKappa, spreadMultiplier()));
    }

    static double weightedSelect(double[] values, double[] weights, int from, int to, double target) {
        return ContinuationDiffusion.weightedSelect(values, weights, from, to, target);
    }

    static void sortPairs(double[] values, double[] weights, int from, int to) {
        ContinuationDiffusion.sortPairs(values, weights, from, to);
    }

    private void ensurePoint(int n) {
        if (pointWeight == null || pointWeight.length < n) {
            pointWeight = new double[n];
        }
        int length = forecastHorizon * blockSize;
        if (pointFirst == null || pointFirst.length != length) {
            pointFirst = new double[length];
            pointSecond = new double[length];
        }
    }

    // the Gibbs mean and spread of the continuations of the first n copies of the
    // list under pointWeight, in the input's space: the store sums them in place,
    // or, with a perturbation of the marks, they are read one by one; null
    // without weight
    private TimedRangeVector reading(Copies c, int n) {
        int length = forecastHorizon * blockSize;
        Arrays.fill(pointFirst, 0, length, 0);
        Arrays.fill(pointSecond, 0, length, 0);
        double total;
        if (markPerturbation == null) {
            total = store.weightedSums(c.index, pointWeight, n, forecastHorizon, pointFirst, pointSecond);
        } else {
            total = 0;
            for (int i = 0; i < n; i++) {
                double w = pointWeight[i];
                total += w;
                store.getContinuationInto(c.index[i], forecastHorizon, markScratch, 0);
                long first = store.getSequence(c.index[i]) + 1;
                for (int idx = 0; idx < length; idx++) {
                    double y = markScratch[idx] + markPerturbation.applyAsDouble(first + idx / blockSize);
                    pointFirst[idx] += w * y;
                    pointSecond[idx] += w * y * y;
                }
            }
        }
        if (!(total > 0)) {
            return null;
        }
        double z = spreadMultiplier();
        RangeVector answer = new RangeVector(length);
        for (int idx = 0; idx < length; idx++) {
            double mean = pointFirst[idx] / total;
            float value = (float) mean;
            double spread = Math.sqrt(max(0, pointSecond[idx] / total - mean * mean));
            answer.values[idx] = value;
            answer.upper[idx] = max(value, (float) (mean + z * spread));
            answer.lower[idx] = min(value, (float) (mean - z * spread));
        }
        return invert(answer);
    }

    // a list of stored points with their continuations, at one input and query:
    // their indices, masses summed over the trees, L1 and squared Euclidean
    // distances to the query on the shingle, and score factors
    static final class Copies {
        int[] index = new int[0];
        int[] steps;
        double[] mass;
        double[] l1;
        double[] d2;
        double[] factor;
        int count;
        long updates = -1;
        Context context;
        boolean partial;

        void ensure(int n) {
            if (index.length < n) {
                index = new int[n];
                steps = new int[n];
                mass = new double[n];
                l1 = new double[n];
                d2 = new double[n];
                factor = new double[n];
            }
        }
    }

    // the k-th smallest (from 0) of the first n values, rearranging them
    static double select(double[] a, int n, int k) {
        int lo = 0, hi = n - 1;
        while (lo < hi) {
            double pivot = a[(lo + hi) >>> 1];
            int i = lo, j = hi;
            while (i <= j) {
                while (a[i] < pivot) {
                    i++;
                }
                while (a[j] > pivot) {
                    j--;
                }
                if (i <= j) {
                    double t = a[i];
                    a[i++] = a[j];
                    a[j--] = t;
                }
            }
            if (k <= j) {
                hi = j;
            } else if (k >= i) {
                lo = i;
            } else {
                return a[k];
            }
        }
        return a[k];
    }

    // GML1 in the input's space: the trees' readings weighted by the square
    // roots of their partition functions; null without support
    private TimedRangeVector hellinger(Context context) {
        double[] row = row(query(context), localTemperature);
        if (row == null || !(rowRoot > 0)) {
            return null;
        }
        int length = forecastHorizon * blockSize;
        double z = spreadMultiplier();
        RangeVector answer = new RangeVector(length);
        for (int idx = 0; idx < length; idx++) {
            float value = (float) (rowHellinger[idx] / rowRoot);
            double spread = Math.sqrt(rowWithin[idx] + rowBetween[idx]);
            answer.values[idx] = value;
            answer.upper[idx] = max(value, (float) (value + z * spread));
            answer.lower[idx] = min(value, (float) (value - z * spread));
        }
        return invert(answer);
    }

    // the median over the nonempty energy trees of the range sum of the root box
    private double medianRootRange() {
        int n = 0;
        for (ContextTree tree : energyTrees) {
            double r = tree.rootRange();
            if (r > 0) {
                rootRanges[n++] = r;
            }
        }
        if (n == 0) {
            return 0;
        }
        Arrays.sort(rootRanges, 0, n);
        return (n % 2 == 1) ? rootRanges[n / 2] : 0.5 * (rootRanges[n / 2 - 1] + rootRanges[n / 2]);
    }

    // one tree's reading into the sums over the trees: a, b and c, b * b / a, and
    // the square root of a and b over it
    private void take(Escape one) {
        double[] treeRow = one.getRow();
        if (treeRow == null) {
            return;
        }
        int columns = treeRow.length;
        if (walkRows.length < (walkCount + 1) * columns) {
            walkRows = Arrays.copyOf(walkRows, max(2 * walkRows.length, (walkCount + 1) * columns));
        }
        System.arraycopy(treeRow, 0, walkRows, walkCount * columns, columns);
        walkCount++;
        takeRow(treeRow, 0, columns);
    }

    // one tree's row, from the given offset, into the sums of the reading
    private void takeRow(double[] treeRow, int from, int columns) {
        rowTrees++;
        for (int c = 0; c < columns; c++) {
            rowSum[c] += treeRow[from + c];
        }
        int o = from + rowOffset;
        double a = treeRow[o];
        if (a > 0) {
            double root = Math.sqrt(a);
            rowRoot += root;
            for (int idx = 0; idx < rowWithin.length; idx++) {
                double b = treeRow[o + 1 + idx];
                rowWithin[idx] += b * b / a;
                rowHellinger[idx] += b / root;
            }
        }
    }

    // the mean over the trees of the query's affinity-weighted sums, or null; read
    // tree by tree (the same walks as the forest's), so that the spread of the
    // continuations splits into its parts within and between the trees
    private double[] row(float[] query, boolean local) {
        if (!ensureSums()) {
            return null;
        }
        int length = forecastHorizon * blockSize;
        float[] point = forest.transformToShingledPoint(query);
        double h = local ? temperature(point) : bandwidth;
        lastTemperature = h;
        IVisitorFactory<Escape> factory = (h == bandwidth) ? rowFactory
                : EscapeVisitor.factory(LocalGeometryConfig.DEFAULT, sums, h);
        int block = 1 + 2 * length;
        rowOffset = readOffset();
        double[] full = new double[sums.getColumns()];
        rowSum = full;
        rowTrees = 0;
        Arrays.fill(rowWithin, 0.0); // the sum over the trees of b * b / a, for now
        Arrays.fill(rowHellinger, 0.0);
        rowRoot = 0;
        int columns = sums.getColumns();
        long updates = forest.getTotalUpdates();
        if (walkSums == sums && walkUpdates == updates && walkTemperature == h && Arrays.equals(walkPoint, point)) {
            for (int t = 0; t < walkCount; t++) {
                takeRow(walkRows, t * columns, columns);
            }
        } else {
            walkCount = 0;
            walkUpdates = -1;
            // the trees one after another, in the forest's order, each tree's row taken
            // as it is read
            IRFVisitor<Escape> visitor = factory.newReusableVisitor(point);
            if (rowView != null) {
                rowView.set(point); // a reused view keeps the last query's expanded point
            }
            for (ContextTree tree : energyTrees) {
                rowView = tree.reusableTraverse(point, visitor, rowView);
                take(visitor.getResult());
            }
            walkSums = sums;
            walkUpdates = updates;
            walkTemperature = h;
            walkPoint = point;
        }
        int read = rowTrees;
        double[] row = (rowOffset == 0 && full.length == block) ? full
                : Arrays.copyOfRange(full, rowOffset, rowOffset + block);
        if (read == 0 || !(row[0] > 0)) {
            return null;
        }
        // with A, B, C the sums over the trees of a, b, c and Q that of b * b / a:
        // within squared is (C - Q) / A, between squared is Q / A - (B / A)^2
        double total = row[0];
        rowSupport = total / read;
        for (int idx = 0; idx < length; idx++) {
            double mean = row[1 + idx] / total;
            double q = rowWithin[idx] / total;
            rowWithin[idx] = max(0, row[1 + length + idx] / total - q);
            rowBetween[idx] = max(0, q - mean * mean);
        }
        for (int c = 0; c < row.length; c++) {
            row[c] /= read;
        }
        return row;
    }

    private static double spreadMultiplier() {
        return inverseNormal(SampleSummary.DEFAULT_PERCENTILE);
    }

    // the direct probe in the input's space, with its spreads, at the local
    // temperature or the default; null without support
    private TimedRangeVector probe(Context context, boolean local) {
        RangeVector direct = probeDirect(query(context), local);
        if (direct == null) {
            lastWithin = lastBetween = null;
            lastSupport = 0;
            return null;
        }
        int length = forecastHorizon * blockSize;
        RangeVector within = new RangeVector(length);
        RangeVector between = new RangeVector(length);
        for (int idx = 0; idx < length; idx++) {
            float mean = direct.values[idx];
            within.values[idx] = between.values[idx] = mean;
            within.upper[idx] = (float) (mean + Math.sqrt(rowWithin[idx]));
            within.lower[idx] = (float) (mean - Math.sqrt(rowWithin[idx]));
            between.upper[idx] = (float) (mean + Math.sqrt(rowBetween[idx]));
            between.lower[idx] = (float) (mean - Math.sqrt(rowBetween[idx]));
        }
        lastWithin = halfWidths(invert(within).rangeVector);
        lastBetween = halfWidths(invert(between).rangeVector);
        lastSupport = rowSupport;
        return invert(direct);
    }

    private static float[] halfWidths(RangeVector ranges) {
        float[] half = new float[ranges.values.length];
        for (int idx = 0; idx < half.length; idx++) {
            half[idx] = max(0, (ranges.upper[idx] - ranges.lower[idx]) / 2);
        }
        return half;
    }

    private RangeVector probeDirect(float[] query, boolean local) {
        double[] row = row(query, local);
        if (row == null) {
            return null;
        }
        int length = forecastHorizon * blockSize;
        double z = spreadMultiplier();
        RangeVector answer = new RangeVector(length);
        for (int idx = 0; idx < length; idx++) {
            double mean = row[1 + idx] / row[0];
            double spread = Math.sqrt(max(0, row[1 + length + idx] / row[0] - mean * mean));
            answer.values[idx] = (float) mean;
            answer.upper[idx] = max(answer.values[idx], (float) (mean + z * spread));
            answer.lower[idx] = min(answer.values[idx], (float) (mean - z * spread));
        }
        return answer;
    }

    private RangeVector probeIterated(float[] query, int horizon) {
        int length = forecastHorizon * blockSize;
        double z = spreadMultiplier();
        RangeVector answer = new RangeVector(horizon * blockSize);
        for (int k = 0; k < horizon; k++) {
            double[] row = row(query, false);
            if (row == null) {
                return null;
            }
            // the next block, appended to the query for the next step
            System.arraycopy(query, blockSize, query, 0, query.length - blockSize);
            for (int j = 0; j < blockSize; j++) {
                double mean = row[1 + j] / row[0];
                double spread = Math.sqrt(max(0, row[1 + length + j] / row[0] - mean * mean));
                int idx = k * blockSize + j;
                answer.values[idx] = (float) mean;
                answer.upper[idx] = max(answer.values[idx], (float) (mean + z * spread));
                answer.lower[idx] = min(answer.values[idx], (float) (mean - z * spread));
                query[query.length - blockSize + j] = answer.values[idx];
            }
        }
        return answer;
    }

    // once per input: the forecasts it issues first are the ones its errors are
    // settled against; another context at the same input is read without
    // recording
    private TimedRangeVector corrected(Context context, double centrality) {
        long timestamp = preprocessor.getInternalTimeStamp();
        if (timestamp == correctedTimestamp && lastCorrected != null) {
            if (context == correctedContext) {
                combinedProbe = recordedProbe;
                return new TimedRangeVector(lastCorrected);
            }
            return combine(context, centrality, false);
        }
        correctedTimestamp = timestamp;
        correctedContext = context;
        lastCorrected = combine(context, centrality, true);
        return new TimedRangeVector(lastCorrected);
    }

    private TimedRangeVector combine(Context context, double centrality, boolean record) {
        TimedRangeVector impute = impute(forecastHorizon, context, centrality);
        TimedRangeVector probe = probe(context, false);
        combinedProbe = (probe != null);
        if (record) {
            recordedProbe = combinedProbe;
        }
        int length = forecastHorizon * blockSize;
        if (record) {
            lastImpute = new TimedRangeVector(impute);
            imputedAt = correctedTimestamp;
            imputedContext = context;
            imputedCentrality = centrality;
            lastProbe = (probe == null) ? null : new TimedRangeVector(probe);
            // the slot of the input time, so the actual h steps later finds it
            int slot = (int) Math.floorMod(correctedTimestamp, (long) forecastHorizon);
            pastAt[slot] = correctedTimestamp;
            System.arraycopy(impute.rangeVector.values, 0, pastImpute[slot], 0, length);
            System.arraycopy((probe == null) ? impute.rangeVector.values : probe.rangeVector.values, 0, pastProbe[slot],
                    0, length);
            issued++;
        }
        if (probe == null) {
            return impute;
        }
        TimedRangeVector answer = new TimedRangeVector(impute);
        RangeVector a = answer.rangeVector;
        RangeVector i = impute.rangeVector;
        RangeVector p = probe.rangeVector;
        for (int idx = 0; idx < length; idx++) {
            double w = imputeWeight(idx);
            a.values[idx] = (float) (w * i.values[idx] + (1 - w) * p.values[idx]);
            a.upper[idx] = max(a.values[idx], (float) (w * i.upper[idx] + (1 - w) * p.upper[idx]));
            a.lower[idx] = min(a.values[idx], (float) (w * i.lower[idx] + (1 - w) * p.lower[idx]));
        }
        return answer;
    }

    // the weight of IMPUTE in the combination of least squared error
    private double imputeWeight(int idx) {
        if (errors[idx / blockSize] < MIN_ERRORS_TO_CORRECT) {
            return 1;
        }
        double denominator = sumII[idx] + sumPP[idx] - 2 * sumIP[idx];
        if (!(denominator > 0)) {
            return 1;
        }
        return min(1, max(0, (sumPP[idx] - sumIP[idx]) / denominator));
    }

    // the errors of the forecasts issued 1 .. forecastHorizon inputs ago, at the
    // step each made for now: by input time, so forecasts issued only now and
    // then settle each lead against its own actual, and a lead with no forecast
    // issued at the right time settles nothing
    private void settle(double[] actual) {
        double factor = 1.0 - 1.0 / errorHorizon;
        for (int k = 0; k < forecastHorizon; k++) {
            long at = settledTimestamp - 1 - k;
            int slot = (int) Math.floorMod(at, (long) forecastHorizon);
            if (pastAt[slot] != at) {
                continue;
            }
            errors[k]++;
            for (int j = 0; j < blockSize; j++) {
                int idx = k * blockSize + j;
                double ei = actual[j] - pastImpute[slot][idx];
                double ep = actual[j] - pastProbe[slot][idx];
                sumII[idx] = sumII[idx] * factor + ei * ei;
                sumPP[idx] = sumPP[idx] * factor + ep * ep;
                sumIP[idx] = sumIP[idx] * factor + ei * ep;
            }
        }
    }

    // Acklam's rational approximation of the inverse of the standard normal
    // distribution function
    static double inverseNormal(double p) {
        checkArgument(p > 0 && p < 1, "a probability in (0, 1)");
        double[] a = { -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
                -3.066479806614716e+01, 2.506628277459239e+00 };
        double[] b = { -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
                -1.328068155288572e+01 };
        double[] c = { -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
                4.374664141464968e+00, 2.938163982698783e+00 };
        double[] d = { 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00 };
        double low = 0.02425;
        if (p < low) {
            double q = Math.sqrt(-2 * Math.log(p));
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                    / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        }
        if (p > 1 - low) {
            double q = Math.sqrt(-2 * Math.log(1 - p));
            return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                    / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
        }
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
                / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }
}