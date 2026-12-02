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

package org.streamingalgorithms.randomcutforest.examples.warmcuts;

import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.DoublePredicate;
import java.util.function.DoubleSupplier;
import java.util.function.Function;
import java.util.function.IntFunction;
import java.util.function.IntUnaryOperator;

import org.streamingalgorithms.randomcutforest.CommonUtils;
import org.streamingalgorithms.randomcutforest.IComponentModel;
import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.examples.plot.Board;
import org.streamingalgorithms.randomcutforest.executor.SamplerPlusTree;
import org.streamingalgorithms.randomcutforest.interpolation.EscapeVisitor;
import org.streamingalgorithms.randomcutforest.returntypes.Escape;
import org.streamingalgorithms.randomcutforest.returntypes.LocalGeometryConfig;
import org.streamingalgorithms.randomcutforest.sampler.CompactSampler;
import org.streamingalgorithms.randomcutforest.store.PointStore;
import org.streamingalgorithms.randomcutforest.tree.IBoundingBoxView;

/**
 * Anomaly readings of the same points, side by side: five readings of one
 * escape race on the forest, and others to measure them against. Wherever the
 * library has the reading, it is the library's call.
 *
 * <p>
 * The escape race (Proposition heights of the write-up). A random-cut insertion
 * of q reaches a vertex v of its path unseparated with probability s_v, and
 * separates q there with probability G_v / R_v, G_v the range the box of v
 * gains by taking q and R_v the range of the box with q: the separation of the
 * library's scoring visitor. At separation q's path to the root is a line of
 * resistances, and the walk from q reaches the root before it returns with the
 * share of q's own edge in that line:
 * <ul>
 * <li>inverse depth: edges of unit resistance, 1 / h. This is the forest's own
 * score, {@link RandomCutForest#getDynamicScore} with the default functions
 * (unseen 1 / (depth + 1)), without the normalizer of getAnomalyScore;</li>
 * <li>codisplacement: with masses counting q, the largest over the path of the
 * odds that a walk at a vertex w falls back to q before it climbs past the
 * parent of w, m(sibling of w) / m(w);</li>
 * <li>codisplacement, smoothed: each tree's (and each attachment's) largest
 * odds enter by their square root, the relative change of the minimizing field
 * at that release, and the mean over the forest is squared: (E sqrt C)^2 = E C
 * - Var(sqrt C), so trees that disagree count for less;</li>
 * <li>displacement: resistances the masses of the siblings along the path, so
 * the escape is m(B_v) / psi; m(B_v) is the displacement of Guha et al. (2016),
 * getDynamicScore with unseen (depth, mass) -&gt; mass as in
 * HyperTreeTest;</li>
 * <li>range escape: resistances the decrements of range, R(B_u) / R(root);</li>
 * <li>cut diffusion, in q's own gauge: where the insertion separates q, a walk
 * from q along the axis of each face with a gap g between q and the data box
 * reaches the plane of the root box's face beyond q, at distance rho, before
 * the data box's face with probability g / (g + rho). Its steps on that face
 * are sigma_f, the gap of q's cut box on that face (the library's gap box, the
 * void at the cut): the faces race, each leaving its segment at about sigma_f^2
 * / (g rho), so the face that decides is drawn in proportion to that rate
 * rather than to the gap's share of the range. A face whose root plane q
 * already reaches (rho = 0) decides at once, with probability one; with no void
 * at the cut on any face with a gap, the walk has no step and does not
 * escape.</li>
 * </ul>
 * The library's score functions see the depth and mass of the separating vertex
 * only, so codisplacement (the masses along the path), range escape (the box
 * ranges) and cut diffusion (the faces) are read by the library's
 * {@link EscapeVisitor}, with its extras (ALOFT's box and the diffusion paths),
 * in the same pass over the trees as the boxes below; the steps of the
 * diffusion are the forest's, so the paths are kept and the diffusion is
 * finished after the pass.
 *
 * <p>
 * The others:
 * <ul>
 * <li>TF_0 and TF_2, the transductive forests of HyperTreeTest: the expected 1
 * / (depth + 1) of q had the trees been cut with the axis chosen in proportion
 * to range^alpha, alpha = 0 (every axis with extent alike, the cut law of an
 * isolation forest) and alpha = 2, read off the stored trees (alpha = 1) by
 * importance weights, {@link RandomCutForest#getDynamicSimulatedScore}. The
 * weights multiply along the path, so away from alpha = 1 the reading is noisy:
 * on the fan, two halves of 50 trees rank the points with correlation 0.20
 * (alpha = 0) and 0.31 (alpha = 2), against 0.82 at alpha = 1, where the
 * reading is the forest's own score;</li>
 * <li>LOF: the local outlier factor of Breunig et al. (2000), Euclidean, with k
 * neighbours among the distinct points the trees store, pooled;</li>
 * <li>LOFT, LOF on the trees: the same LOF on each tree's own sample, its
 * distinct points, averaged over the trees. Both use k = 2 sqrt(psi), psi the
 * trees' sample size, or -Danomalies.lofk;</li>
 * <li>COF, the connectivity-based outlier factor of Tang et al. (2002), with
 * the same k and the same pooled points: from q, the set-based nearest path
 * adds, one at a time, the neighbour of q nearest to the set built so far; its
 * k links are averaged with weights 2(k + 1 - i) / (k(k + 1)), the early links
 * counting most, and the average is divided by the mean of the same average
 * over q's neighbours, each on its own neighbours. Where LOF's neighbourhood is
 * a ball, the path follows a chain, so a point along a thin structure is not
 * penalised for the empty space beside it;</li>
 * <li>SOD, the subspace outlier degree of Kriegel, Kröger, Schubert and Zimek
 * (2009), with the same k and pooled points: q's reference set is the k / 2
 * points that share the most of q's k nearest neighbours (ties to the nearer);
 * the relevant axes are those on which the reference set's variance is below
 * 0.8 of its mean variance per axis; SOD is the Euclidean distance from q to
 * the reference set's mean over the relevant axes, over their number, and zero
 * with none. Axis-parallel like ALOFT, but two-sided per axis and by variance,
 * where ALOFT is one-sided per face and by extent;</li>
 * <li>the Nystrom residual and the Kriging variance, read by the caller on the
 * forest kernel of its reference points (WarmCuts: the forest affinity of the
 * last frame's reference points, which is the forest the points are read
 * against): the share of q's feature, in the kernel's feature space, that the
 * spectral start's few vectors leave unexplained, the reconstruction error of
 * kernel principal components; and the squared distance from q's feature to the
 * span of all the reference points' features, the variance of q's value under
 * simple Kriging with the forest affinity as the covariance. Both are zero
 * where the reference points explain q and one where no tree puts q near any of
 * them;</li>
 * <li>ALOFT, an anisotropic LOF on the trees: in each tree, q's neighbourhood
 * is one vertex of its path, by -Danomalies.box. With "mass", the default, it
 * is the first vertex from the leaf that holds the dial's mass of points
 * (K_NEIGHBOURS without a dial). With "passage", it is the vertex of the
 * library's passage box, chosen by the rule of AnisotropicLocalVisitor (the
 * stop is the first vertex above the leaf whose own cut probability is at most
 * the stop probability of LocalGeometryConfig.DEFAULT; from there down, the
 * deepest vertex q reaches unseparated with probability at least 1 - the
 * passage quantile, or the first vertex from the leaf holding the cap mass if
 * that is lower). Either way the box without q is the vertex's box or, when q
 * is a stored point, the boxes of the rest of the vertex, the library's shadow
 * box. On each axis, the extent with q and the extent without q are each
 * averaged over the trees first; their ratio, mean with q over mean without, is
 * measured axis by axis, each in its own units, and ALOFT is the mean over the
 * axes of the logs of the ratios, the log of their geometric mean, so that the
 * stretch reads on its own scale rather than as a small excess over one. It is
 * zero when q lies inside the box in every tree. An axis with no extent in any
 * tree's box counts zero if q adds none there, and makes the reading infinite
 * if q does; the printout counts such points. Per tree, the log of the ratio of
 * the volumes is the Kullback-Leibler divergence between the uniform laws on
 * the box without q and with q, and it splits over the faces q lies beyond; the
 * face diagnostics read it so.</li>
 * </ul>
 * Points are read against the forest as it stands before their frame is
 * inserted, so all the readings see one forest and one stored sample. A point
 * is flagged when its score at that moment crosses the threshold. None of these
 * readings is timed: they are examples, not the library.
 */
final class AnomalyComparison {

    /**
     * The mass of ALOFT's box when that box is chosen by mass: -Danomalies.k, 20 by
     * default.
     */
    static final int K_NEIGHBOURS = Integer.getInteger("anomalies.k", 20);

    /** LOF's and LOFT's k: -Danomalies.lofk, by default 2 sqrt(psi). */
    static int lofK(RandomCutForest forest) {
        return Integer.getInteger("anomalies.lofk", (int) Math.round(2 * Math.sqrt(forest.getSampleSize())));
    }

    /** ALOFT's box: -Danomalies.box, "mass" (the default) or "passage". */
    static final boolean PASSAGE_BOX = "passage".equals(System.getProperty("anomalies.box", "mass"));

    static final String[] NAMES = { "inverse depth E[1/h]", "codisplacement", "codisplacement, smoothed",
            "displacement E[m]", "range escape", "cut diffusion", "TF_0 (L_0 transductive)", "TF_2 (L_2 transductive)",
            "LOF (pooled)", "LOFT (per tree)", "ALOFT", "COF (pooled)", "SOD (pooled)", "Nystrom residual (start)",
            "Kriging variance" };
    static final String[] TAGS = { "depth", "codisp", "codis~", "disp", "range", "diffus", "TF0", "TF2", "LOF", "LOFT",
            "ALOFT", "COF", "SOD", "NysRes", "Krig" };
    static final int DEPTH = 0, CODISPLACEMENT = 1, SMOOTHED_CODISPLACEMENT = 2, DISPLACEMENT = 3, RANGE_ESCAPE = 4,
            DIFFUSION = 5;
    static final int TF_0 = 6, TF_2 = 7, LOF = 8, LOFT = 9, ALOFT = 10, COF = 11, SOD = 12, NYSTROM_RESIDUAL = 13,
            KRIGING = 14;
    /**
     * -Danomalies.classical=true adds the classical baselines LOF, LOFT, COF and
     * SOD. Off by default: they need exact k-nearest-neighbour tables of every
     * stored point and of every tree's sample, rebuilt each frame by brute force,
     * which costs more than every forest reading together. The forest's own
     * readings, ALOFT included, do not use them.
     */
    static final boolean CLASSICAL = Boolean.parseBoolean(System.getProperty("anomalies.classical", "false"));

    /**
     * The readings in the rank-correlation matrix: the forest's own first, then the
     * classical LOF, LOFT, COF and SOD as the last rows and columns, which show a
     * dash unless -Danomalies.classical=true. TF_0 and TF_2, which simulate other
     * cut laws on the maintained trees, are reported by their means and AUCs only.
     */
    static final int[] MATRIX = { DEPTH, CODISPLACEMENT, SMOOTHED_CODISPLACEMENT, DISPLACEMENT, RANGE_ESCAPE, DIFFUSION,
            ALOFT, NYSTROM_RESIDUAL, KRIGING, LOF, LOFT, COF, SOD };

    /** Whether reading c is computed and reported. */
    static boolean shown(int c) {
        return CLASSICAL || (c != LOF && c != LOFT && c != COF && c != SOD);
    }

    private int lofK; // as last read, for the printout

    final List<double[]> flagged = new ArrayList<>(), others = new ArrayList<>();
    // per point read, the log of its passage box's mass, averaged over the trees
    final List<Double> passageFlagged = new ArrayList<>(), passageOthers = new ArrayList<>();
    private double boxMassLow = Double.POSITIVE_INFINITY, boxMassHigh = 0; // the masses ALOFT was read at
    // per point read with a truth, the face diagnostics: see faceRow
    final List<double[]> faceRows = new ArrayList<>();

    /** The readings of one frame, also added to the running totals. */
    static final class Frame {
        final List<double[]> flagged = new ArrayList<>(), others = new ArrayList<>();
    }

    /**
     * Reads every stride-th point of the coming frame against the forest and its
     * stored points as they stand; flag decides from the score. ALOFT is read on
     * the box of boxMass points, the dial's; K_NEIGHBOURS if not positive.
     */
    Frame read(RandomCutForest forest, PointStore store, float[][] frame, int stride, DoublePredicate flag,
            double boxMass) {
        return read(forest, store, frame, stride, flag, boxMass, null);
    }

    /**
     * As above; truth, if given, maps a point of the frame to {the blade's long
     * axis in the frame as a unit vector (x, y), the point's z along the blade, its
     * z across it}, for the face diagnostics.
     */
    Frame read(RandomCutForest forest, PointStore store, float[][] frame, int stride, DoublePredicate flag,
            double boxMass, IntFunction<double[]> truth) {
        return read(forest, store, frame, stride, flag, boxMass, truth, null);
    }

    /**
     * Readings computed by the caller, per point read: for the points given, one
     * array per reading, the Nystrom residual and then the Kriging variance; or
     * null when the caller cannot read them this frame, which then is not read.
     */
    interface External {
        double[][] read(float[][] points);
    }

    /** As above, with the caller's readings; without them those two are NaN. */
    Frame read(RandomCutForest forest, PointStore store, float[][] frame, int stride, DoublePredicate flag,
            double boxMass, IntFunction<double[]> truth, External external) {
        double aloftMass = (boxMass > 0) ? boxMass : K_NEIGHBOURS;
        Frame out = new Frame();
        if (!forest.isOutputReady()) {
            return out;
        }
        float[][] points = new float[(frame.length + stride - 1) / stride][];
        for (int i = 0, r = 0; i < frame.length; i += stride, r++) {
            points[r] = frame[i];
        }
        double[][] outside = null;
        if (external != null) {
            outside = external.read(points);
            if (outside == null) {
                return out;
            }
        }
        // one batch walk of the forest, each tree for every point read: the paths
        // are kept, since the steps of the diffusion are the forest's
        List<Escape> batch = forest.traverseForest(points, EscapeVisitor.factory(LocalGeometryConfig.DEFAULT, null, 0,
                new EscapeVisitor.Extras(aloftMass, PASSAGE_BOX, 0, true)), Escape::merge, e -> e);
        lofK = lofK(forest);
        // the classical references are pure functions of the stored points: build
        // the pooled one beside the per-tree ones, and score every point read in
        // parallel, each score computed as in the serial loop
        int reads = (frame.length + stride - 1) / stride;
        double[][] classical = new double[reads][];
        if (!CLASSICAL) {
            Arrays.fill(classical, new double[] { Double.NaN, Double.NaN, Double.NaN, Double.NaN });
        } else {
            java.util.concurrent.CompletableFuture<Reference> pooledFuture = java.util.concurrent.CompletableFuture
                    .supplyAsync(() -> Reference.pooled(store, lofK));
            List<Reference> perTree = Reference.perTree(forest, store, lofK);
            Reference reference = pooledFuture.join();
            java.util.stream.IntStream.range(0, reads).parallel().forEach(r -> {
                float[] q = frame[r * stride];
                double lofSum = 0;
                for (Reference tree : perTree) {
                    lofSum += tree.lof(q);
                }
                classical[r] = new double[] { reference.lof(q), lofSum / perTree.size(), reference.cof(q),
                        reference.sod(q) };
            });
        }
        for (int i = 0; i < frame.length; i += stride) {
            float[] q = frame[i];
            double[] row = new double[NAMES.length];
            row[DEPTH] = forest.getDynamicScore(q, 0, CommonUtils::defaultScoreSeenFunction,
                    CommonUtils::defaultScoreUnseenFunction, CommonUtils::defaultDampFunction);
            row[DISPLACEMENT] = forest.getDynamicScore(q, 0, (depth, mass) -> 1.0, (depth, mass) -> mass,
                    (leaf, tree) -> 1.0);
            double[] escape = escapes(batch.get(i / stride), q.length);
            row[CODISPLACEMENT] = escape[0];
            double root = escape[faceBase(q.length) + 4 * q.length + 1];
            row[SMOOTHED_CODISPLACEMENT] = root * root;
            row[RANGE_ESCAPE] = escape[1];
            row[DIFFUSION] = escape[2];
            row[ALOFT] = aloft(escape, q.length);
            row[TF_0] = transductive(forest, q, 0);
            row[TF_2] = transductive(forest, q, 2);
            double[] c = classical[i / stride];
            row[LOF] = c[0];
            row[LOFT] = c[1];
            row[COF] = c[2];
            row[SOD] = c[3];
            row[NYSTROM_RESIDUAL] = (outside == null) ? Double.NaN : outside[0][i / stride];
            row[KRIGING] = (outside == null) ? Double.NaN : outside[1][i / stride];
            boolean isFlagged = flag.test(forest.getAnomalyScore(q));
            (isFlagged ? out.flagged : out.others).add(row);
            (isFlagged ? passageFlagged : passageOthers).add(escape[EXTENTS + 2 * q.length]);
            if (truth != null && q.length >= 2) {
                faceRows.add(faceRow(escape, q.length, isFlagged, row[ALOFT], truth.apply(i)));
            }
        }
        boxMassLow = Math.min(boxMassLow, aloftMass);
        boxMassHigh = Math.max(boxMassHigh, aloftMass);
        flagged.addAll(out.flagged);
        others.addAll(out.others);
        return out;
    }

    // ------------------------------------------------------------------
    // the transductive forests
    // ------------------------------------------------------------------

    /** The axis weights of the L_alpha separation of HyperTreeTest. */
    static Function<IBoundingBoxView, double[]> lAlpha(double alpha) {
        return box -> {
            double[] w = new double[box.getDimensions()];
            for (int j = 0; j < w.length; j++) {
                double range = box.getMaxValue(j) - box.getMinValue(j);
                if (range > 0) {
                    w[j] = (alpha == 0) ? 1.0 : Math.pow(range, alpha);
                }
            }
            return w;
        };
    }

    static double transductive(RandomCutForest forest, float[] q, double alpha) {
        return forest.getDynamicSimulatedScore(q, CommonUtils::defaultScoreSeenFunction,
                CommonUtils::defaultScoreUnseenFunction, CommonUtils::defaultDampFunction, lAlpha(alpha));
    }

    // ------------------------------------------------------------------
    // the escape race
    // ------------------------------------------------------------------

    /**
     * What the library's score functions cannot give, averaged over the trees, from
     * one pass of {@link EscapeVisitor}: codisplacement, range escape, cut
     * diffusion (with steps, per face, the mean gap of q's cut box over the trees:
     * the void at the cut), from EXTENTS on, per axis, the extent of ALOFT's box
     * without q and then with q, then the log of the passage box's mass, and from
     * faceBase(d) the face readings.
     */
    static double[] escapes(Escape e, int d) {
        int faces = faceBase(d);
        double[] out = new double[faces + 4 * d + 2];
        out[0] = e.getCodisplacement();
        out[1] = e.getRangeEscape();
        out[2] = e.getGaugedDiffusion();
        for (int j = 0; j < d; j++) {
            out[EXTENTS + j] = e.getAloftWidthWithout(j);
            out[EXTENTS + d + j] = e.getAloftWidthWith(j);
        }
        out[EXTENTS + 2 * d] = Math.log(e.getPassageMass());
        for (int f = 0; f < 2 * d; f++) {
            out[faces + f] = e.getFaceTerm(f);
            out[faces + 2 * d + f] = e.getFaceGap(f);
        }
        out[faces + 4 * d] = e.getAloftInfiniteShare();
        out[faces + 4 * d + 1] = Math.sqrt(e.getSmoothedCodisplacement());
        return out;
    }

    /** Where the per-axis extents of ALOFT's box start in the escape readings. */
    static final int EXTENTS = 3;

    /**
     * Where the face readings of ALOFT's box start, after the extents and the log
     * passage mass: 2d face terms, then the 2d gaps (above q's box on each axis,
     * then below), then the share of trees with an infinite term, then the mean
     * over trees of the root codisplacement. Each tree's face term is the log of
     * its axis ratio, on the face q lies beyond; over the trees they are means, so
     * their sum over the faces, over d, is the mean over trees of each tree's
     * ALOFT.
     */
    static int faceBase(int d) {
        return EXTENTS + 2 * d + 1;
    }

    /**
     * ALOFT from the extents averaged over the trees: on each axis the ratio of the
     * mean extent with q to the mean extent without q, and the mean of the logs of
     * the ratios. An axis with no extent in any tree counts a ratio of one if q
     * adds none, and makes ALOFT infinite if q does.
     */
    static double aloft(double[] escape, int d) {
        double logRatio = 0;
        for (int j = 0; j < d; j++) {
            double without = escape[EXTENTS + j], with = escape[EXTENTS + d + j];
            if (without > 0) {
                logRatio += Math.log(with / without);
            } else if (with > 0) {
                return Double.POSITIVE_INFINITY;
            }
        }
        return logRatio / d;
    }

    // ------------------------------------------------------------------
    // the stored points as a reference for LOF: pooled, or each tree's own
    // ------------------------------------------------------------------

    static final class Reference {
        final double[][] p;
        final double[] kDistance, density;
        /** Per point, COF's average chaining distance over its own neighbours. */
        final double[] chaining;
        final int[][] neighbours;
        final int k;

        /** All the distinct points the trees store. */
        static Reference pooled(PointStore store, int k) {
            int[] counts = store.getRefCount();
            List<double[]> pts = new ArrayList<>();
            for (int i = 0; i < counts.length; i++) {
                if (counts[i] > 0) {
                    pts.add(toDouble(store.getNumericVector(i)));
                }
            }
            return new Reference(pts, k);
        }

        /**
         * Each tree's own sample, its distinct points; trees with fewer than two left
         * out.
         */
        static List<Reference> perTree(RandomCutForest forest, PointStore store, int k) {
            List<List<double[]>> samples = new ArrayList<>();
            for (IComponentModel<?, ?> component : forest.getComponents()) {
                CompactSampler sampler = (CompactSampler) ((SamplerPlusTree<?, ?>) component).getSampler();
                int[] index = sampler.getPointIndexArray();
                Set<Integer> distinct = new LinkedHashSet<>();
                for (int i = 0; i < sampler.size(); i++) {
                    distinct.add(index[i]);
                }
                if (distinct.size() < 2) {
                    continue;
                }
                List<double[]> pts = new ArrayList<>();
                for (int i : distinct) {
                    pts.add(toDouble(store.getNumericVector(i)));
                }
                samples.add(pts);
            }
            // the trees' references are independent; build them in parallel, in order
            return samples.parallelStream().map(pts -> new Reference(pts, k)).toList();
        }

        Reference(List<double[]> pts, int k) {
            this.k = k;
            p = pts.toArray(new double[0][]);
            int n = p.length;
            kDistance = new double[n];
            neighbours = new int[n][];
            for (int a = 0; a < n; a++) {
                neighbours[a] = nearest(p[a], a);
                kDistance[a] = distance(p[a], p[neighbours[a][neighbours[a].length - 1]]);
            }
            density = new double[n];
            chaining = new double[n];
            for (int a = 0; a < n; a++) {
                density[a] = reachDensity(p[a], neighbours[a]);
                chaining[a] = chaining(p[a], neighbours[a]);
            }
        }

        /** SOD's variance threshold, as a share of the mean variance per axis. */
        static final double SOD_ALPHA = 0.8;

        /**
         * SOD: the reference set is the k / 2 points sharing the most of q's k nearest
         * neighbours, the nearer first on a tie; the relevant axes are those where its
         * variance is below SOD_ALPHA of its mean variance per axis; the score is the
         * distance from q to its mean over those axes, over their number.
         */
        double sod(float[] q) {
            double[] x = toDouble(q);
            int n = p.length, d = x.length, l = Math.max(2, Math.min(k / 2, n));
            boolean[] near = new boolean[n];
            for (int o : nearest(x, -1)) {
                near[o] = true;
            }
            // only points sharing a neighbour, and q's own neighbours, can be among
            // the first l unless fewer than l of them exist
            int[] shared = new int[n];
            double[] dist = new double[n];
            List<Integer> candidates = new ArrayList<>();
            for (int o = 0; o < n; o++) {
                for (int u : neighbours[o]) {
                    shared[o] += near[u] ? 1 : 0;
                }
                if (shared[o] > 0 || near[o]) {
                    candidates.add(o);
                    dist[o] = distance(x, p[o]);
                }
            }
            if (candidates.size() < l) {
                candidates.clear();
                for (int o = 0; o < n; o++) {
                    candidates.add(o);
                    dist[o] = distance(x, p[o]);
                }
            }
            Integer[] order = candidates.toArray(new Integer[0]);
            Arrays.sort(order, (a, b) -> (shared[a] != shared[b]) ? Integer.compare(shared[b], shared[a])
                    : Double.compare(dist[a], dist[b]));
            double[] mean = new double[d], variance = new double[d];
            for (int r = 0; r < l; r++) {
                for (int j = 0; j < d; j++) {
                    mean[j] += p[order[r]][j] / l;
                }
            }
            double total = 0;
            for (int r = 0; r < l; r++) {
                for (int j = 0; j < d; j++) {
                    double t = p[order[r]][j] - mean[j];
                    variance[j] += t * t / l;
                }
            }
            for (int j = 0; j < d; j++) {
                total += variance[j];
            }
            double square = 0;
            int relevant = 0;
            for (int j = 0; j < d; j++) {
                if (variance[j] < SOD_ALPHA * total / d) {
                    relevant++;
                    square += (x[j] - mean[j]) * (x[j] - mean[j]);
                }
            }
            return (relevant == 0) ? 0.0 : Math.sqrt(square) / relevant;
        }

        /**
         * COF: q's average chaining distance over the mean of its neighbours' own. One
         * when they match; infinite when q's is positive and theirs all zero.
         */
        double cof(float[] q) {
            double[] x = toDouble(q);
            int[] near = nearest(x, -1);
            double own = chaining(x, near), mean = 0;
            for (int o : near) {
                mean += chaining[o];
            }
            mean /= near.length;
            return (mean > 0) ? own / mean : (own > 0) ? Double.POSITIVE_INFINITY : 1.0;
        }

        /**
         * The average chaining distance of x over the points near: the set-based
         * nearest path from x adds, at step i, the point nearest to the set so far, at
         * the cost of that distance; the r costs are averaged with weights 2(r + 1 - i)
         * / (r(r + 1)), which sum to one. Prim's order, restricted to x and its
         * neighbours.
         */
        private double chaining(double[] x, int[] near) {
            int r = near.length;
            double[] toSet = new double[r];
            boolean[] added = new boolean[r];
            for (int i = 0; i < r; i++) {
                toSet[i] = distance(x, p[near[i]]);
            }
            double sum = 0;
            for (int step = 1; step <= r; step++) {
                int next = -1;
                for (int i = 0; i < r; i++) {
                    if (!added[i] && (next < 0 || toSet[i] < toSet[next])) {
                        next = i;
                    }
                }
                added[next] = true;
                sum += 2.0 * (r + 1 - step) / (r * (r + 1.0)) * toSet[next];
                for (int i = 0; i < r; i++) {
                    if (!added[i]) {
                        toSet[i] = Math.min(toSet[i], distance(p[near[next]], p[near[i]]));
                    }
                }
            }
            return sum;
        }

        double lof(float[] q) {
            double[] x = toDouble(q);
            int[] near = nearest(x, -1);
            double own = reachDensity(x, near), ratio = 0;
            for (int o : near) {
                ratio += density[o];
            }
            return ratio / (near.length * own);
        }

        private double reachDensity(double[] x, int[] near) {
            double sum = 0;
            for (int o : near) {
                sum += Math.max(kDistance[o], distance(x, p[o]));
            }
            return near.length / sum;
        }

        /**
         * The k nearest points of x, nearest first, skipping index self. A bounded
         * max-heap on primitive arrays, with the sift rules of java.util.PriorityQueue,
         * so that ties resolve exactly as a PriorityQueue with the same comparator
         * would; then a stable sort of the k survivors by distance.
         */
        private int[] nearest(double[] x, int self) {
            double[] hd = new double[k];
            int[] hi = new int[k];
            int size = 0;
            for (int i = 0; i < p.length; i++) {
                if (i == self) {
                    continue;
                }
                double dist = squaredDistance(x, p[i]); // ranks as the distance does
                if (size < k) {
                    // siftUp: stop when the parent is at least as far
                    int c = size++;
                    while (c > 0) {
                        int parent = (c - 1) >>> 1;
                        if (hd[parent] >= dist) {
                            break;
                        }
                        hd[c] = hd[parent];
                        hi[c] = hi[parent];
                        c = parent;
                    }
                    hd[c] = dist;
                    hi[c] = i;
                } else if (dist < hd[0]) {
                    // poll: move the last element to the root and sift it down
                    double ld = hd[size - 1];
                    int li = hi[size - 1];
                    int n = size - 1;
                    int c = 0, half = n >>> 1;
                    while (c < half) {
                        int child = 2 * c + 1, right = child + 1;
                        if (right < n && hd[right] > hd[child]) {
                            child = right;
                        }
                        if (hd[child] <= ld) {
                            break;
                        }
                        hd[c] = hd[child];
                        hi[c] = hi[child];
                        c = child;
                    }
                    if (n > 0) {
                        hd[c] = ld;
                        hi[c] = li;
                    }
                    // add: append at the end and sift up
                    c = n;
                    while (c > 0) {
                        int parent = (c - 1) >>> 1;
                        if (hd[parent] >= dist) {
                            break;
                        }
                        hd[c] = hd[parent];
                        hi[c] = hi[parent];
                        c = parent;
                    }
                    hd[c] = dist;
                    hi[c] = i;
                }
            }
            // stable insertion sort by distance, as Arrays.sort on objects is stable
            for (int a = 1; a < size; a++) {
                double d = hd[a];
                int idx = hi[a], b = a - 1;
                while (b >= 0 && hd[b] > d) {
                    hd[b + 1] = hd[b];
                    hi[b + 1] = hi[b];
                    b--;
                }
                hd[b + 1] = d;
                hi[b + 1] = idx;
            }
            return (size == k) ? hi : Arrays.copyOf(hi, size);
        }

        private static double[] toDouble(float[] q) {
            double[] x = new double[q.length];
            for (int j = 0; j < q.length; j++) {
                x[j] = q[j];
            }
            return x;
        }

        private static double squaredDistance(double[] a, double[] b) {
            double s = 0;
            for (int j = 0; j < a.length; j++) {
                double t = a[j] - b[j];
                s += t * t;
            }
            return s;
        }

        private static double distance(double[] a, double[] b) {
            double s = 0;
            for (int j = 0; j < a.length; j++) {
                s += (a[j] - b[j]) * (a[j] - b[j]);
            }
            return Math.sqrt(s);
        }
    }

    // ------------------------------------------------------------------
    // summaries
    // ------------------------------------------------------------------

    static double mean(List<double[]> rows, int c) {
        double sum = 0;
        int n = 0;
        for (double[] r : rows) {
            if (Double.isFinite(r[c])) {
                sum += r[c];
                n++;
            }
        }
        return (n > 0) ? sum / n : Double.NaN;
    }

    /** The q-quantile of the masses whose logs are listed. */
    static double quantileMass(List<Double> logMass, double q) {
        if (logMass.isEmpty()) {
            return Double.NaN;
        }
        double[] v = logMass.stream().mapToDouble(Double::doubleValue).sorted().toArray();
        return Math.exp(v[(int) Math.min(v.length - 1, Math.floor(q * v.length))]);
    }

    static long countInfinite(List<double[]> rows, int c) {
        return rows.stream().filter(r -> Double.isInfinite(r[c])).count();
    }

    /** Average ranks, ties shared; NaN ranks lowest. */
    static double[] ranks(double[] v) {
        double[] w = new double[v.length];
        for (int i = 0; i < v.length; i++) {
            w[i] = Double.isNaN(v[i]) ? Double.NEGATIVE_INFINITY : v[i];
        }
        double[] sorted = w.clone();
        Arrays.sort(sorted);
        double[] rank = new double[w.length];
        for (int i = 0; i < w.length; i++) {
            int lo = lowerBound(sorted, w[i]), hi = upperBound(sorted, w[i]) - 1;
            rank[i] = 0.5 * (lo + hi) + 1;
        }
        return rank;
    }

    private static int lowerBound(double[] a, double x) {
        int lo = 0, hi = a.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (a[mid] < x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    private static int upperBound(double[] a, double x) {
        int lo = 0, hi = a.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (a[mid] <= x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    /** Ranks of every reading over the flagged and then the other points. */
    double[][] rankAll() {
        int nf = flagged.size(), n = nf + others.size();
        double[][] rank = new double[NAMES.length][];
        for (int c = 0; c < NAMES.length; c++) {
            double[] v = new double[n];
            for (int i = 0; i < n; i++) {
                v[i] = (i < nf ? flagged.get(i) : others.get(i - nf))[c];
            }
            rank[c] = ranks(v);
        }
        return rank;
    }

    static double[][] spearman(double[][] rank) {
        int k = rank.length, n = rank[0].length;
        double[][] out = new double[k][k];
        double mid = (n + 1) / 2.0;
        for (int a = 0; a < k; a++) {
            out[a][a] = 1;
            for (int b = a + 1; b < k; b++) {
                double sab = 0, saa = 0, sbb = 0;
                for (int i = 0; i < n; i++) {
                    double x = rank[a][i] - mid, y = rank[b][i] - mid;
                    sab += x * y;
                    saa += x * x;
                    sbb += y * y;
                }
                out[a][b] = out[b][a] = sab / Math.sqrt(saa * sbb);
            }
        }
        return out;
    }

    double[] auc(double[][] rank) {
        int nf = flagged.size(), no = others.size();
        double[] out = new double[rank.length];
        for (int c = 0; c < rank.length; c++) {
            double sum = 0;
            for (int i = 0; i < nf; i++) {
                sum += rank[c][i];
            }
            out[c] = (sum - nf * (nf + 1) / 2.0) / ((double) nf * no);
        }
        return out;
    }

    boolean ready() {
        return !flagged.isEmpty() && !others.isEmpty();
    }

    // ------------------------------------------------------------------
    // the face vector of ALOFT: which faces carry the stretch
    // ------------------------------------------------------------------

    static final int F_FLAG = 0, F_ALONG = 1, F_ACROSS = 2, F_COS_TREES = 3, F_COS_AVERAGED = 4, F_COS_GAPS = 5,
            F_FACES = 6, F_ALOFT_TREES = 7, F_ALOFT = 8, F_PLANE = 9;

    /**
     * One point's face readings. Two face vectors, both summing over the faces to d
     * times an ALOFT: "trees", the mean over trees of each tree's face terms, exact
     * in each tree since q lies beyond at most one face of an axis, whose sum over
     * d is the log of the geometric mean over trees and axes of the trees' ratios;
     * and "averaged", the axis terms of ALOFT itself, of extents averaged over the
     * trees, split between an axis' two faces in proportion to their mean gaps.
     * Each is read as a direction in the plane, a max face pointing up its axis and
     * a min face down, and compared with the blade's long axis; the gaps
     * themselves, in lengths, give a third direction. The effective number of faces
     * of the trees' vector, exp of the entropy of its shares, says how many faces
     * carry the stretch. A point with an infinite tree term has an infinite trees
     * ALOFT and no direction.
     */
    static double[] faceRow(double[] escape, int d, boolean flagged, double aloft, double[] truth) {
        int faces = faceBase(d);
        double[] trees = Arrays.copyOfRange(escape, faces, faces + 2 * d);
        double[] gaps = Arrays.copyOfRange(escape, faces + 2 * d, faces + 4 * d);
        double[] averaged = new double[2 * d];
        for (int j = 0; j < d; j++) {
            double without = escape[EXTENTS + j], with = escape[EXTENTS + d + j];
            double up = gaps[j], down = gaps[d + j];
            if (without > 0 && with > without && up + down > 0) {
                double t = Math.log(with / without);
                averaged[j] = t * up / (up + down);
                averaged[d + j] = t * down / (up + down);
            }
        }
        boolean infinite = escape[faces + 4 * d] > 0;
        double[] r = new double[F_PLANE + 1];
        r[F_FLAG] = flagged ? 1 : 0;
        r[F_ALONG] = Math.abs(truth[2]);
        r[F_ACROSS] = Math.abs(truth[3]);
        r[F_COS_TREES] = infinite ? Double.NaN : alignment(trees, d, truth);
        r[F_COS_AVERAGED] = alignment(averaged, d, truth);
        r[F_COS_GAPS] = alignment(gaps, d, truth);
        r[F_FACES] = infinite ? Double.NaN : effectiveFaces(trees);
        r[F_ALOFT_TREES] = infinite ? Double.POSITIVE_INFINITY : sum(trees) / d;
        r[F_ALOFT] = aloft;
        double total = sum(trees);
        r[F_PLANE] = (!infinite && total > 0) ? (trees[0] + trees[1] + trees[d] + trees[d + 1]) / total : Double.NaN;
        return r;
    }

    /**
     * |cos| between a face vector, in the plane of the first two axes, and the
     * blade's long axis.
     */
    static double alignment(double[] a, int d, double[] truth) {
        double vx = a[0] - a[d], vy = a[1] - a[d + 1];
        double n = Math.hypot(vx, vy);
        return (n > 0) ? Math.abs(vx * truth[0] + vy * truth[1]) / n : Double.NaN;
    }

    /**
     * exp of the entropy of the shares of a nonnegative vector; NaN when it is
     * zero.
     */
    static double effectiveFaces(double[] a) {
        double total = sum(a);
        if (!(total > 0)) {
            return Double.NaN;
        }
        double h = 0;
        for (double v : a) {
            if (v > 0) {
                double p = v / total;
                h -= p * Math.log(p);
            }
        }
        return Math.exp(h);
    }

    private static double sum(double[] a) {
        double s = 0;
        for (double v : a) {
            s += v;
        }
        return s;
    }

    /**
     * Spearman's rank correlation of two equal-length samples, with mean ranks for
     * ties.
     */
    static double rankCorrelation(double[] x, double[] y) {
        double[] rx = midRanks(x), ry = midRanks(y);
        double mx = 0, my = 0;
        for (int i = 0; i < rx.length; i++) {
            mx += rx[i];
            my += ry[i];
        }
        mx /= rx.length;
        my /= ry.length;
        double sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < rx.length; i++) {
            sxy += (rx[i] - mx) * (ry[i] - my);
            sxx += (rx[i] - mx) * (rx[i] - mx);
            syy += (ry[i] - my) * (ry[i] - my);
        }
        return (sxx > 0 && syy > 0) ? sxy / Math.sqrt(sxx * syy) : Double.NaN;
    }

    private static double[] midRanks(double[] v) {
        Integer[] order = new Integer[v.length];
        for (int i = 0; i < v.length; i++) {
            order[i] = i;
        }
        Arrays.sort(order, (a, b) -> Double.compare(v[a], v[b]));
        double[] r = new double[v.length];
        for (int i = 0; i < v.length;) {
            int j = i;
            while (j + 1 < v.length && v[order[j + 1]] == v[order[i]]) {
                j++;
            }
            for (int k = i; k <= j; k++) {
                r[order[k]] = 0.5 * (i + j);
            }
            i = j + 1;
        }
        return r;
    }

    /** Mann-Whitney AUC of a reading for the flagged rows against the others. */
    static double faceAuc(List<double[]> rows, int column) {
        double[] v = new double[rows.size()];
        for (int i = 0; i < v.length; i++) {
            v[i] = rows.get(i)[column];
        }
        double[] r = midRanks(v);
        double sum = 0;
        long nf = 0;
        for (int i = 0; i < v.length; i++) {
            if (rows.get(i)[F_FLAG] > 0) {
                sum += r[i];
                nf++;
            }
        }
        long no = v.length - nf;
        return (nf > 0 && no > 0) ? (sum - nf * (nf - 1) / 2.0) / ((double) nf * no) : Double.NaN;
    }

    /**
     * The face diagnostics: the two ALOFTs, and the face vector's direction by
     * where the point lies.
     */
    void printFaces() {
        if (faceRows.isEmpty()) {
            return;
        }
        List<double[]> finite = new ArrayList<>();
        for (double[] r : faceRows) {
            if (Double.isFinite(r[F_ALOFT_TREES]) && Double.isFinite(r[F_ALOFT])) {
                finite.add(r);
            }
        }
        double[] a = new double[finite.size()], b = new double[finite.size()];
        for (int i = 0; i < a.length; i++) {
            a[i] = finite.get(i)[F_ALOFT];
            b[i] = finite.get(i)[F_ALOFT_TREES];
        }
        System.out.printf("ALOFT's face vector, %d points read (%d with an infinite term, left out):%n",
                faceRows.size(), faceRows.size() - finite.size());
        System.out.printf(
                "  ALOFT over the trees (log of the geometric mean of the trees' ratios): rank correlation"
                        + " %.3f with ALOFT; AUC %.3f against ALOFT's %.3f%n",
                rankCorrelation(a, b), faceAuc(finite, F_ALOFT_TREES), faceAuc(finite, F_ALOFT));
        System.out
                .println("  |cos| of the face vector with the blade's long axis, by where the point lies (|z| > 1.5):");
        System.out.println("    points   where        n    trees  averaged    gaps   faces  on x, y");
        String[] where = { "tip only", "edge only", "both", "inside" };
        for (int flag = 1; flag >= 0; flag--) {
            for (int w = 0; w < 4; w++) {
                double n = 0, cosTrees = 0, nTrees = 0, cosAveraged = 0, nAveraged = 0, cosGaps = 0, nGaps = 0;
                double faces = 0, nFaces = 0, plane = 0, nPlane = 0;
                for (double[] r : faceRows) {
                    boolean tip = r[F_ALONG] > 1.5, edge = r[F_ACROSS] > 1.5;
                    int cls = (tip && !edge) ? 0 : (edge && !tip) ? 1 : (tip) ? 2 : 3;
                    if (r[F_FLAG] != flag || cls != w) {
                        continue;
                    }
                    n++;
                    if (!Double.isNaN(r[F_COS_TREES])) {
                        cosTrees += r[F_COS_TREES];
                        nTrees++;
                    }
                    if (!Double.isNaN(r[F_COS_AVERAGED])) {
                        cosAveraged += r[F_COS_AVERAGED];
                        nAveraged++;
                    }
                    if (!Double.isNaN(r[F_COS_GAPS])) {
                        cosGaps += r[F_COS_GAPS];
                        nGaps++;
                    }
                    if (!Double.isNaN(r[F_FACES])) {
                        faces += r[F_FACES];
                        nFaces++;
                    }
                    if (!Double.isNaN(r[F_PLANE])) {
                        plane += r[F_PLANE];
                        nPlane++;
                    }
                }
                System.out.printf("    %-8s %-10s %6.0f   %6s   %6s   %6s   %5s   %6s%n",
                        (flag == 1) ? "flagged" : "others", where[w], n, ratio(cosTrees, nTrees),
                        ratio(cosAveraged, nAveraged), ratio(cosGaps, nGaps), ratio(faces, nFaces),
                        ratio(plane, nPlane));
            }
        }
    }

    private static String ratio(double sum, double n) {
        return (n > 0) ? String.format("%.3f", sum / n) : "-";
    }

    void print() {
        if (!ready()) {
            return;
        }
        double[][] rank = rankAll();
        double[] auc = auc(rank);
        System.out.printf("%d readings, points read before their frame: flagged (%d) / others (%d) / AUC%n",
                (int) java.util.stream.IntStream.range(0, NAMES.length).filter(AnomalyComparison::shown).count(),
                flagged.size(), others.size());
        String box = PASSAGE_BOX ? "passage box"
                : (boxMassLow == boxMassHigh) ? String.format("box of %.0f points", boxMassLow)
                        : String.format("box of the dial's mass, %.0f to %.0f points", boxMassLow, boxMassHigh);
        System.out.printf(CLASSICAL ? "  (LOF, LOFT, COF and SOD with k = %d; ALOFT on the %s)%n"
                : "  (ALOFT on the %2$s; -Danomalies.classical=true adds LOF, LOFT, COF and SOD)%n", lofK, box);
        for (int c = 0; c < NAMES.length; c++) {
            if (!shown(c)) {
                System.out.printf("  %-24s %10s / %10s / %s%n", NAMES[c], "-", "-", "-");
                continue;
            }
            long infinite = countInfinite(flagged, c) + countInfinite(others, c);
            System.out.printf("  %-24s %10.4f / %10.4f / %.3f%s%n", NAMES[c], mean(flagged, c), mean(others, c), auc[c],
                    (infinite > 0) ? String.format("   (%d infinite, left out of the means)", infinite) : "");
        }
        System.out.printf(
                "  passage mass, geometric mean over the trees: flagged median %.1f (quartiles %.1f, %.1f),"
                        + " others median %.1f (%.1f, %.1f)%n",
                quantileMass(passageFlagged, 0.5), quantileMass(passageFlagged, 0.25),
                quantileMass(passageFlagged, 0.75), quantileMass(passageOthers, 0.5), quantileMass(passageOthers, 0.25),
                quantileMass(passageOthers, 0.75));
        double[][] rho = spearman(rank);
        System.out.print("Spearman over all points read:\n        ");
        for (int c : MATRIX) {
            System.out.printf("%7s", TAGS[c]);
        }
        System.out.println();
        for (int a : MATRIX) {
            System.out.printf("  %-6s", TAGS[a]);
            for (int b : MATRIX) {
                System.out.print((shown(a) && shown(b)) ? String.format("%7.2f", rho[a][b]) : "      -");
            }
            System.out.println();
        }
        printFaces();
    }

    /**
     * The on-screen card is refreshed every CARD_EVERY frames, from at most
     * CARD_POINTS points.
     */
    static final int CARD_EVERY = 10, CARD_POINTS = 20000;
    private Board.Card cardShown;
    private int cardAge;

    /**
     * The rank correlations and AUCs so far, as a card of the bottom row: only
     * while shown, recomputed every CARD_EVERY calls on an even subsample of at
     * most CARD_POINTS of the points read, flagged and others alike, so that its
     * cost does not grow with the run. The end-of-run table uses every point.
     */
    Board.Card card(BooleanSupplier shown) {
        if (!ready() || !shown.getAsBoolean()) {
            cardShown = null;
            return (g, w, h) -> {
            };
        }
        if (cardShown == null || ++cardAge >= CARD_EVERY) {
            cardAge = 0;
            int stride = Math.max(1, (flagged.size() + others.size() + CARD_POINTS - 1) / CARD_POINTS);
            AnomalyComparison sample = new AnomalyComparison();
            for (int i = 0; i < flagged.size(); i += stride) {
                sample.flagged.add(flagged.get(i));
            }
            for (int i = 0; i < others.size(); i += stride) {
                sample.others.add(others.get(i));
            }
            if (!sample.ready()) {
                return (g, w, h) -> {
                };
            }
            double[][] rank = sample.rankAll();
            cardShown = new MatrixCard(spearman(rank), sample.auc(rank), flagged.size(), others.size(), shown);
        }
        return cardShown;
    }

    /**
     * Above the dial: the passage masses of the points read so far, each the
     * geometric mean over the trees, on the dial's axis, log mass from one point at
     * the left to psi at the right; the flagged points' distribution in red over
     * the others' in black, each scaled to its own peak, and the dial's mass
     * marked. It draws in the band of band(height) pixels just above the dial.
     */
    Board.Card massCard(int psi, DoubleSupplier dial, IntUnaryOperator band) {
        double[] red = histogram(passageFlagged, psi), black = histogram(passageOthers, psi);
        int nRed = passageFlagged.size(), nBlack = passageOthers.size();
        return (g, w, h) -> {
            int bottom = h - Board.Dial.BAND, top = bottom - band.applyAsInt(h);
            Graphics2D g2 = (Graphics2D) g.create();
            try {
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2.setFont(g2.getFont().deriveFont(Font.PLAIN, 9f));
                FontMetrics fm = g2.getFontMetrics();
                int titleY = top + fm.getAscent();
                g2.setColor(new Color(40, 40, 40));
                g2.drawString("passage mass of the points read", Board.Dial.trackX(0, w), titleY);
                int stripTop = titleY + 3, strip = Math.max(8, (bottom - 4 - stripTop) / 2);
                drawStrip(g2, red, nRed, new Color(190, 30, 30), w, stripTop, strip, "flagged", fm);
                drawStrip(g2, black, nBlack, new Color(40, 40, 40), w, stripTop + strip, strip, "others", fm);
                // the cap, sqrt(psi), and the dial's mass
                g2.setColor(new Color(150, 150, 150));
                int cap = Board.Dial.trackX(0.5, w);
                g2.drawLine(cap, stripTop, cap, stripTop + 2 * strip);
                g2.setColor(new Color(150, 60, 170));
                int at = Board.Dial.trackX(dial.getAsDouble(), w);
                g2.drawLine(at, stripTop, at, stripTop + 2 * strip);
            } finally {
                g2.dispose();
            }
        };
    }

    static final int MASS_BINS = 48;

    /** Counts of log masses on [0, log psi] in MASS_BINS bins. */
    static double[] histogram(List<Double> logMass, int psi) {
        double[] out = new double[MASS_BINS];
        double span = Math.log(psi);
        for (double v : logMass) {
            int b = (int) Math.floor(v / span * MASS_BINS);
            out[Math.max(0, Math.min(MASS_BINS - 1, b))]++;
        }
        return out;
    }

    private static void drawStrip(Graphics2D g2, double[] bins, int n, Color color, int w, int top, int height,
            String name, FontMetrics fm) {
        double peak = 0;
        for (double b : bins) {
            peak = Math.max(peak, b);
        }
        g2.setColor(color);
        String label = String.format("%s %,d", name, n);
        g2.drawString(label, Board.Dial.trackX(1, w) - fm.stringWidth(label), top + fm.getAscent());
        if (peak <= 0) {
            return;
        }
        int base = top + height - 1;
        for (int b = 0; b < bins.length; b++) {
            int x0 = Board.Dial.trackX((double) b / bins.length, w), x1 = Board.Dial.trackX((b + 1.0) / bins.length, w);
            int y = base - (int) Math.round(bins[b] / peak * (height - 2));
            g2.fillRect(x0, y, Math.max(1, x1 - x0 - 1), base - y + 1);
        }
    }

    static final class MatrixCard implements Board.Card {
        private static final Color INK = new Color(40, 40, 40);
        private final double[][] rho;
        private final double[] auc;
        private final int nFlagged, nOthers;
        private final BooleanSupplier shown;

        MatrixCard(double[][] rho, double[] auc, int nFlagged, int nOthers, BooleanSupplier shown) {
            this.rho = rho;
            this.auc = auc;
            this.nFlagged = nFlagged;
            this.nOthers = nOthers;
            this.shown = shown;
        }

        @Override
        public void draw(Graphics2D g, int w, int h) {
            if (!shown.getAsBoolean()) {
                return;
            }
            Graphics2D g2 = (Graphics2D) g.create();
            try {
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
                int k = MATRIX.length, pad = 8;
                // header, k rows and the AUC row under a title line of about the same height
                float size = (float) Math.max(7.5, Math.min(11, 0.7 * (h - 2 * pad) / (k + 3.0)));
                g2.setFont(g2.getFont().deriveFont(Font.PLAIN, size));
                FontMetrics fm = g2.getFontMetrics();
                g2.setColor(INK);
                g2.drawString(String.format("rank correlations, %,d flagged + %,d others, read before their frame",
                        nFlagged, nOthers), pad, pad + fm.getAscent());
                int labelW = 0;
                for (int c : MATRIX) {
                    labelW = Math.max(labelW, fm.stringWidth(TAGS[c]));
                }
                labelW += 10;
                int top = pad + fm.getHeight() + 2;
                double cellW = (double) (w - labelW - 2 * pad) / k;
                double cellH = (double) (h - top - pad) / (k + 2); // header, k rows, AUC
                for (int b = 0; b < k; b++) {
                    int cx = (int) Math.round(pad + labelW + (b + 0.5) * cellW);
                    String tag = TAGS[MATRIX[b]];
                    g2.drawString(tag, cx - fm.stringWidth(tag) / 2, (int) Math.round(top + cellH - 3));
                }
                for (int a = 0; a < k; a++) {
                    int ry = (int) Math.round(top + (a + 1) * cellH);
                    g2.setColor(INK);
                    g2.drawString(TAGS[MATRIX[a]], pad, (int) Math.round(ry + cellH - 3));
                    for (int b = 0; b < k; b++) {
                        int cx = (int) Math.round(pad + labelW + b * cellW);
                        if (!shown(MATRIX[a]) || !shown(MATRIX[b])) {
                            g2.setColor(new Color(0, 0, 0, 90));
                            g2.drawString("-", (int) Math.round(cx + cellW / 2 - fm.stringWidth("-") / 2.0),
                                    (int) Math.round(ry + cellH - 3));
                            continue;
                        }
                        double v = rho[MATRIX[a]][MATRIX[b]];
                        int alpha = (int) Math.round(200 * Math.max(0, Math.min(1, (Math.abs(v) - 0.3) / 0.7)));
                        Color hue = (v >= 0) ? new Color(40, 90, 200, alpha) : new Color(200, 70, 40, alpha);
                        g2.setColor(a == b ? new Color(0, 0, 0, 18) : hue);
                        g2.fillRect(cx + 1, ry + 1, (int) Math.round(cellW) - 2, (int) Math.round(cellH) - 2);
                        if (a != b) {
                            g2.setColor(alpha > 120 ? Color.WHITE : INK);
                            String t = String.format("%.2f", v);
                            g2.drawString(t, (int) Math.round(cx + cellW / 2 - fm.stringWidth(t) / 2.0),
                                    (int) Math.round(ry + cellH - 3));
                        }
                    }
                }
                int ry = (int) Math.round(top + (k + 1) * cellH);
                g2.setColor(INK);
                g2.drawString("AUC", pad, (int) Math.round(ry + cellH - 3));
                for (int b = 0; b < k; b++) {
                    String t = shown(MATRIX[b]) ? String.format("%.3f", auc[MATRIX[b]]) : "-";
                    int cx = (int) Math.round(pad + labelW + (b + 0.5) * cellW);
                    g2.drawString(t, cx - fm.stringWidth(t) / 2, (int) Math.round(ry + cellH - 3));
                }
            } finally {
                g2.dispose();
            }
        }
    }
}
