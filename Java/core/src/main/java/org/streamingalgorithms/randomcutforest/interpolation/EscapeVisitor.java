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
package org.streamingalgorithms.randomcutforest.interpolation;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;
import static org.streamingalgorithms.randomcutforest.CommonUtils.checkNotNull;

import java.util.Arrays;

import org.streamingalgorithms.randomcutforest.IRFVisitor;
import org.streamingalgorithms.randomcutforest.IVisitorFactory;
import org.streamingalgorithms.randomcutforest.Visitor;
import org.streamingalgorithms.randomcutforest.returntypes.Escape;
import org.streamingalgorithms.randomcutforest.returntypes.LocalGeometryConfig;
import org.streamingalgorithms.randomcutforest.tree.ContextTree;
import org.streamingalgorithms.randomcutforest.tree.ITree;

/**
 * Reads an {@link Escape} from the separation transcript of a
 * {@link SeparationVisitor} walked to the root: codisplacement, range escape,
 * the exits by face, and the cut and passage boxes under the rules of a
 * {@link LocalGeometryConfig}. With {@link ReferenceSums} it reads, on the same
 * walk, the query's row against a reference set routed through the trees.
 *
 * <p>
 * The walk goes to the root because codisplacement needs every ancestor's mass
 * and the exits need the root box. When the query is a stored point of the
 * tree, the boxes are those of the tree without that point's leaf, as
 * everywhere in the separation walk.
 *
 * <p>
 * Reusable, foldable and reusable across queries: one visitor adds each tree
 * into its reading as it is walked, so a forest, or a batch of points, costs
 * one reading per point.
 *
 * <p>
 * The walk keeps the ranges, with the query, of the boxes at the passage and
 * stop levels and at the root, so that a reader can set a scale from the
 * query's own neighborhood. The scale of the affinity is that of the sums
 * unless the visitor is given its own.
 */
public class EscapeVisitor extends SeparationVisitor<Escape> {

    /**
     * Readings beyond the defaults, each off unless asked for: ALOFT's box, at the
     * first box holding aloftMass (when positive) or at the passage box; the mass
     * scale, the range with the query of the first box holding scaleMass (when
     * positive); and each tree's diffusion path, kept for the gauged diffusion.
     */
    public static final class Extras {
        public static final Extras NONE = new Extras(0, false, 0, false);

        final double aloftMass, scaleMass;
        final boolean aloftAtPassage, paths;

        public Extras(double aloftMass, boolean aloftAtPassage, double scaleMass, boolean paths) {
            checkArgument(!(aloftMass < 0) && !(scaleMass < 0), "masses cannot be negative");
            this.aloftMass = aloftMass;
            this.aloftAtPassage = aloftAtPassage;
            this.scaleMass = scaleMass;
            this.paths = paths;
        }

        boolean aloft() {
            return aloftAtPassage || aloftMass > 0;
        }
    }

    private final LocalGeometryConfig config;
    private final ReferenceSums sums; // null: no reference set
    private final Escape folded;
    // this tree's reading
    private final double[] faceExit, cutGap;
    private double codisplacement, rootCodisplacement, rangeEscape, logPassageMass;
    private boolean read;
    // the walk down the reference sums of this tree
    private final double[] row;
    private final double[] work; // a leaf's columns, read from a context tree
    private ContextTree keeper; // the tree that keeps the sums, when it does
    private int tree = -1, slot;
    private float[] point;
    private double survive, cutOff, parentPhi;
    // the scale of the affinity; the ranges with the query at the passage, stop
    // and root levels
    private double scale;
    private double passageRange, stopRange, rootRange;
    // the extra readings of this tree
    private final Extras extras;
    private final double[] aloftWithout, aloftWith, faceTerm, faceGap;
    private boolean aloftInfinite;
    private double massScale;
    private double[] pathWeight, pathGaps, room;
    private int pathLevels;

    public EscapeVisitor(int dimension, LocalGeometryConfig config) {
        this(dimension, config, null);
    }

    public EscapeVisitor(int dimension, LocalGeometryConfig config, ReferenceSums sums) {
        this(dimension, config, sums, 0);
    }

    /** @param scale the scale of the affinity; 0 for that of the sums */
    public EscapeVisitor(int dimension, LocalGeometryConfig config, ReferenceSums sums, double scale) {
        this(dimension, config, sums, scale, Extras.NONE);
    }

    /** As above, with the extra readings asked for. */
    public EscapeVisitor(int dimension, LocalGeometryConfig config, ReferenceSums sums, double scale, Extras extras) {
        super(dimension);
        checkNotNull(config, "config must not be null");
        checkNotNull(extras, "extras must not be null");
        checkArgument(scale >= 0, "the scale cannot be negative");
        this.config = config;
        this.extras = extras;
        boolean aloft = extras.aloft();
        this.aloftWithout = aloft ? new double[dimension] : null;
        this.aloftWith = aloft ? new double[dimension] : null;
        this.faceTerm = aloft ? new double[2 * dimension] : null;
        this.faceGap = aloft ? new double[2 * dimension] : null;
        this.room = extras.paths ? new double[2 * dimension] : null;
        this.pathWeight = extras.paths ? new double[16] : null;
        this.pathGaps = extras.paths ? new double[16 * 2 * dimension] : null;
        this.sums = sums;
        setScale(scale);
        this.folded = new Escape(dimension);
        this.faceExit = new double[len];
        this.cutGap = new double[len];
        this.row = (sums == null) ? null : new double[sums.columns];
        this.work = (sums == null) ? null : new double[sums.columns];
    }

    /**
     * Sets the scale of the affinity for the walks that follow; 0 for that of the
     * sums. For a reader that owns this visitor, between queries.
     */
    public void setScale(double scale) {
        checkArgument(scale >= 0, "the scale cannot be negative");
        this.scale = (scale > 0 || sums == null) ? scale : sums.h;
    }

    /** The scale of the affinity of the walks. */
    public double getScale() {
        return scale;
    }

    /**
     * The range, with the query, of the box at the passage level of the last tree
     * read.
     */
    public double getPassageRange() {
        return passageRange;
    }

    /**
     * The range, with the query, of the box at the stop level of the last tree
     * read.
     */
    public double getStopRange() {
        return stopRange;
    }

    /** The range, with the query, of the root box of the last tree read. */
    public double getRootRange() {
        return rootRange;
    }

    @Override
    protected boolean levelRecorded(int level) {
        return false; // the whole path: every ancestor's mass and the root box
    }

    /**
     * Above the first box that holds the query nothing but the masses, the ranges
     * and the row are read, and none of them needs a box.
     */
    @Override
    protected boolean recordsAbove() {
        return true;
    }

    /** ALOFT's box at a mass needs every box up to it. */
    @Override
    protected double fullBoxesToMass() {
        return (extras.aloftMass > 0 && !extras.aloftAtPassage) ? extras.aloftMass : 0.0;
    }

    @Override
    protected void reset() {
        super.reset();
        read = false;
    }

    @Override
    protected void onTree(ITree<?, ?> walked, float[] rawPoint) {
        if (sums != null) {
            keeper = sums.keeper(walked);
            tree = (keeper != null) ? 0 : sums.indexOf(walked);
            point = rawPoint;
        }
    }

    private int firstWithMass(double target) {
        for (int k = 0; k < levels(); k++) {
            if (mass(k) >= target) {
                return k;
            }
        }
        return -1;
    }

    /** This tree's reading, once per walk. Returns false for an empty tree. */
    private boolean read() {
        int top = levels() - 1;
        if (read || top < 0) {
            return top >= 0;
        }
        read = true;
        Arrays.fill(faceExit, 0.0);
        boolean rows = sums != null && tree >= 0;
        if (rows) {
            Arrays.fill(row, 0.0);
            slot = (keeper != null) ? keeper.rootNode() : 0;
            survive = 1.0;
            cutOff = 0.0;
            parentPhi = 0.0;
        }
        // root first: s is the probability of arriving unseparated
        double s = 1, range = 0, colluder = 0;
        codisplacement = 0;
        rootCodisplacement = 0;
        pathLevels = 0;
        for (int k = top; k >= 0; k--) {
            if (k < top) { // the subtree of this vertex, with the query, against its sibling
                colluder = Math.max(colluder, (mass(k + 1) - mass(k)) / (mass(k) + 1));
            }
            double separate = s * cutProbability(k);
            double withQuery = withQuery(k), gapSum = gapSum(k);
            range += separate * withQuery;
            double ratio = Math.max(mass(k), colluder);
            codisplacement += separate * ratio;
            rootCodisplacement += separate * Math.sqrt(ratio);
            if (separate > 0 && gapSum > 0) {
                if (extras.paths) {
                    keepPathLevel(k, separate);
                }
                // the shares over their own sum in double, so that they add to one;
                // the transcript's sum is the kernel's, in float
                double shares = 0;
                for (int f = 0; f < len; f++) {
                    shares += faceWeight(f) * gap(k, f);
                }
                for (int f = 0; f < len && shares > 0; f++) {
                    double g = gap(k, f);
                    if (g > 0) { // the face in proportion to its (weighted) gap; out before back
                        faceExit[f] += separate * (faceWeight(f) * g / shares) * g / (g + reach(top, f));
                    }
                }
            }
            if (rows && slot >= 0) {
                if (keeper != null) {
                    energyLevel(k, gapSum, withQuery);
                } else {
                    referenceLevel(gapSum, withQuery);
                }
            }
            s -= separate;
        }
        double root = withQuery(top);
        rangeEscape = (root > 0) ? range / root : 0.0;
        rootRange = root;

        // the cut and passage boxes, by the configuration's rules
        int stop = top;
        for (int k = 1; k < levels(); k++) {
            if (cutProbability(k) <= config.stopProbability()) {
                stop = k;
                break;
            }
        }
        int cap = firstWithMass(config.capMass(treeMass));
        int cutAt = quantileLevel(stop, config.cutQuantile());
        int passageAt = quantileLevel(stop, config.passageQuantile());
        if (cap >= 0) {
            cutAt = Math.min(cutAt, cap);
            passageAt = Math.min(passageAt, cap);
        }
        for (int f = 0; f < len; f++) {
            cutGap[f] = gap(cutAt, f);
        }
        logPassageMass = Math.log(mass(passageAt));
        passageRange = withQuery(passageAt);
        stopRange = withQuery(stop);
        if (extras.paths) {
            for (int f = 0; f < len; f++) {
                room[f] = reach(top, f);
            }
        }
        if (extras.aloft()) {
            int at = extras.aloftAtPassage ? passageAt : firstWithMass(extras.aloftMass);
            readAloft((at < 0) ? top : at);
        }
        if (extras.scaleMass > 0) {
            int at = firstWithMass(extras.scaleMass);
            massScale = withQuery((at < 0) ? top : at);
        }
        return true;
    }

    // a separating level of the diffusion: its weight and its face gaps
    private void keepPathLevel(int level, double separate) {
        if (pathLevels == pathWeight.length) {
            pathWeight = Arrays.copyOf(pathWeight, 2 * pathLevels);
            pathGaps = Arrays.copyOf(pathGaps, 2 * pathLevels * len);
        }
        pathWeight[pathLevels] = separate;
        for (int f = 0; f < len; f++) {
            pathGaps[pathLevels * len + f] = gap(level, f);
        }
        pathLevels++;
    }

    // ALOFT's box at this level: per axis the widths without and with the query,
    // per face the log ratio on the face the query lies beyond, and its gap
    private void readAloft(int at) {
        Arrays.fill(faceTerm, 0.0);
        aloftInfinite = false;
        for (int j = 0; j < dim; j++) {
            double above = gap(at, j), below = gap(at, dim + j);
            double with = reach(at, j) + reach(at, dim + j);
            double without = with - above - below;
            aloftWithout[j] = without;
            aloftWith[j] = with;
            faceGap[j] = above;
            faceGap[dim + j] = below;
            if (above > 0 || below > 0) {
                if (without > 0) {
                    faceTerm[(above > 0) ? j : dim + j] = Math.log(with / without);
                } else {
                    aloftInfinite = true;
                }
            }
        }
    }

    /** One level of the path, root first, against the reference sums. */
    private void referenceLevel(double gapSum, double range) {
        int[] node = sums.node[tree];
        if (node[slot] < 0) {
            slot = -1;
            return;
        }
        double p = (!sums.insertion || queryIsStored() || !(range > 0)) ? 0.0 : gapSum / range;
        if (p > 0) {
            cutOff += survive * p * Math.max(Math.exp(-range / scale), parentPhi);
        }
        int l = sums.left[tree][slot];
        if (l < 0) { // not cut off, the query sits with the leaf's points
            addSums(cutOff + survive * (1.0 - p), node[slot]);
            slot = -1;
            return;
        }
        int r = sums.right[tree][slot];
        boolean toLeft = sums.goesLeft(tree, slot, point);
        int other = toLeft ? r : l;
        double here = sums.phi[tree][slot];
        if (node[other] >= 0) {
            addSums(cutOff + survive * (1.0 - p) * here, node[other]);
        }
        survive *= 1.0 - p;
        parentPhi = here;
        slot = toLeft ? l : r;
    }

    /**
     * As {@link #referenceLevel}, at the nodes of a context tree: slot is the node
     * on the query's path at this level, and the affinity of a node is that of its
     * whole box on the walk.
     */
    private void energyLevel(int level, double gapSum, double range) {
        if (!keeper.hasReferences(slot)) {
            slot = -1;
            return;
        }
        double p = (!sums.insertion || queryIsStored() || !(range > 0)) ? 0.0 : gapSum / range;
        if (p > 0) {
            cutOff += survive * p * Math.max(Math.exp(-range / scale), parentPhi);
        }
        if (keeper.isLeafNode(slot)) { // not cut off, the query sits with the leaf's points
            keeper.addSums(slot, cutOff + survive * (1.0 - p), row, work);
            slot = -1;
            return;
        }
        boolean toLeft = keeper.goesLeft(slot, point);
        int other = toLeft ? keeper.rightChild(slot) : keeper.leftChild(slot);
        double here = Math.exp(-nodeRange(level) / scale);
        if (keeper.hasReferences(other)) {
            keeper.addSums(other, cutOff + survive * (1.0 - p) * here, row, work);
        }
        survive *= 1.0 - p;
        parentPhi = here;
        slot = toLeft ? keeper.leftChild(slot) : keeper.rightChild(slot);
    }

    private void addSums(double f, int node) {
        double[] from = sums.sums[tree];
        int m = sums.columns, base = node * m;
        for (int c = 0; c < m; c++) {
            row[c] += f * from[base + c];
        }
    }

    private void addTo(Escape target) {
        if (read()) {
            target.addTree(codisplacement, rootCodisplacement, rangeEscape, logPassageMass, faceExit, cutGap);
            if (extras.aloft()) {
                target.addAloft(aloftWithout, aloftWith, faceTerm, faceGap, aloftInfinite);
            }
            if (extras.scaleMass > 0) {
                target.addMassScale(massScale);
            }
            if (extras.paths) {
                target.addPath(pathWeight, pathGaps, pathLevels, room);
            }
            if (sums != null && tree >= 0) {
                target.addRow(row, sums.columns);
            }
        }
    }

    /** This tree alone, detached: a fresh result each call. */
    @Override
    public Escape getResult() {
        Escape one = new Escape(dim);
        addTo(one);
        return one;
    }

    @Override
    public void foldOut() {
        addTo(folded);
    }

    /** The trees folded so far, detached. */
    @Override
    public Escape getFoldResult() {
        return folded.copy();
    }

    @Override
    public void resetAcrossQueries(float[] point) {
        reset();
        folded.clear();
    }

    @Override
    public boolean absorb(IRFVisitor<Escape> other) {
        if (!(other instanceof EscapeVisitor)) {
            return false;
        }
        folded.add(((EscapeVisitor) other).folded);
        return true;
    }

    /**
     * Reusable, foldable, reusable across queries. A forest reduces its per-tree or
     * per-thread results with {@link Escape#merge}.
     */
    public static IVisitorFactory<Escape> factory(LocalGeometryConfig config) {
        return factory(config, null);
    }

    /** As above; with sums, each reading also carries the row against them. */
    public static IVisitorFactory<Escape> factory(LocalGeometryConfig config, ReferenceSums sums) {
        return factory(config, sums, 0);
    }

    /** As above, with the scale of the affinity; 0 for that of the sums. */
    public static IVisitorFactory<Escape> factory(LocalGeometryConfig config, ReferenceSums sums, double scale) {
        return factory(config, sums, scale, Extras.NONE);
    }

    /** As above, with the extra readings asked for. */
    public static IVisitorFactory<Escape> factory(LocalGeometryConfig config, ReferenceSums sums, double scale,
            Extras extras) {
        checkNotNull(config, "config must not be null");
        checkNotNull(extras, "extras must not be null");
        checkArgument(scale >= 0, "the scale cannot be negative");
        return new IVisitorFactory<Escape>() {
            @Override
            public boolean isReusable() {
                return true;
            }

            @Override
            public boolean isReusableAcrossQueries() {
                return true;
            }

            @Override
            public boolean isFoldable() {
                return true;
            }

            @Override
            public IRFVisitor<Escape> newReusableVisitor(float[] point) {
                return new EscapeVisitor(point.length, config, sums, scale, extras);
            }

            @Override
            public Visitor<Escape> newVisitor(ITree<?, ?> tree, float[] point) {
                EscapeVisitor visitor = new EscapeVisitor(tree.projectToTree(point).length, config, sums, scale,
                        extras);
                visitor.prepare(tree, point);
                return visitor;
            }
        };
    }
}