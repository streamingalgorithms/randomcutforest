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
package org.streamingalgorithms.randomcutforest.returntypes;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.Arrays;

/**
 * What a forest reads of one point's escape: how a random-cut insertion of the
 * point would separate it, tree by tree, summed over the trees and divided on
 * the way out. Faces are half dimensions: face k is the max face of axis k for
 * k &lt; d and the min face of axis k - d otherwise.
 *
 * <ul>
 * <li>codisplacement: with the point attached where the insertion separates it,
 * the largest ratio over its path of a sibling's mass to the mass of the
 * subtree holding the point, averaged over where it attaches and over the
 * trees;</li>
 * <li>smoothed codisplacement: the same, each ratio entering by its square root
 * and the mean squared, so that trees which disagree count for less;</li>
 * <li>range escape: the expected range of the box with the point where it
 * separates, over the range of the root box with the point;</li>
 * <li>face exits: where the insertion separates the point, a walk from the
 * point along the axis of a face it lies beyond, by a gap g, reaches the plane
 * of the root box's face beyond the point, at distance r, before the data box
 * with probability g / (g + r); the face is drawn in proportion to its gap. The
 * exits over the faces sum to at most one, the rest being return;</li>
 * <li>passage mass: the geometric mean over trees of the mass of the passage
 * box, and the mean gaps of the cut box, both under the rules of a
 * {@link LocalGeometryConfig};</li>
 * <li>a reference row, when the walk also read a reference set: see
 * {@link org.streamingalgorithms.randomcutforest.interpolation.ReferenceSums}.</li>
 * </ul>
 *
 * Two partial readings of the same point merge by addition, in any order.
 */
public final class Escape {

    private final int dimensions;
    private int trees;
    private double codisplacement, rootCodisplacement, rangeEscape, logPassageMass;
    private final double[] faceExit, cutGap;
    private double[] row; // null until a reference row is added
    private int rowTrees;
    // the extra readings (EscapeVisitor.Extras), each null or zero until added:
    // ALOFT's box, per axis its width without and with the query, per face the log
    // ratio on the face the query lies beyond and the gap there, and the trees
    // whose
    // box is flat on an axis the query leaves
    private double[] aloftWithout, aloftWith, faceTerm, faceGap;
    private int aloftTrees, aloftInfinite;
    // the mass scale: the range with the query of the first box holding the mass
    private double massScale;
    private int scaleTrees;
    // each tree's diffusion path: per tree [levels, then per level: weight, faces,
    // then (face, gap) pairs], and per tree the room beyond the query on each face
    private double[] paths, rooms;
    private int pathLength, pathTrees;

    public Escape(int dimensions) {
        checkArgument(dimensions > 0, "dimensions must be greater than 0");
        this.dimensions = dimensions;
        this.faceExit = new double[2 * dimensions];
        this.cutGap = new double[2 * dimensions];
    }

    public void clear() {
        trees = 0;
        rowTrees = 0;
        codisplacement = rootCodisplacement = rangeEscape = logPassageMass = 0.0;
        Arrays.fill(faceExit, 0.0);
        Arrays.fill(cutGap, 0.0);
        if (row != null) {
            Arrays.fill(row, 0.0);
        }
        for (double[] a : new double[][] { aloftWithout, aloftWith, faceTerm, faceGap }) {
            if (a != null) {
                Arrays.fill(a, 0.0);
            }
        }
        aloftTrees = aloftInfinite = scaleTrees = pathLength = pathTrees = 0;
        massScale = 0.0;
    }

    /**
     * One tree's ALOFT box: per axis its width without and with the query, per face
     * the log ratio of the two widths on the face the query lies beyond (0
     * elsewhere) and the query's gap there, and whether the box is flat on an axis
     * the query leaves.
     */
    public void addAloft(double[] without, double[] with, double[] faceTerm, double[] faceGap, boolean infinite) {
        if (aloftWithout == null) {
            aloftWithout = new double[dimensions];
            aloftWith = new double[dimensions];
            this.faceTerm = new double[2 * dimensions];
            this.faceGap = new double[2 * dimensions];
        }
        for (int j = 0; j < dimensions; j++) {
            aloftWithout[j] += without[j];
            aloftWith[j] += with[j];
        }
        for (int f = 0; f < 2 * dimensions; f++) {
            this.faceTerm[f] += faceTerm[f];
            this.faceGap[f] += faceGap[f];
        }
        aloftTrees++;
        if (infinite) {
            aloftInfinite++;
        }
    }

    /** One tree's mass scale. */
    public void addMassScale(double range) {
        massScale += range;
        scaleTrees++;
    }

    /**
     * One tree's diffusion path: the weight of each separating level, its face gaps
     * (levels by 2 * dimensions, level-major; only positive gaps are kept), and the
     * room beyond the query on each face of the root box.
     */
    public void addPath(double[] weight, double[] gaps, int levels, double[] room) {
        int faces = 2 * dimensions;
        int need = 1;
        for (int l = 0; l < levels; l++) {
            need += 2;
            for (int f = 0; f < faces; f++) {
                if (gaps[l * faces + f] > 0) {
                    need += 2;
                }
            }
        }
        if (paths == null || pathLength + need > paths.length) {
            paths = Arrays.copyOf((paths == null) ? new double[0] : paths, Math.max(2 * (pathLength + need), 64));
        }
        if (rooms == null || (pathTrees + 1) * faces > rooms.length) {
            rooms = Arrays.copyOf((rooms == null) ? new double[0] : rooms,
                    Math.max(2 * (pathTrees + 1) * faces, faces));
        }
        paths[pathLength++] = levels;
        for (int l = 0; l < levels; l++) {
            paths[pathLength++] = weight[l];
            int at = pathLength++, count = 0;
            for (int f = 0; f < faces; f++) {
                double g = gaps[l * faces + f];
                if (g > 0) {
                    paths[pathLength++] = f;
                    paths[pathLength++] = g;
                    count++;
                }
            }
            paths[at] = count;
        }
        System.arraycopy(room, 0, rooms, pathTrees * faces, faces);
        pathTrees++;
    }

    /** One tree's reading; the face arrays are read from their start. */
    public void addTree(double codisplacement, double rootCodisplacement, double rangeEscape, double logPassageMass,
            double[] faceExit, double[] cutGap) {
        this.codisplacement += codisplacement;
        this.rootCodisplacement += rootCodisplacement;
        this.rangeEscape += rangeEscape;
        this.logPassageMass += logPassageMass;
        for (int f = 0; f < this.faceExit.length; f++) {
            this.faceExit[f] += faceExit[f];
            this.cutGap[f] += cutGap[f];
        }
        trees++;
    }

    /** One tree's reference row, of the columns of the reference sums. */
    public void addRow(double[] treeRow, int columns) {
        if (row == null || row.length != columns) {
            row = new double[columns];
        }
        for (int c = 0; c < columns; c++) {
            row[c] += treeRow[c];
        }
        rowTrees++;
    }

    /** Adds the trees of another reading of the same point. */
    public Escape add(Escape other) {
        checkArgument(other.dimensions == dimensions, "dimensions must be the same");
        codisplacement += other.codisplacement;
        rootCodisplacement += other.rootCodisplacement;
        rangeEscape += other.rangeEscape;
        logPassageMass += other.logPassageMass;
        for (int f = 0; f < faceExit.length; f++) {
            faceExit[f] += other.faceExit[f];
            cutGap[f] += other.cutGap[f];
        }
        trees += other.trees;
        if (other.aloftTrees > 0) {
            if (aloftWithout == null) {
                aloftWithout = new double[dimensions];
                aloftWith = new double[dimensions];
                faceTerm = new double[2 * dimensions];
                faceGap = new double[2 * dimensions];
            }
            for (int j = 0; j < dimensions; j++) {
                aloftWithout[j] += other.aloftWithout[j];
                aloftWith[j] += other.aloftWith[j];
            }
            for (int f = 0; f < 2 * dimensions; f++) {
                faceTerm[f] += other.faceTerm[f];
                faceGap[f] += other.faceGap[f];
            }
            aloftTrees += other.aloftTrees;
            aloftInfinite += other.aloftInfinite;
        }
        massScale += other.massScale;
        scaleTrees += other.scaleTrees;
        if (other.pathTrees > 0) {
            int faces = 2 * dimensions;
            if (paths == null || pathLength + other.pathLength > paths.length) {
                paths = Arrays.copyOf((paths == null) ? new double[0] : paths,
                        Math.max(2 * (pathLength + other.pathLength), 64));
            }
            System.arraycopy(other.paths, 0, paths, pathLength, other.pathLength);
            pathLength += other.pathLength;
            if (rooms == null || (pathTrees + other.pathTrees) * faces > rooms.length) {
                rooms = Arrays.copyOf((rooms == null) ? new double[0] : rooms,
                        2 * (pathTrees + other.pathTrees) * faces);
            }
            System.arraycopy(other.rooms, 0, rooms, pathTrees * faces, other.pathTrees * faces);
            pathTrees += other.pathTrees;
        }
        if (other.row != null && other.rowTrees > 0) {
            if (row == null || row.length != other.row.length) {
                row = new double[other.row.length];
                rowTrees = 0;
            }
            for (int c = 0; c < row.length; c++) {
                row[c] += other.row[c];
            }
            rowTrees += other.rowTrees;
        }
        return this;
    }

    /** Adds right into left and returns left: the accumulator of a forest. */
    public static Escape merge(Escape left, Escape right) {
        return left.add(right);
    }

    public Escape copy() {
        Escape out = new Escape(dimensions);
        out.add(this);
        return out;
    }

    public int getDimensions() {
        return dimensions;
    }

    public int getTreeCount() {
        return trees;
    }

    private double mean(double sum) {
        return (trees > 0) ? sum / trees : 0.0;
    }

    public double getCodisplacement() {
        return mean(codisplacement);
    }

    public double getSmoothedCodisplacement() {
        double root = mean(rootCodisplacement);
        return root * root;
    }

    public double getRangeEscape() {
        return mean(rangeEscape);
    }

    /** The probability of leaving by face f. */
    public double getFaceExit(int face) {
        return mean(faceExit[face]);
    }

    /** The probability of leaving by any face. */
    public double getExit() {
        double sum = 0;
        for (double v : faceExit) {
            sum += v;
        }
        return mean(sum);
    }

    /** The geometric mean over trees of the passage box's mass. */
    public double getPassageMass() {
        return (trees > 0) ? Math.exp(logPassageMass / trees) : 0.0;
    }

    /** The mean over trees of the cut box's gap at face f. */
    public double getCutGap(int face) {
        return mean(cutGap[face]);
    }

    /** True when the walk read a reference set in at least one tree. */
    public boolean hasRow() {
        return row != null && rowTrees > 0;
    }

    /**
     * The reference row: per column, the mean over the trees that hold the
     * reference set of the point's affinity-weighted sums. Null without one.
     */
    public double[] getRow() {
        if (!hasRow()) {
            return null;
        }
        double[] out = new double[row.length];
        for (int c = 0; c < out.length; c++) {
            out[c] = row[c] / rowTrees;
        }
        return out;
    }

    /** Column c of the reference row, without the copy. */
    public double getRow(int column) {
        return row[column] / rowTrees;
    }

    /** True when the trees read ALOFT's box. */
    public boolean hasAloft() {
        return aloftTrees > 0;
    }

    /**
     * The width of ALOFT's box on axis j without the query, averaged over trees.
     */
    public double getAloftWidthWithout(int axis) {
        return (aloftTrees > 0) ? aloftWithout[axis] / aloftTrees : 0.0;
    }

    /** The width of ALOFT's box on axis j with the query, averaged over trees. */
    public double getAloftWidthWith(int axis) {
        return (aloftTrees > 0) ? aloftWith[axis] / aloftTrees : 0.0;
    }

    /**
     * ALOFT: the mean over the axes of the log ratio of the box's widths with and
     * without the query, each averaged over the trees first; an axis with no width
     * either way adds nothing, and one with no width without the query and some
     * with it makes the reading infinite.
     */
    public double getAloft() {
        if (aloftTrees == 0) {
            return 0.0;
        }
        double sum = 0;
        for (int j = 0; j < dimensions; j++) {
            double e = aloftWithout[j], a = aloftWith[j];
            if (a > 0) {
                if (!(e > 0)) {
                    return Double.POSITIVE_INFINITY;
                }
                sum += Math.log(a / e);
            }
        }
        return sum / dimensions;
    }

    /**
     * The log ratio of the widths of ALOFT's box on the face the query lies beyond,
     * averaged over the trees (0 where it lies inside); their sum is the mean
     * per-tree divergence between the uniform laws on the box without and with the
     * query, over the trees whose box is not flat where the query leaves it.
     */
    public double getFaceTerm(int face) {
        return (aloftTrees > 0) ? faceTerm[face] / aloftTrees : 0.0;
    }

    /** The query's gap beyond face f of ALOFT's box, averaged over the trees. */
    public double getFaceGap(int face) {
        return (aloftTrees > 0) ? faceGap[face] / aloftTrees : 0.0;
    }

    /**
     * The share of the trees whose ALOFT box is flat on an axis the query leaves.
     */
    public double getAloftInfiniteShare() {
        return (aloftTrees > 0) ? (double) aloftInfinite / aloftTrees : 0.0;
    }

    /** True when the trees read the mass scale. */
    public boolean hasMassScale() {
        return scaleTrees > 0;
    }

    /**
     * The range with the query of the first box on its path, from the leaf up,
     * holding the declared mass (the root's when none does), averaged over the
     * trees.
     */
    public double getMassScale() {
        return (scaleTrees > 0) ? massScale / scaleTrees : 0.0;
    }

    /** True when the trees kept their diffusion paths. */
    public boolean hasPaths() {
        return pathTrees > 0;
    }

    /**
     * The gauged diffusion with these steps per face, averaged over the trees: at
     * each separating level the faces with a gap race, each at the rate step^2 / (g
     * room) at which a walk of that step leaves the segment between the data box's
     * face (g) and the root box's face beyond the query (room); the face that
     * leaves first decides, and the query escapes there with probability g / (g +
     * room). A face whose room is zero is left at once.
     */
    public double getDiffusion(double[] steps) {
        checkArgument(steps.length == 2 * dimensions, "one step per face");
        if (pathTrees == 0) {
            return 0.0;
        }
        int faces = 2 * dimensions, at = 0;
        double total = 0;
        for (int t = 0; t < pathTrees; t++) {
            int levels = (int) paths[at++];
            for (int l = 0; l < levels; l++) {
                double weight = paths[at++];
                int count = (int) paths[at++];
                double rate = 0, weighted = 0;
                boolean atOnce = false;
                for (int i = 0; i < count; i++) {
                    int f = (int) paths[at + 2 * i];
                    double g = paths[at + 2 * i + 1], rho = rooms[t * faces + f];
                    if (atOnce) {
                        continue;
                    }
                    if (rho <= 0) {
                        atOnce = true;
                        continue;
                    }
                    double lambda = steps[f] * steps[f] / (g * rho);
                    rate += lambda;
                    weighted += lambda * g / (g + rho);
                }
                at += 2 * count;
                double escape = atOnce ? 1.0 : (rate > 0) ? weighted / rate : 0.0;
                total += weight * escape;
            }
        }
        return total / pathTrees;
    }

    /**
     * The gauged diffusion with the forest's own steps: per face the gap of the
     * query's cut box averaged over the trees.
     */
    public double getGaugedDiffusion() {
        double[] steps = new double[2 * dimensions];
        for (int f = 0; f < steps.length; f++) {
            steps[f] = getCutGap(f);
        }
        return getDiffusion(steps);
    }
}
