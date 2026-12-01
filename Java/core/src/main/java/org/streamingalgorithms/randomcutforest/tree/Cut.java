/*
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

package org.streamingalgorithms.randomcutforest.tree;

/**
 * A Cut represents a division of space into two half-spaces. Cuts are used to
 * define the tree structure in {@link RandomCutTree}, and they determine the
 * standard tree traversal path defined in {@link RandomCutTree#traverse}.
 */
public class Cut {

    private int dimension;
    private double value;
    // the probability with which the dimension was chosen, given the box the cut
    // was drawn in; NaN when unknown
    private double dimensionProbability = Double.NaN;

    /**
     * Create a new Cut with the given dimension and value.
     *
     * @param dimension The 0-based index of the dimension that the cut is made in.
     * @param value     The spatial value of the cut.
     */
    public Cut(int dimension, double value) {
        this.set(dimension, value);
    }

    public void set(int dimension, double value) {
        set(dimension, value, Double.NaN);
    }

    /**
     * As {@link #set(int, double)}, with the probability with which the dimension
     * was chosen, given the box the cut was drawn in (NaN when unknown).
     */
    public void set(int dimension, double value, double dimensionProbability) {
        this.dimension = dimension;
        this.value = value;
        this.dimensionProbability = dimensionProbability;
    }

    /**
     * For the given point, this method compares the value of that point in the cut
     * dimension to the cut value. If the point's value in the cut dimension is less
     * than or equal to the cut value this method returns true, otherwise it returns
     * false. The name of this method is a mnemonic: if we are working in a
     * one-dimensional space, then this method will return 'true' if the point value
     * is to the left of the cut value on the standard number line.
     *
     * @param point A point that we are testing in relation to the cut
     * @param cut   A Cut instance.
     * @return true if the value of the point coordinate corresponding to the cut
     *         dimension is less than or equal to the cut value, false otherwise.
     */
    public static boolean isLeftOf(double[] point, Cut cut) {
        return point[cut.getDimension()] <= cut.getValue();
    }

    /**
     * Return the index of the dimension that this cut was made in.
     *
     * @return the 0-based index of the dimension that this cut was made in.
     */
    public int getDimension() {
        return dimension;
    }

    /**
     * Return the value of the cut. This value separates space into two half-spaces:
     * the set of points whose coordinate in the cut dimension is less than the cut
     * value, and the set of points whose coordinate in the cut dimension is greater
     * than the cut value.
     *
     * @return the value of the cut.
     */
    public double getValue() {
        return value;
    }

    /**
     * Return the probability with which the dimension of this cut was chosen, given
     * the box the cut was drawn in: the box's range in that dimension over its
     * summed range (or the separation oracle's weight over the summed weights), for
     * a cut drawn by {@link RandomCutTree}; NaN when unknown.
     *
     * @return the probability of the cut's dimension, or NaN.
     */
    public double getDimensionProbability() {
        return dimensionProbability;
    }

    @Override
    public String toString() {
        return String.format("Cut(%d, %f)", dimension, value);
    }
}
