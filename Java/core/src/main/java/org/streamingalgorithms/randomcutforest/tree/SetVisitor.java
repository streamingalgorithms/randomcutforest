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

package org.streamingalgorithms.randomcutforest.tree;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import java.util.Arrays;

/**
 * A function of a set of objects read across a tree, node by node: on the way
 * down the set is partitioned stably at every cut, as makeTree partitions the
 * points it builds from; on the way up every node's values are computed from
 * the objects that reach it, its box and its children's values, the pass that
 * addPoint makes along one path, made over the whole tree.
 *
 * <p>
 * The objects are the caller's integers, each naming whatever the caller holds
 * (a point, a stored copy, a reference); the visitor says which side of a cut
 * each goes to. A node keeps width() doubles. A sum is combinable, read off the
 * children ({@link Sums}); a value that needs every object at every node loops
 * over the node's objects. {@link #enter} runs on the way down, after the
 * parent's: a value carried from the root (a routed row, the downward pass of a
 * harmonic solve) is written there.
 *
 * <p>
 * Three drivers call a visitor: {@link RandomCutTree#readSet}, which reads a
 * live tree and its set into a {@link Reading}; {@link Reading#route},
 * {@link Reading#up} and {@link Reading#down}, which run on a reading alone,
 * without the tree, by its stored cuts and boxes; and {@link ContextTree},
 * which keeps the values of a {@link Sums} at its own nodes and recomputes them
 * along a path on every insertion and deletion.
 */
public interface SetVisitor {

    /** The number of values per node, doubles; 0 keeps none. */
    int width();

    /**
     * Whether the object goes to the left child of a cut: its value on the cut's
     * dimension at most the cut's value, as the tree's own points go.
     */
    boolean goesLeft(int object, int dimension, float cut);

    /**
     * On the way down, before the children: the node's values, into values[offset,
     * offset + width()). The parent's are already written. Called by
     * {@link Reading#route} and {@link Reading#down}, where every box is known; not
     * by {@link RandomCutTree#readSet}, which builds the boxes on its way up.
     */
    default void enter(Node node, double[] values, int offset) {
    }

    /**
     * On the way up, after the children: the node's values, into values[offset,
     * offset + width()), which start as {@link #enter} left them (zero by default).
     * The children's values are already written.
     */
    void accept(Node node, double[] values, int offset);

    /** A node as a visitor sees it. */
    interface Node {
        boolean isLeaf();

        /** A leaf's point index in the point store; -1 for an internal node. */
        int pointIndex();

        /** The number of the tree's points below the node, copies counted. */
        int mass();

        /**
         * The sum over the axes of the widths of the node's box, in double; 0 at a
         * leaf.
         */
        double range();

        float lower(int dimension);

        float upper(int dimension);

        /** The range of the parent's box; NaN at the root. */
        double parentRange();

        /** The set's objects that reach the node are objects()[start(), end()). */
        int start();

        int end();

        int[] objects();

        /** Value c of the left (0) or the right (1) child; at a leaf there are none. */
        double childValue(int child, int c);

        /** Value c of the parent; NaN at the root. */
        double parentValue(int c);

        /** Value c of the sibling; NaN at the root. */
        double siblingValue(int c);

        /**
         * The node's place in its tree (a slot of a reading, a node of a context tree).
         */
        int index();
    }

    /**
     * Values that add up: a leaf's from the leaf, an internal node's the sum of its
     * children's, added left then right into the zero it starts from.
     */
    abstract class Sums implements SetVisitor {
        @Override
        public boolean goesLeft(int object, int dimension, float cut) {
            throw new IllegalStateException("sums route no set");
        }

        /**
         * A leaf's values, into values[offset, offset + width()), which start at zero.
         */
        protected abstract void leaf(Node leaf, double[] values, int offset);

        @Override
        public final void accept(Node node, double[] values, int offset) {
            if (node.isLeaf()) {
                leaf(node, values, offset);
                return;
            }
            int w = width();
            for (int c = 0; c < w; c++) {
                values[offset + c] += node.childValue(0, c);
                values[offset + c] += node.childValue(1, c);
            }
        }
    }

    /**
     * A tree as {@link RandomCutTree#readSet} leaves it, slot by slot in pre-order
     * (the root at 0, a parent before its children, a left subtree before the
     * right): its node, children, parent, mass, a leaf's point index, an internal
     * slot's cut, the box of the tree's points below it and its range; and, of the
     * last set read or routed, the objects that reach each slot, objects[start,
     * end), with the visitor's values, slot s at [s width, (s + 1) width). A
     * reading is a copy: it does not change with the tree, and runs without it. Its
     * arrays are kept from one read to the next and only grow; {@link #share} gives
     * a second reading of the same slots for another set.
     */
    final class Reading implements Node {
        int count, dimension, width;
        int[] node = new int[0], left = new int[0], right = new int[0], parent = new int[0], mass = new int[0],
                pointIndex = new int[0], cutDimension = new int[0];
        float[] cutValue = new float[0], lower = new float[0], upper = new float[0];
        double[] range = new double[0];
        // of the set
        int[] start = new int[0], end = new int[0], scratch = new int[0];
        int[] objects;
        double[] values = new double[0];
        // the slot a visitor is shown
        private int at;

        public Reading() {
        }

        /** A second reading of the same slots, with a set and values of its own. */
        public Reading share() {
            Reading other = new Reading();
            other.count = count;
            other.dimension = dimension;
            other.node = node;
            other.left = left;
            other.right = right;
            other.parent = parent;
            other.mass = mass;
            other.pointIndex = pointIndex;
            other.cutDimension = cutDimension;
            other.cutValue = cutValue;
            other.lower = lower;
            other.upper = upper;
            other.range = range;
            return other;
        }

        void ensureSlots(int slots, int dim) {
            if (node.length < slots) {
                node = new int[slots];
                left = new int[slots];
                right = new int[slots];
                parent = new int[slots];
                mass = new int[slots];
                pointIndex = new int[slots];
                cutDimension = new int[slots];
                cutValue = new float[slots];
                range = new double[slots];
            }
            if (lower.length < slots * dim) {
                lower = new float[slots * dim];
                upper = new float[slots * dim];
            }
            dimension = dim;
            count = 0;
        }

        void ensureSet(int slots, int size, int valueWidth) {
            if (start.length < slots) {
                start = new int[slots];
                end = new int[slots];
            }
            if (scratch.length < size) {
                scratch = new int[size];
            }
            if (values.length < slots * valueWidth) {
                values = new double[slots * valueWidth];
            }
            width = valueWidth;
        }

        /** The number of slots; 0 for an empty tree. */
        public int getCount() {
            return count;
        }

        public int getDimension() {
            return dimension;
        }

        /** The values per slot of the last visitor. */
        public int getWidth() {
            return width;
        }

        /** The values of the last visitor, slot s at [s width, (s + 1) width). */
        public double[] getValues() {
            return values;
        }

        /** The slot's node in the node store of the tree it was read from. */
        public int node(int slot) {
            return node[slot];
        }

        public boolean isLeaf(int slot) {
            return left[slot] < 0;
        }

        public int left(int slot) {
            return left[slot];
        }

        public int right(int slot) {
            return right[slot];
        }

        /** The parent's slot; -1 at the root. */
        public int parent(int slot) {
            return parent[slot];
        }

        public int mass(int slot) {
            return mass[slot];
        }

        public int pointIndex(int slot) {
            return pointIndex[slot];
        }

        public float lower(int slot, int j) {
            return lower[slot * dimension + j];
        }

        public float upper(int slot, int j) {
            return upper[slot * dimension + j];
        }

        public double range(int slot) {
            return range[slot];
        }

        public int start(int slot) {
            return start[slot];
        }

        public int end(int slot) {
            return end[slot];
        }

        /** Whether a point goes to the left child of an internal slot. */
        public boolean goesLeft(int slot, float[] point) {
            return point[cutDimension[slot]] <= cutValue[slot];
        }

        /**
         * Routes a set through the slots alone, by their stored cuts: on the way down
         * objects[0, size) is partitioned stably, and the visitor enters every slot; on
         * the way up it accepts every slot. Every slot is visited, whether or not an
         * object reaches it.
         */
        public Reading route(int[] objects, int size, SetVisitor visitor) {
            checkArgument(visitor != null, "a visitor is needed");
            checkArgument(size == 0 || (objects != null && objects.length >= size), "incorrect set");
            ensureSet(count, size, visitor.width());
            this.objects = objects;
            if (count > 0) {
                routeSlot(0, 0, size, visitor);
            }
            return this;
        }

        private void routeSlot(int s, int from, int to, SetVisitor visitor) {
            start[s] = from;
            end[s] = to;
            int w = width;
            Arrays.fill(values, s * w, s * w + w, 0.0);
            at = s;
            visitor.enter(this, values, s * w);
            if (left[s] >= 0) {
                int write = from;
                if (to > from) {
                    int k = 0;
                    for (int j = from; j < to; j++) {
                        int v = objects[j];
                        if (visitor.goesLeft(v, cutDimension[s], cutValue[s])) {
                            objects[write++] = v;
                        } else {
                            scratch[k++] = v;
                        }
                    }
                    System.arraycopy(scratch, 0, objects, write, k);
                }
                routeSlot(left[s], from, write, visitor);
                routeSlot(right[s], write, to, visitor);
            }
            at = s;
            visitor.accept(this, values, s * w);
        }

        /**
         * The visitor's accept over the slots, children before parents, on the set last
         * read or routed; the values start at zero.
         */
        public Reading up(SetVisitor visitor) {
            ensureSet(count, 0, visitor.width());
            Arrays.fill(values, 0, count * width, 0.0);
            for (int s = count - 1; s >= 0; s--) {
                at = s;
                visitor.accept(this, values, s * width);
            }
            return this;
        }

        /**
         * The visitor's enter over the slots, parents before children, on the set last
         * read or routed; the values start at zero.
         */
        public Reading down(SetVisitor visitor) {
            ensureSet(count, 0, visitor.width());
            Arrays.fill(values, 0, count * width, 0.0);
            for (int s = 0; s < count; s++) {
                at = s;
                visitor.enter(this, values, s * width);
            }
            return this;
        }

        // ---- the slot being visited, as a Node ----

        void showSlot(int slot) {
            at = slot;
        }

        @Override
        public boolean isLeaf() {
            return left[at] < 0;
        }

        @Override
        public int pointIndex() {
            return pointIndex[at];
        }

        @Override
        public int mass() {
            return mass[at];
        }

        @Override
        public double range() {
            return range[at];
        }

        @Override
        public float lower(int j) {
            return lower[at * dimension + j];
        }

        @Override
        public float upper(int j) {
            return upper[at * dimension + j];
        }

        @Override
        public double parentRange() {
            return (parent[at] < 0) ? Double.NaN : range[parent[at]];
        }

        @Override
        public int start() {
            return start[at];
        }

        @Override
        public int end() {
            return end[at];
        }

        @Override
        public int[] objects() {
            return objects;
        }

        @Override
        public double childValue(int child, int c) {
            return values[((child == 0) ? left[at] : right[at]) * width + c];
        }

        @Override
        public double parentValue(int c) {
            return (parent[at] < 0) ? Double.NaN : values[parent[at] * width + c];
        }

        @Override
        public double siblingValue(int c) {
            int p = parent[at];
            if (p < 0) {
                return Double.NaN;
            }
            int sibling = (left[p] == at) ? right[p] : left[p];
            return values[sibling * width + c];
        }

        @Override
        public int index() {
            return at;
        }
    }
}
