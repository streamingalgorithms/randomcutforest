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

package org.streamingalgorithms.randomcutforest.cut;

import static org.streamingalgorithms.randomcutforest.CommonUtils.checkArgument;

import org.streamingalgorithms.randomcutforest.tree.SetVisitor;

/**
 * The affinity of two points that part at a slot of a tree, one value per slot:
 * one at a leaf, and never smaller at a child than at its parent, so that a
 * tree's affinity is a nonnegative sum of blocks, one per slot (see
 * {@link CutKernel}). Other per-slot values are allowed: the kernel's passes
 * are exact for any, but its matrix is then a signed sum of blocks.
 */
public interface Affinity {

    /**
     * The affinities of the slots of one tree.
     *
     * @param tree      the tree's slots, in pre-order
     * @param rootRange the median root range of the trees the kernel reads, the
     *                  scale a temperature is a fraction of
     * @return one value per slot
     */
    double[] of(SetVisitor.Reading tree, double rootRange);

    /**
     * The temperature h that exp(-R/h) uses, given the median root range; NaN for
     * an affinity without one. Insertion rows need it.
     */
    default double scale(double rootRange) {
        return Double.NaN;
    }

    /**
     * exp(-R/h): R the sum of the widths of the slot's box, and the temperature h
     * the given fraction of the median root range. The Gibbs weight of the box at
     * temperature h.
     */
    static Affinity temperature(double fraction) {
        checkArgument(fraction > 0, "the temperature must be positive");
        return new Affinity() {
            @Override
            public double[] of(SetVisitor.Reading tree, double rootRange) {
                double h = scale(rootRange);
                double[] phi = new double[tree.getCount()];
                for (int s = 0; s < phi.length; s++) {
                    phi[s] = tree.isLeaf(s) ? 1 : Math.exp(-tree.range(s) / h);
                }
                return phi;
            }

            @Override
            public double scale(double rootRange) {
                return fraction * Math.max(rootRange, 1e-300);
            }
        };
    }

    /**
     * The probability that a random-cut descent has cut the slot's region off
     * before it arrives: one less the product, over the slots u above, of one less
     * the share of u's range that lies between its children's boxes. Free of any
     * scale.
     */
    static Affinity isolation() {
        return (tree, rootRange) -> {
            int count = tree.getCount(), d = tree.getDimension();
            double[] phi = new double[count], survival = new double[count];
            if (count > 0) {
                survival[0] = 1;
            }
            for (int s = 0; s < count; s++) {
                if (tree.isLeaf(s)) {
                    phi[s] = 1;
                    continue;
                }
                phi[s] = 1 - survival[s];
                int l = tree.left(s), r = tree.right(s);
                double gap = 0;
                for (int j = 0; j < d; j++) {
                    gap += Math.max(0,
                            Math.max(tree.lower(r, j) - tree.upper(l, j), tree.lower(l, j) - tree.upper(r, j)));
                }
                double q = (tree.range(s) > 0) ? gap / tree.range(s) : 0;
                survival[l] = survival[s] * (1 - q);
                survival[r] = survival[s] * (1 - q);
            }
            return phi;
        };
    }
}
