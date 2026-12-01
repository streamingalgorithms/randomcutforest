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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.RandomCutForest;
import org.streamingalgorithms.randomcutforest.returntypes.Escape;
import org.streamingalgorithms.randomcutforest.returntypes.LocalGeometryConfig;
import org.streamingalgorithms.randomcutforest.tree.TreeReferenceSums;

/**
 * The escape visitor's extra readings (ALOFT's box, the mass scale, the
 * diffusion paths) and the routed rows of reference sums, with and without
 * per-point scales.
 */
public class EscapeExtrasTest {

    private static final int DIMENSIONS = 4;

    private static float[] point(Random random, double shift) {
        float[] p = new float[DIMENSIONS];
        for (int j = 0; j < DIMENSIONS; j++) {
            p[j] = (float) (random.nextGaussian() * (j < 2 ? 3 : 0.3) + shift);
        }
        return p;
    }

    private static RandomCutForest forest(double cacheFraction) {
        RandomCutForest forest = RandomCutForest.builder().numberOfTrees(20).sampleSize(128).dimensions(DIMENSIONS)
                .randomSeed(17).boundingBoxCacheFraction(cacheFraction).storeSequenceIndexesEnabled(true).build();
        Random random = new Random(3);
        for (int i = 0; i < 2000; i++) {
            forest.update(point(random, 0));
        }
        return forest;
    }

    private static float[][] queries(int n) {
        Random random = new Random(9);
        float[][] q = new float[n][];
        for (int i = 0; i < n; i++) {
            q[i] = point(random, (i % 4 == 0) ? 15 : 0);
        }
        return q;
    }

    private static List<Escape> read(RandomCutForest forest, float[][] q, EscapeVisitor.Extras extras) {
        return forest.traverseForest(q, EscapeVisitor.factory(LocalGeometryConfig.DEFAULT, null, 0, extras),
                Escape::merge, e -> e);
    }

    @Test
    public void extrasAreOffByDefault() {
        Escape plain = forest(1.0).getEscape(new float[] { 5, -5, 0, 0 });
        assertFalse(plain.hasAloft());
        assertFalse(plain.hasMassScale());
        assertFalse(plain.hasPaths());
        assertEquals(0.0, plain.getGaugedDiffusion(), 0.0);
        assertThrows(IllegalArgumentException.class, () -> new EscapeVisitor.Extras(-1, false, 0, false));
    }

    @Test
    public void extrasLeaveTheDefaultReadings() {
        for (double cache : new double[] { 1.0, 0.0 }) {
            RandomCutForest forest = forest(cache);
            float[][] q = queries(40);
            List<Escape> plain = read(forest, q, EscapeVisitor.Extras.NONE);
            List<Escape> extra = read(forest, q, new EscapeVisitor.Extras(30, false, 10, true));
            for (int i = 0; i < q.length; i++) {
                Escape a = plain.get(i), b = extra.get(i);
                assertEquals(a.getTreeCount(), b.getTreeCount());
                assertEquals(a.getCodisplacement(), b.getCodisplacement(), 1e-9 * (1 + a.getCodisplacement()));
                assertEquals(a.getRangeEscape(), b.getRangeEscape(), 1e-9);
                assertEquals(a.getExit(), b.getExit(), 1e-9);
                assertEquals(a.getPassageMass(), b.getPassageMass(), 1e-9 * a.getPassageMass());
                for (int f = 0; f < 2 * DIMENSIONS; f++) {
                    assertEquals(a.getCutGap(f), b.getCutGap(f), 1e-9 * (1 + a.getCutGap(f)));
                }
            }
        }
    }

    @Test
    public void extraReadingsAreInRange() {
        RandomCutForest forest = forest(1.0);
        float[][] q = queries(40);
        List<Escape> small = read(forest, q, new EscapeVisitor.Extras(20, false, 5, true));
        List<Escape> large = read(forest, q, new EscapeVisitor.Extras(0, true, 60, false));
        double far = 0, near = 0;
        for (int i = 0; i < q.length; i++) {
            Escape e = small.get(i);
            assertTrue(e.hasAloft() && e.hasMassScale() && e.hasPaths());
            double diffusion = e.getGaugedDiffusion();
            assertTrue(diffusion >= 0 && diffusion <= 1 + 1e-12, "diffusion " + diffusion);
            assertTrue(e.getAloftInfiniteShare() >= 0 && e.getAloftInfiniteShare() <= 1);
            double faces = 0;
            for (int j = 0; j < DIMENSIONS; j++) {
                assertTrue(e.getAloftWidthWith(j) >= e.getAloftWidthWithout(j));
                faces += e.getFaceTerm(j) + e.getFaceTerm(DIMENSIONS + j);
            }
            assertTrue(faces >= 0);
            // nested boxes: the scale at the larger mass is no smaller, in every tree
            Escape l = large.get(i);
            assertFalse(l.hasPaths());
            assertTrue(l.getMassScale() >= e.getMassScale() - 1e-6, l.getMassScale() + " < " + e.getMassScale());
            if (i % 4 == 0) {
                far += e.getAloft();
            } else {
                near += e.getAloft();
            }
        }
        assertTrue(far / 10 > near / 30, "far " + far / 10 + " near " + near / 30);
    }

    @Test
    public void mergeKeepsTheExtras() {
        RandomCutForest forest = forest(1.0);
        float[][] q = queries(4);
        Escape e = read(forest, q, new EscapeVisitor.Extras(20, false, 5, true)).get(0);
        Escape twice = Escape.merge(e.copy(), e);
        assertEquals(2 * e.getTreeCount(), twice.getTreeCount());
        assertEquals(e.getAloft(), twice.getAloft(), 1e-12);
        assertEquals(e.getMassScale(), twice.getMassScale(), 1e-12);
        assertEquals(e.getGaugedDiffusion(), twice.getGaugedDiffusion(), 1e-12);
        for (int f = 0; f < 2 * DIMENSIONS; f++) {
            assertEquals(e.getFaceTerm(f), twice.getFaceTerm(f), 1e-12);
            assertEquals(e.getFaceGap(f), twice.getFaceGap(f), 1e-12);
        }
    }

    private static ReferenceSums sums(RandomCutForest forest, double h) {
        return TreeReferenceSums.build(forest, 2, h, false, (sequence, into) -> {
            into[0] = 1;
            into[1] = sequence % 3;
            return true;
        });
    }

    private static double[] routed(ReferenceSums sums, float[][] q, double[] rate) {
        int m = sums.getColumns(), trees = sums.getTreeCount();
        double[] out = new double[q.length * m];
        for (int t = 0; t < trees; t++) {
            sums.addRoutedRows(t, q, rate, out);
        }
        for (int i = 0; i < out.length; i++) {
            out[i] /= trees;
        }
        return out;
    }

    @Test
    public void routedRowsAgreeWithTheWalk() {
        RandomCutForest forest = forest(1.0);
        double h = 0.1 * TreeReferenceSums.medianRootRange(forest);
        ReferenceSums sums = sums(forest, h);
        float[][] q = queries(30);
        List<Escape> walked = forest.getEscape(q, sums);
        double[] rows = routed(sums, q, null);
        for (int i = 0; i < q.length; i++) {
            for (int c = 0; c < 2; c++) {
                double expected = walked.get(i).getRow(c);
                assertEquals(expected, rows[i * 2 + c], 1e-9 * (1 + expected));
            }
        }
        assertFalse(sums.hasRates());
        assertThrows(IllegalArgumentException.class, () -> sums.addRoutedRows(0, q, new double[q.length], rows));
    }

    @Test
    public void uniformRatesGiveTheSameRows() {
        RandomCutForest forest = forest(1.0);
        double h = 0.1 * TreeReferenceSums.medianRootRange(forest);
        ReferenceSums sums = sums(forest, h);
        int trees = sums.getTreeCount(), m = sums.getColumns();
        double rate = 0.5 / h;
        // ranges from phi = exp(-range / h); each child's columns at its parent's
        // range and the common rate
        double[][] range = new double[trees][], scaled = new double[trees][];
        for (int t = 0; t < trees; t++) {
            int slots = sums.left[t].length;
            range[t] = new double[slots];
            scaled[t] = new double[slots * m];
            for (int s = 0; s < slots; s++) {
                range[t][s] = -h * Math.log(sums.phi[t][s]);
            }
            for (int s = 0; s < slots; s++) {
                if (sums.left[t][s] < 0) {
                    continue;
                }
                for (int child : new int[] { sums.left[t][s], sums.right[t][s] }) {
                    int v = sums.node[t][child];
                    for (int c = 0; v >= 0 && c < m; c++) {
                        scaled[t][child * m + c] = sums.sums[t][v * m + c] * Math.exp(-range[t][s] * rate);
                    }
                }
            }
        }
        ReferenceSums withRates = sums.withRates(range, scaled);
        assertTrue(withRates.hasRates());
        float[][] q = queries(30);
        double[] qRate = new double[q.length];
        java.util.Arrays.fill(qRate, rate);
        double[] plain = routed(sums, q, null), byRate = routed(withRates, q, qRate);
        for (int i = 0; i < plain.length; i++) {
            assertEquals(plain[i], byRate[i], 1e-9 * (1 + plain[i]));
        }
        assertThrows(IllegalArgumentException.class,
                () -> TreeReferenceSums.build(forest, 1, h, true, (s, into) -> true).withRates(range, scaled));
    }
}
