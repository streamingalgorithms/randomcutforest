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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.RandomCutForest;

public class NormalizedCutTest {

    /** The blob a point came from: its largest coordinate. */
    static int blobOf(float[] p) {
        int best = 0;
        for (int j = 1; j < p.length; j++) {
            if (p[j] > p[best]) {
                best = j;
            }
        }
        return best;
    }

    /** The share of points whose cluster's majority blob is their own. */
    static double purity(float[][] points, int[] label, int k) {
        int[][] count = new int[k][3];
        for (int i = 0; i < points.length; i++) {
            count[label[i]][blobOf(points[i])]++;
        }
        int agree = 0;
        for (int[] row : count) {
            agree += Math.max(row[0], Math.max(row[1], row[2]));
        }
        return agree / (double) points.length;
    }

    @Test
    public void findsSeparatedClusters() {
        RandomCutForest forest = CutKernelTest.blobs(3000, 11);
        Partition p = forest.normalizedCut();
        assertEquals(3, p.clusters());
        float[][] references = p.kernel().points();
        assertEquals(1.0, purity(references, p.labels(), 3), 1e-12);
        Random random = new Random(23);
        float[][] fresh = new float[300][];
        for (int i = 0; i < fresh.length; i++) {
            fresh[i] = CutKernelTest.blob(i % 3, random);
        }
        assertTrue(purity(fresh, p.assign(fresh), 3) > 0.99);
    }

    @Test
    public void assignGivesReferencePointsTheirClusters() {
        RandomCutForest forest = CutKernelTest.blobs(3000, 12);
        Partition p = forest.normalizedCut();
        int[] label = p.labels(), again = p.assign(p.kernel().points());
        int same = 0;
        for (int i = 0; i < label.length; i++) {
            same += (label[i] == again[i]) ? 1 : 0;
        }
        assertTrue(same >= label.length - 1);
    }

    @Test
    public void normalizedCutMatchesTheDenseValue() {
        CutKernel kernel = CutKernelTest.kernel(Affinity.temperature(0.05));
        Partition p = new NormalizedCut().cut(kernel, 3);
        double[][] k = CutKernelTest.dense(kernel);
        int[] label = p.labels();
        double[] vol = new double[3], assoc = new double[3];
        for (int i = 0; i < label.length; i++) {
            for (int j = 0; j < label.length; j++) {
                vol[label[i]] += k[i][j];
                if (label[i] == label[j]) {
                    assoc[label[i]] += k[i][j];
                }
            }
        }
        double expected = 0;
        for (int c = 0; c < 3; c++) {
            expected += (vol[c] - assoc[c]) / vol[c];
        }
        assertEquals(expected, p.normalizedCut(), 1e-9);
    }

    @Test
    public void descentNeverRaisesTheCut() {
        CutKernel kernel = CutKernelTest.kernel(Affinity.temperature(0.05));
        double[] degree = kernel.degrees();
        Random random = new Random(31);
        for (int trial = 0; trial < 5; trial++) {
            int[] label = new int[kernel.size()];
            for (int i = 0; i < label.length; i++) {
                label[i] = random.nextInt(4);
            }
            int k = NormalizedCut.compact(label);
            double before = NormalizedCut.ncut(kernel, label, k, degree);
            NormalizedCut.descend(kernel, label, k, degree);
            double after = NormalizedCut.ncut(kernel, label, k, degree);
            assertTrue(after <= before + 1e-12, "a sweep cannot raise the cut");
        }
    }

    @Test
    public void warmCutsKeepTheirLabels() {
        RandomCutForest forest = CutKernelTest.blobs(3000, 13);
        NormalizedCut cut = new NormalizedCut();
        Random random = new Random(5);
        Partition first = cut.cut(CutKernel.of(forest, CutKernel.references(forest, 200, random), 30,
                Affinity.temperature(0.05), random));
        Random more = new Random(19);
        for (int i = 0; i < 600; i++) {
            forest.update(CutKernelTest.blob(i % 3, more));
        }
        Partition second = cut.cut(CutKernel.of(forest, CutKernel.references(forest, 200, random), 30,
                Affinity.temperature(0.05), random));
        assertEquals(3, second.clusters());
        float[][] probe = new float[90][];
        for (int i = 0; i < probe.length; i++) {
            probe[i] = CutKernelTest.blob(i % 3, more);
        }
        int[] a = first.assign(probe), b = second.assign(probe);
        int same = 0;
        for (int i = 0; i < probe.length; i++) {
            same += (a[i] == b[i]) ? 1 : 0;
        }
        assertTrue(same >= probe.length - 1, "a warm cut keeps the labels of the clusters it continues");
    }

    @Test
    public void elbowCountsTheModesBeforeTheLargestGap() {
        double[] mu = { 1.0, 0.99, 0.98, 0.5, 0.45, 0.4 };
        assertEquals(3, NormalizedCut.elbow(mu, 5));
        assertEquals(1, NormalizedCut.elbow(new double[] { 1.0, 0.5, 0.45, 0.4 }, 3));
    }
}
