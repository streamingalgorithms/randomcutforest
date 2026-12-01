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

package org.streamingalgorithms.randomcutforest.store;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;

import org.junit.jupiter.api.Test;
import org.streamingalgorithms.randomcutforest.tree.VectorSupport;

/**
 * ContextStore against the stream it stores and against a PointStore fed the
 * same operations: the points the trees see are the same, every continuation is
 * the stream that followed, maturity follows the arrivals, and the score bytes
 * follow their blocks through compaction.
 */
public class ContextStoreTest {

    /** a stream, a ContextStore and a PointStore, and the points a sampler keeps */
    static class Sim {
        final int base, shingle, horizon, capacity;
        final float[][] stream;
        final ContextStore cs;
        final PointStore ps;
        final int[] csIndex, psIndex;
        final int[] seq;
        int live = 0;
        int newest = -1;
        int compactions = 0;
        int restarts = 0;
        boolean skipped = false;

        Sim(int base, int shingle, int horizon, int capacity, int steps, long seed, boolean constant) {
            this.base = base;
            this.shingle = shingle;
            this.horizon = horizon;
            this.capacity = capacity;
            Random r = new Random(seed);
            stream = new float[steps][base];
            for (int t = 0; t < steps; t++) {
                for (int c = 0; c < base; c++) {
                    stream[t][c] = constant ? 1f : (float) (t + 0.001 * c + r.nextInt(3));
                }
            }
            cs = ContextStore.builder().dimensions(base * shingle).shingleSize(shingle).capacity(capacity)
                    .horizon(horizon).build();
            ps = PointStore.builder().dimensions(base * shingle).shingleSize(shingle).capacity(capacity)
                    .internalShinglingEnabled(true).build();
            csIndex = new int[capacity];
            psIndex = new int[capacity];
            seq = new int[capacity];
        }

        static double score(int t) {
            return 0.5 + (t % 7) * 0.4; // 0.5 to 2.9: some below 1, energies 0 to 1.9
        }

        /** one arrival; keep says whether the sampler keeps it */
        void step(int t, boolean keep, boolean shingleOnly) {
            int before = cs.startOfFreeSegment;
            Integer ci = cs.add(stream[t], t, shingleOnly);
            Integer pi = ps.add(stream[t], t, shingleOnly);
            if (cs.startOfFreeSegment < before) {
                compactions++;
            }
            assertEquals(ci == PointStore.INFEASIBLE_POINTSTORE_INDEX, pi == PointStore.INFEASIBLE_POINTSTORE_INDEX);
            if (ci == PointStore.INFEASIBLE_POINTSTORE_INDEX) {
                skipped |= shingleOnly;
                return;
            }
            newest = t;
            cs.setNewestScore(score(t));
            // a shingle written whole (not as one new block) is recorded as a break
            if (t >= 2 * shingle && !skipped
                    && (cs.blockByte[cs.startOfFreeSegment / base - shingle] & ContextStore.RUN_START) != 0) {
                restarts++;
            }
            if (keep && live < capacity - 1) {
                csIndex[live] = ci;
                psIndex[live] = pi;
                seq[live] = t;
                live++;
            } else {
                cs.decrementRefCount(ci);
                ps.decrementRefCount(pi);
            }
        }

        void evict(int j) {
            cs.decrementRefCount(csIndex[j]);
            ps.decrementRefCount(psIndex[j]);
            live--;
            csIndex[j] = csIndex[live];
            psIndex[j] = psIndex[live];
            seq[j] = seq[live];
        }

        float[] shingleAt(int t) {
            float[] s = new float[base * shingle];
            for (int b = 0; b < shingle; b++) {
                System.arraycopy(stream[t - shingle + 1 + b], 0, s, b * base, base);
            }
            return s;
        }

        /** every kept point; breakAt is the last block before a skipped one, or -1 */
        void check(int breakAt) {
            float[] cont = new float[horizon * base];
            for (int j = 0; j < live; j++) {
                int t = seq[j];
                assertArrayEquals(ps.getNumericVector(psIndex[j]), cs.getNumericVector(csIndex[j]));
                assertArrayEquals(shingleAt(t), cs.getNumericVector(csIndex[j]));
                assertEquals(t, (int) cs.getSequence(csIndex[j]));
                assertTrue(cs.isLive(csIndex[j]));
                int end = (breakAt >= 0 && t <= breakAt) ? breakAt : newest;
                int expected = Math.min(horizon, end - t);
                int steps = cs.availableSteps(csIndex[j]);
                assertEquals(expected, steps, "available steps of the point at " + t);
                assertEquals(steps == horizon, cs.isMature(csIndex[j]));
                cs.getContinuationInto(csIndex[j], steps, cont, 0);
                for (int k = 0; k < steps; k++) {
                    for (int c = 0; c < base; c++) {
                        assertEquals(stream[t + 1 + k][c], cs.continuationAt(csIndex[j], k, c));
                        assertEquals(stream[t + 1 + k][c], cont[k * base + c]);
                    }
                    assertEquals(ContextStore.decodeEnergy(ContextStore.encodeEnergy(score(t + 1 + k))),
                            cs.markEnergy(csIndex[j], k), 1e-12);
                }
            }
        }
    }

    @Test
    public void continuationsAreTheStreamThroughCompaction() {
        for (long seed = 0; seed < 5; seed++) {
            Sim sim = new Sim(2, 4, 3, 64, 4000, seed, false);
            Random r = new Random(100 + seed);
            for (int t = 0; t < 4000; t++) {
                sim.step(t, r.nextDouble() < 0.3, false);
                if (sim.live > 0 && r.nextDouble() < 0.3) {
                    sim.evict(r.nextInt(sim.live));
                }
                if (t % 97 == 0) {
                    sim.check(-1);
                }
            }
            sim.check(-1);
            assertTrue(sim.compactions > 0, "the run must compact");
            // with the newest values kept, every shingle after the first is written
            // as one block: no break is recorded where the stream did not break
            assertEquals(0, sim.restarts, "shingles written whole");
        }
    }

    @Test
    public void isolatedPointsFitTheLargestStore() {
        // the sampler keeps every 37th shingle until full and then replaces the
        // oldest: every live point stands alone with its continuation
        Sim sim = new Sim(1, 8, 12, 32, 20000, 7, false);
        for (int t = 0; t < 20000; t++) {
            if (t % 37 == 0 && sim.live == sim.capacity - 1) {
                int oldest = 0;
                for (int j = 1; j < sim.live; j++) {
                    if (sim.seq[j] < sim.seq[oldest]) {
                        oldest = j;
                    }
                }
                sim.evict(oldest);
            }
            sim.step(t, t % 37 == 0, false);
        }
        sim.check(-1);
        assertTrue(sim.compactions > 0, "the run must compact");
        assertEquals(0, sim.restarts, "shingles written whole");
        assertTrue(sim.cs.currentStoreCapacity <= ContextStore.maxStorePoints(32, 8, 12));
    }

    @Test
    public void aSkippedBlockEndsTheContinuations() {
        for (boolean constant : new boolean[] { false, true }) {
            Sim sim = new Sim(2, 3, 4, 64, 40, 3, constant);
            for (int t = 0; t < 40; t++) {
                sim.step(t, true, t == 20);
            }
            sim.check(19);
        }
    }

    @Test
    public void immatureContextsMatureInPlace() {
        Sim sim = new Sim(3, 5, 6, 16, 60, 11, false);
        for (int t = 0; t < 60; t++) {
            sim.step(t, true, false);
            sim.check(-1);
            if (sim.live == sim.capacity - 1) {
                sim.evict(0);
            }
        }
        boolean someMature = false;
        for (int j = 0; j < sim.live; j++) {
            someMature |= sim.cs.isMature(sim.csIndex[j]);
        }
        assertTrue(someMature);
    }

    // Two distances of the same arithmetic: on the scalar path they agree bit for
    // bit, but the Vector API leaves the order of a float lane sum unspecified, and
    // where the compiled order differs from the interpreted one (on ARM, say) two
    // calls can differ in the last bits of float precision
    static void assertSameDistance(double expected, double actual) {
        assertEquals(expected, actual, 1e-6 * Math.max(1, Math.abs(expected)));
    }

    @Test
    public void theBatchReadsAgreeWithThePointByPointOnes() {
        // a shingle of 48 values takes the vector path of the distances where it exists
        Sim sim = new Sim(2, 24, 5, 64, 300, 13, false);
        for (int t = 0; t < 300; t++) {
            sim.step(t, true, false);
            if (sim.live == sim.capacity - 1) {
                sim.evict(t % sim.live);
            }
        }
        ContextStore cs = sim.cs;
        int[] mature = new int[sim.live];
        int n = 0;
        for (int j = 0; j < sim.live; j++) {
            assertEquals(cs.isLive(sim.csIndex[j]) && cs.isMature(sim.csIndex[j]), cs.hasContinuation(sim.csIndex[j]));
            if (cs.hasContinuation(sim.csIndex[j])) {
                mature[n++] = sim.csIndex[j];
            }
        }
        assertTrue(n > 10);
        Random r = new Random(5);
        float[] query = new float[cs.getDimensions()];
        for (int i = 0; i < query.length; i++) {
            query[i] = (float) (150 + 50 * r.nextGaussian());
        }
        double[] l1 = new double[n], l2 = new double[n], energy = new double[n], weights = new double[n];
        cs.distancesInto(query, mature, n, l1, l2);
        cs.markEnergySumsInto(mature, n, cs.getHorizon() - 1, energy);
        int length = cs.getHorizon() * cs.getBaseDimension();
        double[] first = new double[length], second = new double[length];
        double[] expectFirst = new double[length], expectSecond = new double[length];
        float[] cont = new float[length];
        double expectTotal = 0;
        for (int k = 0; k < n; k++) {
            float[] point = cs.getNumericVector(mature[k]);
            assertSameDistance(VectorSupport.L1distance(query, point), l1[k]);
            assertSameDistance(VectorSupport.L2distance(query, point), Math.sqrt(l2[k]));
            assertEquals(cs.markEnergySum(mature[k], cs.getHorizon() - 1), energy[k], 0);
            weights[k] = r.nextDouble();
            expectTotal += weights[k];
            cs.getContinuationInto(mature[k], cs.getHorizon(), cont, 0);
            for (int j = 0; j < length; j++) {
                double wy = weights[k] * cont[j];
                expectFirst[j] += wy;
                expectSecond[j] += wy * cont[j];
            }
        }
        assertEquals(expectTotal, cs.weightedSums(mature, weights, n, cs.getHorizon(), first, second), 0);
        for (int j = 0; j < length; j++) {
            assertEquals(expectFirst[j], first[j], 0);
            assertEquals(expectSecond[j], second[j], 0);
        }
    }

    @Test
    public void theKernelsAtOffsetsAreTheKernels() {
        Random r = new Random(3);
        for (int d : new int[] { 1, 3, 7, 8, 17, 48, 61, 130 }) {
            float[] a = new float[d], b = new float[d + 5];
            for (int i = 0; i < d; i++) {
                a[i] = (float) r.nextGaussian();
            }
            for (int i = 0; i < b.length; i++) {
                b[i] = (float) r.nextGaussian();
            }
            float[] bAt = java.util.Arrays.copyOfRange(b, 5, 5 + d);
            float[] b0 = java.util.Arrays.copyOf(b, d);
            assertSameDistance(VectorSupport.L1distance(a, b0), VectorSupport.L1distance(a, 0, b, 0, d));
            assertSameDistance(VectorSupport.L1distance(a, bAt), VectorSupport.L1distance(a, 0, b, 5, d));
            assertSameDistance(VectorSupport.L2distance(a, b0), Math.sqrt(VectorSupport.L2squared(a, 0, b, 0, d)));
            assertSameDistance(VectorSupport.L2distance(a, bAt), Math.sqrt(VectorSupport.L2squared(a, 0, b, 5, d)));
        }
    }

    @Test
    public void energyCodes() {
        assertEquals(0, ContextStore.encodeEnergy(0.7));
        assertEquals(0, ContextStore.encodeEnergy(Double.NaN));
        assertEquals(16, ContextStore.encodeEnergy(2.0));
        assertEquals(ContextStore.ENERGY_MASK, ContextStore.encodeEnergy(100));
        assertEquals(ContextStore.MAX_ENERGY, ContextStore.decodeEnergy(ContextStore.encodeEnergy(100)), 0);
        assertFalse(ContextStore.decodeEnergy(ContextStore.RUN_START) != 0);
    }

    @Test
    public void builderChecks() {
        assertThrows(IllegalArgumentException.class, () -> ContextStore.builder().dimensions(8).shingleSize(4)
                .capacity(16).internalShinglingEnabled(false).build());
        assertThrows(IllegalArgumentException.class, () -> ContextStore.builder().dimensions(8).shingleSize(4)
                .capacity(16).internalRotationEnabled(true).build());
        assertThrows(IllegalArgumentException.class,
                () -> ContextStore.builder().dimensions(8).shingleSize(4).capacity(16).horizon(0).build());
        ContextStore cs = ContextStore.builder().dimensions(8).shingleSize(4).capacity(16).horizon(2).build();
        assertThrows(IllegalArgumentException.class, () -> cs.add(new float[8], 0, false));
        assertThrows(IllegalStateException.class, () -> cs.setNewestScore(2));
    }
}