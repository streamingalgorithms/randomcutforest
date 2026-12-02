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

import static org.streamingalgorithms.randomcutforest.examples.warmcuts.WarmCuts.*;

import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.util.Arrays;
import java.util.Random;

/**
 * What a run measures and prints: the per-frame comparison of the two
 * clusterings, the reference-set and collusive-cut tallies, and the clock.
 */
final class Tallies {
    private Tallies() {
    }

    /** Per-frame comparison of the two clusterings. */
    static final class Score {
        int frames, cutExact, cureExact, both, cutLower, cutEqual;
        double cutK, cureK, cutNcut, cureNcut, cutAgree, cureAgree, cutAgreeAll, cureAgreeAll;

        void add(int kCut, double nCut, double aCut, int kCure, double nCure, double aCure) {
            frames++;
            cutK += kCut;
            cureK += kCure;
            cutAgreeAll += aCut;
            cureAgreeAll += aCure;
            if (kCut == BLADES) {
                cutExact++;
            }
            if (kCure == BLADES) {
                cureExact++;
            }
            if (kCut == BLADES && kCure == BLADES) {
                both++;
                cutNcut += nCut;
                cureNcut += nCure;
                cutAgree += aCut;
                cureAgree += aCure;
                if (Math.abs(nCut - nCure) <= 1e-9 * Math.max(nCut, nCure)) {
                    cutEqual++;
                } else if (nCut < nCure) {
                    cutLower++;
                }
            }
        }

        void print() {
            if (frames == 0) {
                return;
            }
            System.out.printf("forest cut: %.1f%% of %d frames returned exactly %d clusters, average %.2f%n",
                    100.0 * cutExact / frames, frames, BLADES, cutK / frames);
            System.out.printf("CURE      : %.1f%% of %d frames returned exactly %d clusters, average %.2f%n",
                    100.0 * cureExact / frames, frames, BLADES, cureK / frames);
            System.out.printf("agreement with the blades over all frames: cut %.4f, CURE %.4f%n", cutAgreeAll / frames,
                    cureAgreeAll / frames);
            if (both > 0) {
                System.out.printf(
                        "on the %d frames where both returned %d: forest Ncut cut %.4f, CURE %.4f (cut lower on %.1f%%); agreement cut %.4f, CURE %.4f%n",
                        both, BLADES, cutNcut / both, cureNcut / both, 100.0 * cutLower / both, cutAgree / both,
                        cureAgree / both);
                System.out.printf(
                        "  the cut's Ncut against CURE's on those frames: lower on %d, equal on %d, higher on %d%n",
                        cutLower, cutEqual, both - cutLower - cutEqual);
            }
        }
    }

    /**
     * The frames cut with one kind of reference set, for the measurement of the
     * two.
     */
    static final class ReferenceTally {
        private final String name;
        private int frames, atTruth, moved;
        private double ncut, sweeps, agreement, millis;

        ReferenceTally(String name) {
            this.name = name;
        }

        void add(boolean atTruth, double ncut, int sweeps, double agreement, long nanos) {
            frames++;
            this.atTruth += atTruth ? 1 : 0;
            this.ncut += ncut;
            this.sweeps += sweeps;
            this.moved += (sweeps > 0) ? 1 : 0;
            this.agreement += agreement;
            this.millis += nanos / 1e6;
        }

        void print() {
            if (frames > 0) {
                System.out.printf(
                        "references %-10s %3d frames: %5.1f%% with %d clusters, agreement %.3f, Ncut %.3f, "
                                + "%.2f sweeps, %.1f ms to route and cut%n",
                        name, frames, 100.0 * atTruth / frames, BLADES, agreement / frames, ncut / frames,
                        sweeps / frames, millis / frames);
                System.out.printf("  the descent moved references on %d of the %d frames%n", moved, frames);
            }
        }

        /**
         * The slow reference set: `count` distinct points of the data, by index. Each
         * frame a share `refresh` of them (at least one when refresh is positive) is
         * replaced by points not in the set; replaced marks which. A null or mis-sized
         * set is drawn whole.
         */
        static int[] refresh(int[] id, boolean[] replaced, int size, double refresh, Random random) {
            int count = replaced.length;
            boolean[] used = new boolean[size];
            if (id == null || id.length != count) {
                id = new int[count];
                Arrays.fill(replaced, true);
                for (int u = 0; u < count; u++) {
                    int next = random.nextInt(size);
                    while (used[next]) {
                        next = random.nextInt(size);
                    }
                    used[next] = true;
                    id[u] = next;
                }
                return id;
            }
            for (int i : id) {
                used[i] = true;
            }
            int swaps = (refresh > 0 && count < size) ? Math.max(1, (int) Math.round(refresh * count)) : 0;
            for (int q = 0; q < swaps; q++) {
                int u = random.nextInt(count), next = random.nextInt(size);
                while (used[next]) {
                    next = random.nextInt(size);
                }
                used[next] = true; // the point leaving stays out for this frame
                id[u] = next;
                replaced[u] = true;
            }
            return id;
        }
    }

    /** The collusive cut over the run. */
    static final class CollusiveTally {
        private int frames, withProposal, withApproval;
        private double positive, mean, proposing, approved, bestGain;

        void add(Snapshot.Collusive c) {
            if (c == null) {
                return;
            }
            frames++;
            double sum = 0;
            int above = 0;
            for (double v : c.cc) {
                sum += v;
                above += (v > 1e-12) ? 1 : 0;
            }
            positive += (double) above / c.cc.length;
            mean += sum / c.cc.length;
            proposing += c.proposing;
            approved += c.approved;
            withProposal += (c.proposing > 0) ? 1 : 0;
            if (c.approved > 0) {
                withApproval++;
                bestGain += c.bestGain;
            }
        }

        void print() {
            if (frames == 0) {
                return;
            }
            System.out.printf(
                    "collusive cut over %d frames: %.1f%% of the reference points positive, mean %.2e; per frame "
                            + "%.1f trees propose a block and the pooled cut approves %.1f; %d frames with an "
                            + "approved block%s%n",
                    frames, 100 * positive / frames, mean / frames, proposing / frames, approved / frames, withApproval,
                    (withApproval > 0) ? String.format(", mean pooled gain of the best %.2e", bestGain / withApproval)
                            : "");
        }
    }

    /**
     * Time and bytes allocated on this thread over the stretches between start and
     * stop. A collection lands on whichever stage happens to trigger it, and
     * visitors that the library does not reuse allocate, so wall time alone is
     * unfair to the stage that runs after an allocating one; the bytes a stage
     * allocates are its own.
     */
    static final class Clock {
        private static final com.sun.management.ThreadMXBean THREADS = (com.sun.management.ThreadMXBean) ManagementFactory
                .getThreadMXBean();
        private long nanos, bytes, t0, b0;

        void start() {
            b0 = THREADS.getCurrentThreadAllocatedBytes();
            t0 = System.nanoTime();
        }

        void stop() {
            nanos += System.nanoTime() - t0;
            bytes += THREADS.getCurrentThreadAllocatedBytes() - b0;
        }

        String per(int frames) {
            return String.format("%.1f ms %.1f MB", nanos / 1e6 / frames, bytes / 1e6 / frames);
        }

        static long collectionMillis() {
            long sum = 0;
            for (GarbageCollectorMXBean gc : ManagementFactory.getGarbageCollectorMXBeans()) {
                sum += Math.max(0, gc.getCollectionTime());
            }
            return sum;
        }
    }

    /**
     * Where the points assigned to the wrong blade lie: their distance from the
     * star's centre in the first two coordinates, against that of all points.
     */
    static final class Disagreements {
        static final double[] RADII = { 2, 3 };
        private final String title;
        private final String[] names;
        private final long[][] wrongWithin;
        private final long[] wrong;
        private final long[] allWithin = new long[RADII.length];
        private long all;

        Disagreements(String title, String... names) {
            this.title = title;
            this.names = names;
            wrongWithin = new long[names.length][RADII.length];
            wrong = new long[names.length];
        }

        /**
         * The frame's points, then each method's labels and cluster count, in the order
         * of the names.
         */
        void add(float[][] frame, int[] truth, Object... labelsAndCounts) {
            for (float[] p : frame) {
                double r = Math.hypot(p[0], p[1]);
                all++;
                for (int j = 0; j < RADII.length; j++) {
                    allWithin[j] += (r < RADII[j]) ? 1 : 0;
                }
            }
            for (int m = 0; m < names.length; m++) {
                int[] label = (int[]) labelsAndCounts[2 * m];
                int k = (Integer) labelsAndCounts[2 * m + 1];
                int[] blade = Display.Blades.match(label, k, truth, BLADES);
                for (int i = 0; i < frame.length; i++) {
                    boolean right = label[i] >= 0 && label[i] < k && blade[label[i]] == truth[i];
                    if (!right) {
                        wrong[m]++;
                        double r = Math.hypot(frame[i][0], frame[i][1]);
                        for (int j = 0; j < RADII.length; j++) {
                            wrongWithin[m][j] += (r < RADII[j]) ? 1 : 0;
                        }
                    }
                }
            }
        }

        void print() {
            if (all == 0) {
                return;
            }
            StringBuilder line = new StringBuilder(String.format(
                    "points off their blade %s, by distance from the centre (of all points %.1f%% within %.0f, %.1f%% within %.0f):",
                    title, 100.0 * allWithin[0] / all, RADII[0], 100.0 * allWithin[1] / all, RADII[1]));
            for (int m = 0; m < names.length; m++) {
                line.append(String.format(" %s %.4f of points, %.1f%% of them within %.0f and %.1f%% within %.0f;",
                        names[m], (double) wrong[m] / all, 100.0 * wrongWithin[m][0] / Math.max(1, wrong[m]), RADII[0],
                        100.0 * wrongWithin[m][1] / Math.max(1, wrong[m]), RADII[1]));
            }
            System.out.println(line.substring(0, line.length() - 1));
        }
    }
}
