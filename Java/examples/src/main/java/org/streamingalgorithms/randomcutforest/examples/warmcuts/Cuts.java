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

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import org.streamingalgorithms.randomcutforest.cut.NormalizedCut;
import org.streamingalgorithms.randomcutforest.cut.Partition;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Display.Blades;
import org.streamingalgorithms.randomcutforest.examples.warmcuts.Tallies.Clock;

/**
 * One frame's cut, the library's {@link NormalizedCut} of the frame's
 * {@link Snapshot}: its clusters, its spectrum, and the clusters'
 * representatives.
 */
final class Cuts {
    Partition partition;
    int k; // clusters found
    int elbow; // modes before the largest ratio of relaxed cuts
    double jump; // that ratio
    int candidate; // the modes before the largest ratio, even when it is too small to count as a
                   // gap
    double[] mu;
    double[] degree;
    int[] label; // reference point -> cluster, persistent across frames
    int[] color; // cluster -> palette index
    double ncut;
    int sweeps;
    Snapshot.Collusive collusive; // of the cut's partition; null when not read
    double[][][] reps; // cluster -> representatives
    double[][] repWeight; // cluster -> share of the cluster each stands for
    double[][] basis; // reference point -> eigenvector rows of D^-1/2 W D^-1/2, slowest first
    int dim; // eigenvectors in the spectral start

    String representativeCounts() {
        StringBuilder s = new StringBuilder("[");
        for (int c = 0; c < k; c++) {
            s.append(c == 0 ? "" : ",").append(reps[c].length);
        }
        return s.append("]").toString();
    }

    /**
     * A piece of a cluster: its points (as numbered in the frame's snapshot) and
     * their snapshot.
     */
    static final class Piece {
        final int[] members;
        final Snapshot sub;
        double[] degree; // within the piece
        int[] split; // the best two-way cut found, or null
        double splitNcut = Double.POSITIVE_INFINITY;

        Piece(Snapshot snap, int[] members) {
            this.members = members;
            this.sub = snap.restrict(members);
        }
    }

    /**
     * The library's warm cut, frame after frame: each reference point starts from
     * the eigenvector row of the nearest reference point of the last frame, and the
     * clusters keep their labels, which are their colours.
     */
    static final class Warm {
        private final NormalizedCut cut = new NormalizedCut(K_MAX);
        private final Map<Integer, Integer> count = new HashMap<>(); // colour -> representatives last frame

        Cuts solve(Snapshot snap) {
            Partition p = cut.cut(snap.kernel);
            Cuts cuts = new Cuts();
            cuts.partition = p;
            cuts.k = p.clusters();
            cuts.label = p.labels();
            cuts.ncut = p.normalizedCut();
            cuts.sweeps = p.sweeps();
            cuts.mu = p.eigenvalues();
            cuts.degree = p.degrees();
            cuts.basis = p.embedding();
            cuts.dim = cuts.elbow = p.modes();
            int best = 1;
            for (int i = 2; i <= Math.min(K_MAX, cuts.mu.length - 1); i++) {
                double jump = Math.max(0, 1 - cuts.mu[i]) / Math.max(Math.max(0, 1 - cuts.mu[i - 1]), 1e-12);
                if (jump > cuts.jump) {
                    cuts.jump = jump;
                    best = i;
                }
            }
            cuts.candidate = best;
            cuts.color = new int[cuts.k];
            for (int c = 0; c < cuts.k; c++) {
                cuts.color[c] = c;
            }
            // representatives: recursive two-way cuts of each cluster
            cuts.reps = new double[cuts.k][][];
            cuts.repWeight = new double[cuts.k][];
            Map<Integer, Integer> nextCount = new HashMap<>();
            for (int c = 0; c < cuts.k; c++) {
                List<Integer> list = new ArrayList<>();
                for (int j = 0; j < snap.n; j++) {
                    if (cuts.label[j] == c) {
                        list.add(j);
                    }
                }
                int[] members = list.stream().mapToInt(Integer::intValue).toArray();
                Integer before = count.get(c);
                List<Piece> pieces = pieces(snap, members, before == null ? 1 : before);
                nextCount.put(c, pieces.size());
                representatives(snap, pieces, members.length, c, cuts);
            }
            count.clear();
            count.putAll(nextCount);
            return cuts;
        }
    }

    /**
     * The Nystrom extension beside the cut: each frame the star's points are
     * assigned by the extended spectral start and by the descent rule, against the
     * same blades. On the reference points the Nystrom partition is the spectral
     * start, whose cut is the Ncut before the descent; every REPORT_EVERY frames
     * the reference points are also routed as if new, a check that the extension
     * reproduces the start.
     */
    static final class Nystrom {
        int frames, five, checks;
        double agreeAll, cutAgreeAll, agree, cutAgree, same, check;

        void add(Cuts cuts, int[] fanCut, int[] fanNystrom, int[] referenceNystrom, int[] truth) {
            frames++;
            double a = Blades.agreement(fanNystrom, cuts.k, truth, BLADES);
            double b = Blades.agreement(fanCut, cuts.k, truth, BLADES);
            agreeAll += a;
            cutAgreeAll += b;
            if (cuts.k == BLADES) {
                five++;
                agree += a;
                cutAgree += b;
                int matched = 0;
                for (int x = 0; x < fanCut.length; x++) {
                    if (fanCut[x] == fanNystrom[x]) {
                        matched++;
                    }
                }
                same += (double) matched / Math.max(1, fanCut.length);
            }
            if (referenceNystrom != null && cuts.k > 1) {
                int matched = 0;
                for (int i = 0; i < referenceNystrom.length; i++) {
                    if (referenceNystrom[i] == cuts.label[i]) {
                        matched++;
                    }
                }
                checks++;
                check += (double) matched / Math.max(1, referenceNystrom.length);
            }
        }

        void print(Clock clock, int done) {
            if (frames == 0) {
                return;
            }
            System.out.printf(
                    "Nystrom extension of the spectral start: agreement with the blades over all frames %.4f "
                            + "(descent rule %.4f); %s per frame%n",
                    agreeAll / frames, cutAgreeAll / frames, clock.per(done));
            if (five > 0) {
                System.out.printf(
                        "  on the %d frames where the cut had %d clusters: agreement Nystrom %.4f, "
                                + "descent rule %.4f, same cluster for %.4f of the points%n",
                        five, BLADES, agree / five, cutAgree / five, same / five);
            }
            if (checks > 0) {
                System.out.printf("  reference points routed as new points kept their cluster: %.4f (%d checks)%n",
                        check / checks, checks);
            }
        }
    }

    /**
     * Each coordinate's importance to the cut (Snapshot.coordinateResponse) and its
     * share of the affinity-weighted range, each normalized per frame, with their
     * means and spreads over the frames. Their ratio, importance per unit of range
     * share, is near one for every coordinate when the cut reads nothing, and
     * splits when some coordinates carry the partition: each frame the coordinates
     * are sorted by it, and those before the largest ratio between successive
     * values are selected when that ratio is at least MIN_JUMP, as the number of
     * clusters is read from the relaxed cuts; otherwise all are kept. Also the
     * second cut, solved on the same trees with the selected coordinates (or,
     * "linear", each weighted by its mean importance).
     */
    static final class Coordinates {
        final int dim;
        final double[] importance, importance2, share, ratio;
        final Map<String, Integer> selections = new TreeMap<>();
        int frames, again, againFive;
        double againAgree, againNystrom, againAgreeFive, againNystromFive, againK;

        Coordinates(int dim) {
            this.dim = dim;
            importance = new double[dim];
            importance2 = new double[dim];
            share = new double[dim];
            ratio = new double[dim];
        }

        void add(double[][] response) {
            if (response == null) {
                return;
            }
            double total = 0, totalShare = 0;
            for (int j = 0; j < dim; j++) {
                total += Math.abs(response[0][j]);
                totalShare += response[1][j];
            }
            if (total <= 0 || totalShare <= 0) {
                return;
            }
            frames++;
            double[] r = new double[dim];
            for (int j = 0; j < dim; j++) {
                double imp = response[0][j] / total, sh = response[1][j] / totalShare;
                importance[j] += imp;
                importance2[j] += imp * imp;
                share[j] += sh;
                r[j] = (sh > 0) ? imp / sh : 0.0;
                ratio[j] += r[j];
            }
            String key = Arrays.toString(select(r));
            selections.merge(key, 1, Integer::sum);
        }

        /**
         * The indices selected by the largest ratio between successive sorted values,
         * or all of them.
         */
        static int[] select(double[] r) {
            int d = r.length;
            Integer[] order = new Integer[d];
            for (int j = 0; j < d; j++) {
                order[j] = j;
            }
            Arrays.sort(order, (a, b) -> Double.compare(r[b], r[a]));
            int keep = d;
            double best = 0;
            for (int i = 1; i < d; i++) {
                double hi = r[order[i - 1]], lo = r[order[i]];
                double jump = (lo > 0) ? hi / lo : Double.POSITIVE_INFINITY;
                if (jump > best) {
                    best = jump;
                    keep = i;
                }
            }
            if (best < MIN_JUMP) {
                keep = d;
            }
            int[] out = new int[keep];
            for (int i = 0; i < keep; i++) {
                out[i] = order[i];
            }
            Arrays.sort(out);
            return out;
        }

        /**
         * The weights for the "select" second cut: one on the coordinates the mean
         * ratios select, zero elsewhere.
         */
        double[] selected() {
            double[] t = new double[dim];
            if (frames == 0) {
                Arrays.fill(t, 1.0);
                return t;
            }
            double[] mean = new double[dim];
            for (int j = 0; j < dim; j++) {
                mean[j] = ratio[j] / frames;
            }
            for (int j : select(mean)) {
                t[j] = 1.0;
            }
            return t;
        }

        /**
         * The weights for the "linear" second cut: mean importance so far, clipped at
         * zero, the largest one.
         */
        double[] theta() {
            double[] t = new double[dim];
            double largest = 0;
            for (int j = 0; j < dim; j++) {
                t[j] = Math.max(0.0, importance[j]);
                largest = Math.max(largest, t[j]);
            }
            for (int j = 0; j < dim; j++) {
                t[j] = (largest > 0) ? t[j] / largest : 1.0;
            }
            return t;
        }

        void addReweighted(int k, double agree, double nystromAgree) {
            again++;
            againK += k;
            againAgree += agree;
            againNystrom += nystromAgree;
            if (k == BLADES) {
                againFive++;
                againAgreeFive += agree;
                againNystromFive += nystromAgree;
            }
        }

        void print(Clock response, Clock reweight, int done) {
            if (frames == 0) {
                return;
            }
            StringBuilder imp = new StringBuilder(), spread = new StringBuilder(), sh = new StringBuilder(),
                    ra = new StringBuilder(), th = new StringBuilder();
            double[] t = "linear".equals(REWEIGHT) ? theta() : selected();
            for (int j = 0; j < dim; j++) {
                double m = importance[j] / frames;
                imp.append(String.format(" %6.3f", m));
                spread.append(String.format(" %6.3f", Math.sqrt(Math.max(0.0, importance2[j] / frames - m * m))));
                sh.append(String.format(" %6.3f", share[j] / frames));
                ra.append(String.format(" %6.2f", ratio[j] / frames));
                th.append(String.format(" %6.3f", t[j]));
            }
            System.out.printf("coordinates, averaged over %d frames (%s per frame):%n", frames, response.per(done));
            System.out.println("  importance to the cut   " + imp);
            System.out.println("    its spread over frames" + spread);
            System.out.println("  share of weighted range " + sh);
            System.out.println("  importance per share    " + ra);
            System.out.println("  selected each frame (coordinates: frames): " + selections);
            if (again > 0) {
                System.out.println("  weights of the second cut" + th + " (" + REWEIGHT + ")");
                System.out.printf(
                        "  second cut on the same trees (%s per frame): %.1f%% of %d frames with %d clusters, "
                                + "average %.2f; agreement with the blades %.4f (Nystrom %.4f), on its frames with %d clusters "
                                + "%.4f (Nystrom %.4f)%n",
                        reweight.per(done), 100.0 * againFive / again, again, BLADES, againK / again,
                        againAgree / again, againNystrom / again, BLADES,
                        againFive > 0 ? againAgreeFive / againFive : Double.NaN,
                        againFive > 0 ? againNystromFive / againFive : Double.NaN);
            }
        }
    }
}
